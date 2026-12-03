"""Evaluate additional official test tiles with the same locked FLAIR models."""
import argparse,csv,gzip,json,time
from pathlib import Path
import numpy as np
from scripts import evaluate_flair2_trained as base
from agripsmnet.utils import sha256,write_json
from agripsmnet.metrics import aggregate,score_crop
from agripsmnet.cross_metrics import score_structural

R=base.ROOT;A=R/'audit/flair2_expanded_20261105';D=R/'data/flair2_expanded_v1';O=R/'runs/flair2_context_moe_20261105/expanded_evaluation'
BASE_DATA=base.D;BASE_REQUIRE=base.require_locks;BASE_LOAD=base.load_split

def pure_row(identity,target):
    count=target.reshape(32,4,32,4).sum((1,3));assert np.isin(count,[0,16]).all()
    pred=np.repeat(np.repeat(count==16,4,axis=0),4,axis=1);mixed=np.zeros((32,32),dtype=bool)
    row=score_crop(identity,target.astype(bool),pred,pred.astype('float64'),np.zeros((32,32)),mixed)
    row.update(score_structural(target.astype(bool),pred,mixed))
    truth=target.astype(bool);te=np.r_[(truth[1:]!=truth[:-1]).ravel(),(truth[:,1:]!=truth[:,:-1]).ravel()];pe=np.r_[(pred[1:]!=pred[:-1]).ravel(),(pred[:,1:]!=pred[:,:-1]).ravel()]
    row.update(edge_tp=int((te&pe).sum()),edge_fp=int((~te&pe).sum()),edge_fn=int((te&~pe).sum()))
    assert np.array_equal(pred,truth) and row['count_error_max']==0
    return row


def complete_rows(rows,identities,targets,methods):
    order={r['crop_id']:i for i,r in enumerate(identities)};assert len(order)==len(identities)
    present={name:set() for name in methods}
    for row in rows:
        assert row['crop_id'] in order and row['method'] in present
        assert row['crop_id'] not in present[row['method']];present[row['method']].add(row['crop_id'])
    for i,identity in enumerate(identities):
        missing=[name for name in methods if identity['crop_id'] not in present[name]]
        if not missing:continue
        assert int(identity['mixed_cells'])==0
        row=pure_row(identity,targets[i])
        for name in missing:rows.append(dict(row,method=name))
    rows.sort(key=lambda r:(r['method'],order[r['crop_id']]))
    assert len(rows)==len(identities)*len(methods)
    return rows


def summarize_rows(rows,methods):
    summaries={}
    for name in methods:
        group=[r for r in rows if r['method']==name]
        numeric=[{k:(v if k in ['crop_id','region','scene_id','zone','method'] else float(v)) for k,v in row.items()} for row in group]
        pooled=aggregate(numeric);pooled['interior_edge_F1']=2*sum(r['edge_tp'] for r in numeric)/max(1,sum(2*r['edge_tp']+r['edge_fp']+r['edge_fn'] for r in numeric));assert pooled['count_error_max']==0
        summaries[name]=dict(pooled=pooled,per_region={region:aggregate([r for r in numeric if r['region']==region]) for region in sorted({r['region'] for r in numeric})})
    return summaries


def require_locks():
    saved=base.D;base.D=BASE_DATA
    try:locks=BASE_REQUIRE()
    finally:base.D=saved
    verification=json.loads((A/'verification.json').read_text());assert verification['passed']
    assert verification['protocol_sha256']==sha256(A/'protocol.json') and verification['selection_sha256']==sha256(A/'selection.json')
    for name,value in verification['files_sha256'].items():assert sha256(D/name)==value,name
    pure_check=json.loads((A/'pure_scoring_verification.json').read_text());assert pure_check['passed'] and pure_check['source_sha256']==sha256(__file__)
    locks.update(expanded_verification_sha256=sha256(A/'verification.json'),expanded_protocol_sha256=sha256(A/'protocol.json'),expanded_evaluator_sha256=sha256(__file__))
    return locks


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,choices=[17,42,73],required=True);ap.add_argument('--method',choices=list(base.VARIANTS)+list(base.METHODS)+list(base.PROF)+list(base.CLASSIC)+['controls'],required=True);args=ap.parse_args()
    locks=require_locks();folder=O/f'seed_{args.seed}/{args.method}';marker=folder/'expanded_complete.json'
    if marker.exists():
        record=json.loads(marker.read_text());assert record['locks']==locks and record['per_crop_sha256']==sha256(folder/'per_crop.csv.gz');print('EXPANDED_REUSE',args.seed,args.method,flush=True);return
    x,y,identities=BASE_LOAD(D,'test');conditional=args.method in base.VARIANTS or args.method in base.METHODS or args.method=='controls'
    indices=np.array([i for i,row in enumerate(identities) if int(row['mixed_cells'])>0]) if conditional else np.arange(len(identities));assert len(indices)>0
    selected=(x[indices],y[indices],[identities[i] for i in indices])
    base.D=D;base.O=O;base.require_locks=require_locks;base.load_split=lambda directory,split:selected
    base.evaluate(args.seed,args.method)
    with gzip.open(folder/'per_crop.csv.gz','rt') as f:rows=list(csv.DictReader(f))
    summaries=json.loads((folder/'summary.json').read_text());methods=sorted(summaries)
    if conditional:
        rows=complete_rows(rows,identities,y,methods);summaries=summarize_rows(rows,methods)
        partial=folder/'per_crop.csv.gz.partial'
        with gzip.open(partial,'wt',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        partial.replace(folder/'per_crop.csv.gz');write_json(folder/'summary.json',summaries)
        write_json(folder/'done.json',dict(complete=True,per_crop_sha256=sha256(folder/'per_crop.csv.gz'),rows=len(rows),expanded_complete=True))
    for name in methods:
        assert [row['crop_id'] for row in rows if row['method']==name]==[row['crop_id'] for row in identities]
    write_json(marker,dict(complete=True,locks=locks,rows=len(rows),crops=len(identities),network_crops=len(indices),exactly_determined_crops=len(identities)-len(indices),per_crop_sha256=sha256(folder/'per_crop.csv.gz')))
    print('EXPANDED_COMPLETE',args.seed,args.method,len(rows),flush=True)
if __name__=='__main__':main()
