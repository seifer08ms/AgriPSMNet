"""Fixed-checkpoint orientation mixtures on the fixed DynamicEarthNet test cohort."""
import argparse,csv,gzip,json,time
from pathlib import Path
import numpy as np
import torch
from agripsmnet.paths import ROOT
from agripsmnet.utils import configure,sha256,write_json
from agripsmnet.data import load_split,input_batch
from agripsmnet.flair_moe import ContextMoE,FixedCount,VARIANTS
from agripsmnet.professional_spm import make_model
from agripsmnet.iou_refinement import dihedral,undo_dihedral
from agripsmnet.cross_cell import unfold
from agripsmnet.metrics import score_crop,aggregate
from agripsmnet.cross_metrics import score_structural
from agripsmnet.h1_optuna import count_metrics
from scripts.train_dynamic_moe import encoder_path,counts
from scripts.diagnose_flair2_d4 import predict
from scripts import evaluate_dynamic_trained as original
from scripts.evaluate_flair2_expanded import pure_row
A=ROOT/'audit/dynamic_d4_test_20261105';O=ROOT/'runs/dynamic_d4_test_20261105'

def rows_for_batch(identities,truth,result,n,method):
    pred=unfold(result['pred']).cpu().numpy();mu=unfold(result['mu']).cpu().numpy();nll=result['nll'].reshape(-1,32,32).cpu().numpy();mixed=((n>0)&(n<16))[:,0].cpu().numpy();rows=[]
    for j,identity in enumerate(identities):
        y=truth[j].astype(bool);p=pred[j].astype(bool);row=score_crop(identity,y,p,mu[j],nll[j],mixed[j]);row.update(score_structural(y,p,mixed[j]));row['method']=method
        ye=np.r_[(y[1:]!=y[:-1]).ravel(),(y[:,1:]!=y[:,:-1]).ravel()];pe=np.r_[(p[1:]!=p[:-1]).ravel(),(p[:,1:]!=p[:,:-1]).ravel()]
        row.update(edge_tp=int((ye&pe).sum()),edge_fp=int((~ye&pe).sum()),edge_fn=int((ye&~pe).sum()));assert row['count_error_max']==0;rows.append(row)
    return rows

@torch.no_grad()
def infer(net,spatial,exact,x,y,device):
    rgb,n,target=input_batch(x,y,device);native=spatial(n.float()/16)[:,0];symmetric=torch.zeros_like(native,dtype=torch.float64)
    for flip in [False,True]:
        for turn in range(4):symmetric+=undo_dihedral(spatial(dihedral(n.float()/16,turn,flip))[:,0],turn,flip).double()/8
    single,result=predict(net,rgb,n,target,native,symmetric.float(),exact)
    return n,target,single,result

def load_network(seed,variant,device):
    path=original.M/f'seed_{seed}/{variant}/best.pt';done=json.loads(path.with_name('done.json').read_text());assert done['checkpoint_sha256']==sha256(path)
    spatial=make_model('jia_mfunet').to(device).eval();encoder=encoder_path(seed);ed=json.loads(encoder.with_name('done.json').read_text());assert ed['checkpoint_sha256']==sha256(encoder)
    spatial.load_state_dict(torch.load(encoder,map_location=device,weights_only=True)['model']);net=ContextMoE(variant).to(device).eval();net.load_state_dict(torch.load(path,map_location=device,weights_only=True)['model'])
    return net,spatial,dict(checkpoint_sha256=sha256(path),encoder_sha256=sha256(encoder))

def smoke():
    device=configure();x,y,ids=load_split(original.D,'val');pure=next(i for i,r in enumerate(ids) if int(r['mixed_cells'])==0);mixed=next(i for i,r in enumerate(ids) if int(r['mixed_cells'])>0);indices=[pure,mixed];e=FixedCount(device);checked=[]
    for variant in ['full']:
        net,spatial,identity=load_network(17,variant,device);n,target,single,result=infer(net,spatial,e,x[indices],y[indices],device);name=original.CONTEXT[variant]+' D4'
        rows=rows_for_batch([ids[i] for i in indices],y[indices],result,n,name);pooled=aggregate(rows);fast=count_metrics(counts(result,n.flatten(),target))
        assert all(abs(v-pooled['mixed_NLL' if k=='predictive_block_NLL' else k])<2e-7 for k,v in fast.items())
        pure_expected=pure_row(ids[pure],y[pure]);assert all(abs(float(rows[0][k])-float(v))<1e-9 for k,v in pure_expected.items() if isinstance(v,(float,int,np.number)))
        checked.append(dict(variant=variant,identity=identity,rows=rows));del net,spatial;torch.cuda.empty_cache()
    write_json(A/'smoke.json',dict(passed=True,split='val',checked=checked,independent_score_and_fast_statistics=True,pure_reconstruction_equivalence=True,source_sha256=sha256(__file__),probability_source_sha256=sha256(ROOT/'scripts/diagnose_flair2_d4.py')))

def evaluate(seed,variant):
    smoke_record=json.loads((A/'smoke.json').read_text());assert smoke_record['passed'] and smoke_record['source_sha256']==sha256(__file__)
    assert smoke_record['probability_source_sha256']==sha256(ROOT/'scripts/diagnose_flair2_d4.py')
    locks=original.require_locks();d=original.D
    protocol=json.loads((A/'protocol.json').read_text());assert protocol['variants']==list(VARIANTS) and protocol['methods_total']==36
    for source,expected in protocol['source_sha256'].items():assert sha256(ROOT/source)==expected
    device=configure();net,spatial,checkpoint=load_network(seed,variant,device);exact=FixedCount(device);x,y,ids=load_split(d,'test');assert len(ids)==512 and len({r['region'] for r in ids})==8;name=original.CONTEXT[variant]+' D4';folder=O/f'seed_{seed}'/variant
    identity=dict(seed=seed,variant=variant,locks=locks,**checkpoint,protocol_sha256=sha256(A/'protocol.json'),source_sha256=sha256(__file__),probability_source_sha256=sha256(ROOT/'scripts/diagnose_flair2_d4.py'),data={n:sha256(d/f'test_{n}') for n in ['x.npy','y.npy','ids.csv']})
    if (folder/'done.json').exists():
        assert json.loads((folder/'identity.json').read_text())==identity;assert json.loads((folder/'done.json').read_text())['per_crop_sha256']==sha256(folder/'per_crop.csv.gz');return
    write_json(folder/'identity.json',identity);rows=[];active=[i for i,r in enumerate(ids) if int(r['mixed_cells'])>0];start=time.monotonic()
    for i,row in enumerate(ids):
        if int(row['mixed_cells'])==0:rows.append(dict(pure_row(row,y[i]),method=name))
    for offset in range(0,len(active),4):
        ix=active[offset:offset+4];n,target,single,result=infer(net,spatial,exact,x[ix],y[ix],device);rows.extend(rows_for_batch([ids[i] for i in ix],y[ix],result,n,name))
        if offset%128==0:print(json.dumps(dict(seed=seed,variant=variant,mixed_crops=offset,total=len(active),seconds=time.monotonic()-start)),flush=True)
    order={r['crop_id']:i for i,r in enumerate(ids)};rows.sort(key=lambda r:order[r['crop_id']]);assert [r['crop_id'] for r in rows]==[r['crop_id'] for r in ids]
    pooled=aggregate(rows);pooled['interior_edge_F1']=2*sum(r['edge_tp'] for r in rows)/max(1,sum(2*r['edge_tp']+r['edge_fp']+r['edge_fn'] for r in rows));assert pooled['count_error_max']==0
    summary={name:dict(pooled=pooled,per_region={reg:aggregate([r for r in rows if r['region']==reg]) for reg in sorted({r['region'] for r in rows})})}
    with gzip.open(folder/'per_crop.csv.gz','wt',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    write_json(folder/'summary.json',summary);write_json(folder/'done.json',dict(complete=True,rows=len(rows),per_crop_sha256=sha256(folder/'per_crop.csv.gz')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','test']);p.add_argument('--seed',type=int,choices=[17,42,73]);p.add_argument('--variant',choices=VARIANTS);a=p.parse_args()
    if a.action=='smoke':smoke()
    else:assert a.seed is not None and a.variant is not None;evaluate(a.seed,a.variant)
