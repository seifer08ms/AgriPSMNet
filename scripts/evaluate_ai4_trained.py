"""Evaluate frozen AI4-specific models, using one locked official-test cohort."""
import argparse,csv,gzip,json,time
import numpy as np
import torch
from agripsmnet.paths import ROOT
from agripsmnet.utils import configure,sha256,write_json
from agripsmnet.data import load_split,input_batch
from agripsmnet.professional_spm import make_model
from agripsmnet.flair_moe import ContextMoE,FixedCount,VARIANTS
from agripsmnet.cross_cell import target_blocks,unfold
from agripsmnet.iou_refinement import dihedral,undo_dihedral
from agripsmnet.metrics import score_crop,aggregate
from agripsmnet.cross_metrics import score_structural
from agripsmnet.baseline import configure_model,METHODS
from agripsmnet.classical_spm import pixel_swapping,l2_regularization
from scripts.diagnose_flair2_d4 import predict as d4_predict
from scripts.evaluate_flair2_expanded import pure_row
A=ROOT/'audit/ai4_training_20261106';D=ROOT/'data/ai4_training_v1';B=ROOT/'runs/ai4_training_20261106';M=ROOT/'runs/ai4_context_moe_20261106';O=B/'evaluation'
PROF={'jia_mfunet':'MF-U-Net','jia_mfunet_noise':'MF-U-Net (noise)','gan_srm':'GAN-SRM'}
CLASSIC={'hard':'Hard threshold','ps_srm':'PS-SRM','l2_srm':'L2-SRM'}
CONTEXT={v:'Context MoE'+('' if v=='full' else ' '+v.replace('_',' ')) for v in VARIANTS}
CONTEXT.update(without_pair='Context MoE without fine pairs',without_meso='Context MoE without quadrant interactions')

def validate_lock():
    lock=json.loads((A/'models_locked.json').read_text())
    assert lock['protocol_sha256']==sha256(A/'protocol.json') and lock['selection_sha256']==sha256(A/'selection.json')
    for p,h in lock['sources'].items():assert sha256(ROOT/p)==h,p
    # Every checkpoint was checked before test preparation; each loaded model is rechecked below.
    v=json.loads((A/'verification.json').read_text());assert v['passed'] and v['geographic_bounds_disjoint'] and 'test' in v['splits']
    for p,h in v['files_sha256'].items():assert sha256(D/p)==h,p
    return lock

def evaluate(seed,method):
    lock=validate_lock();device=configure();x,y,ids=load_split(D,'test');folder=O/f'seed_{seed}/{method}';folder.mkdir(parents=True,exist_ok=True)
    identity=dict(seed=seed,method=method,model_lock=sha256(A/'models_locked.json'),test_hashes={p:sha256(D/p) for p in ['test_x.npy','test_y.npy','test_ids.csv']},source_sha256=sha256(__file__))
    if(folder/'done.json').exists():
        assert json.loads((folder/'identity.json').read_text())==identity
        assert json.loads((folder/'done.json').read_text())['per_crop_sha256']==sha256(folder/'per_crop.csv.gz');return
    write_json(folder/'identity.json',identity);net=spatial=exact=None
    def load_model(net,path):
        assert lock['checkpoints'][str(path.relative_to(ROOT))]==sha256(path)
        net.load_state_dict(torch.load(path,map_location=device,weights_only=True)['model']);return net.eval()
    if method in VARIANTS or method=='controls':
        spatial=load_model(make_model('jia_mfunet').to(device),B/f'professional/jia_mfunet/seed_{seed}/best.pt');exact=FixedCount(device)
        if method in VARIANTS:net=load_model(ContextMoE(method).to(device),M/f'seed_{seed}/{method}/best.pt')
        else:net=ContextMoE('without_meso').to(device).eval()
    elif method in METHODS:
        configure_model('agriculture',method)
        from models import ModelForOEM
        from exact_count import loss_and_parts,map_binary,marginals
        net=ModelForOEM(method).to(device);rgb,n,t=input_batch(x[:1],y[:1],device)
        with torch.no_grad():net(rgb,n.float()/16)
        load_model(net,B/f'baselines/{method}/seed_{seed}/best.pt')
    elif method in PROF:net=load_model(make_model('gan_srm' if method=='gan_srm' else 'jia_mfunet').to(device),B/f'professional/{method}/seed_{seed}/best.pt')
    else:assert method in CLASSIC
    names=([CONTEXT[method],CONTEXT[method]+' D4'] if method in VARIANTS else ['C0','T1'] if method=='controls' else [PROF.get(method,CLASSIC.get(method,method))])
    rows=[];start_time=time.monotonic();map_exports={}
    if seed==42 and (method=='without_meso' or method in PROF or method in CLASSIC or method in METHODS):
        map_exports={name:np.zeros(y.shape,dtype=np.uint8) for name in names}
    def record(name,indices,pred,mu,nll,mixed):
        for j,i in enumerate(indices):
            truth=y[i].astype(bool);p=pred[j].astype(bool)
            row=score_crop(ids[i],truth,p,mu[j],nll[j],mixed[j]);row.update(score_structural(truth,p,mixed[j]));row['method']=name
            te=np.r_[(truth[1:]!=truth[:-1]).ravel(),(truth[:,1:]!=truth[:,:-1]).ravel()];pe=np.r_[(p[1:]!=p[:-1]).ravel(),(p[:,1:]!=p[:,:-1]).ravel()]
            row.update(edge_tp=int((te&pe).sum()),edge_fp=int((~te&pe).sum()),edge_fn=int((te&~pe).sum()))
            counts=truth.reshape(32,4,32,4).sum((1,3))
            for key,low,high in [('low_count',1,3),('middle_count',4,12),('high_count',13,15)]:
                cells=(counts>=low)&(counts<=high);sites=np.repeat(np.repeat(cells,4,0),4,1)
                row.update({key+'_tp':int((truth&p&sites).sum()),key+'_fp':int((~truth&p&sites).sum()),key+'_fn':int((truth&~p&sites).sum()),key+'_cells':int(cells.sum())})
            rows.append(row)
            if name in map_exports:map_exports[name][i]=p
    active=list(range(len(x)))
    if method in VARIANTS or method=='controls':
        active=[i for i,r in enumerate(ids) if int(r['mixed_cells'])>0]
        for i,r in enumerate(ids):
            if int(r['mixed_cells'])==0:
                for name in names:
                    row=dict(pure_row(r,y[i]),method=name)
                    for st in ['low_count','middle_count','high_count']:
                        row.update({st+'_'+k:0 for k in ['tp','fp','fn','cells']})
                    rows.append(row)
                    if name in map_exports:map_exports[name][i]=y[i]
    for offset in range(0,len(active),4):
        ix=active[offset:offset+4];rgb,n,target=input_batch(x[ix],y[ix],device);mix=((n>0)&(n<16))[:,0].cpu().numpy();bs=len(ix)
        if method in VARIANTS or method=='controls':
            with torch.no_grad():
                native=spatial(n.float()/16)[:,0];sym=torch.zeros_like(native,dtype=torch.float64)
                for flip in [False,True]:
                    for turn in range(4):sym+=undo_dihedral(spatial(dihedral(n.float()/16,turn,flip))[:,0],turn,flip).double()/8
                sym=sym.float()
                if method in VARIANTS:single,d4=d4_predict(net,rgb,n,target,native,sym,exact);outputs=[single,d4]
                else:
                    p=net(rgb,n,native,sym);outputs=[exact.predict(p,target_blocks(native),target_blocks(sym),n.flatten(),target_blocks(target),e) for e in ['C0','T1']]
            for name,result in zip(names,outputs):
                assert torch.equal(result['pred'].sum(1),n.flatten()) and (result['mu'].sum(1)-n.flatten()).abs().max()<1e-8
                record(name,ix,unfold(result['pred']).cpu().numpy(),unfold(result['mu']).cpu().numpy(),result['nll'].reshape(bs,32,32).cpu().numpy(),mix)
        elif method in METHODS:
            with torch.no_grad():logits=net(rgb,n.float()/16);_,_,loss,_=loss_and_parts(logits,target[:,None]);pred=map_binary(logits,target[:,None])
            mu=marginals(logits,target[:,None]);record(names[0],ix,pred[:,0].cpu().numpy(),mu[:,0].cpu().numpy(),loss.reshape(bs,32,32).cpu().numpy(),mix)
        elif method in PROF:
            with torch.no_grad():mu=net(n.float()/16).sigmoid()[:,0].cpu().numpy()
            record(names[0],ix,mu>=.5,mu,np.zeros((bs,32,32)),mix)
        else:
            import hashlib
            predictions=[]
            for j,i in enumerate(ix):
                seed_local=(seed+int.from_bytes(hashlib.sha256(ids[i]['crop_id'].encode()).digest()[:4],'little'))%(2**31-1000);count=n[j,0].cpu().numpy();fraction=count/16
                if method=='hard':p=np.repeat(np.repeat(fraction>=.5,4,0),4,1)
                elif method=='ps_srm':p,_=pixel_swapping(count,seed_local,iterations=120)
                else:p,_=l2_regularization(fraction,seed_local,iterations=120)
                predictions.append(p)
            pred=np.stack(predictions);record(names[0],ix,pred,pred.astype('float32'),np.zeros((bs,32,32)),mix)
        if offset%128==0:print(json.dumps(dict(stage='test',seed=seed,method=method,crops=offset,total=len(active),seconds=time.monotonic()-start_time)),flush=True)
    order={r['crop_id']:i for i,r in enumerate(ids)};rows.sort(key=lambda r:(r['method'],order[r['crop_id']]))
    def pooled(group):
        m=aggregate(group);m['interior_edge_F1']=2*sum(r['edge_tp'] for r in group)/max(1,sum(2*r['edge_tp']+r['edge_fp']+r['edge_fn'] for r in group))
        if method in PROF or method in CLASSIC:m.pop('mixed_NLL',None)
        if method in CLASSIC:m.pop('mixed_Brier',None);m.pop('overall_Brier',None)
        return m
    summary={}
    for name in names:
        group=[r for r in rows if r['method']==name];assert len(group)==len(ids) and len({r['crop_id'] for r in group})==len(ids)
        m=pooled(group)
        if method in VARIANTS or method in METHODS or method=='controls':assert m['count_error_max']==0
        summary[name]=dict(pooled=m,per_region={reg:pooled([r for r in group if r['region']==reg]) for reg in sorted({r['region'] for r in group})})
    with gzip.open(folder/'per_crop.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    if map_exports:
        for name,maps in map_exports.items():
            checkrows=[r for r in rows if r['method']==name]
            for i,row in enumerate(checkrows):assert int((maps[i].astype(bool)!=y[i].astype(bool)).sum())==int(row['fp'])+int(row['fn'])
        np.savez_compressed(folder/'prediction_maps.npz',**map_exports)
    write_json(folder/'summary.json',summary);write_json(folder/'done.json',dict(complete=True,rows=len(rows),per_crop_sha256=sha256(folder/'per_crop.csv.gz')))
    print('AI4_TEST_COMPLETE',seed,method,flush=True)
def smoke():
    device=configure();x,y,ids=load_split(D,'val');ix=[i for i,r in enumerate(ids) if int(r['mixed_cells'])>0][:2]
    assert len(ix)==2
    spatial=make_model('jia_mfunet').to(device).eval();ep=B/'professional/jia_mfunet/seed_17/best.pt'
    spatial.load_state_dict(torch.load(ep,map_location=device,weights_only=True)['model'])
    net=ContextMoE('without_meso').to(device).eval();cp=M/'seed_17/without_meso/best.pt'
    net.load_state_dict(torch.load(cp,map_location=device,weights_only=True)['model']);exact=FixedCount(device)
    with torch.no_grad():
        rgb,n,target=input_batch(x[ix],y[ix],device);native=spatial(n.float()/16)[:,0];sym=torch.zeros_like(native,dtype=torch.float64)
        for flip in [False,True]:
            for turn in range(4):sym+=undo_dihedral(spatial(dihedral(n.float()/16,turn,flip))[:,0],turn,flip).double()/8
        single,result=d4_predict(net,rgb,n,target,native,sym.float(),exact)
        alternative=unfold(target_blocks(target).roll(1,1))
        _,other=d4_predict(net,rgb,n,alternative,native,sym.float(),exact)
        assert torch.equal(result['mu'],other['mu']) and torch.equal(result['pred'],other['pred'])
        assert torch.equal(result['pred'].sum(1),n.flatten()) and result['mu'].min()>=0 and result['mu'].max()<=1+1e-9
    from scripts.train_ai4_moe import counts
    from agripsmnet.h1_optuna import count_metrics
    rows=[];pred=unfold(result['pred']).cpu().numpy();mu=unfold(result['mu']).cpu().numpy();loss=result['nll'].reshape(-1,32,32).cpu().numpy();mix=((n>0)&(n<16))[:,0].cpu().numpy()
    for j,i in enumerate(ix):rows.append(score_crop(ids[i],y[i],pred[j],mu[j],loss[j],mix[j]))
    pooled=aggregate(rows);fast=count_metrics(counts(result,n.flatten(),target))
    for k,v in fast.items():assert abs(v-pooled['mixed_NLL' if k=='predictive_block_NLL' else k])<2e-7,(k,v)
    write_json(A/'evaluation_smoke.json',dict(passed=True,split='val',crops=[ids[i]['crop_id'] for i in ix],unchanged_predictions_when_reference_rearranged=True,independent_metric_recomputation=True,count_conservation=True,source_sha256=sha256(__file__)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--seed',type=int,choices=[17,42,73]);p.add_argument('--method',choices=list(VARIANTS)+list(METHODS)+list(PROF)+list(CLASSIC)+['controls']);a=p.parse_args()
    if a.smoke:smoke()
    else:assert a.seed is not None and a.method is not None;evaluate(a.seed,a.method)
