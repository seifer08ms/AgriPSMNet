"""Evaluate locked DynamicEarthNet models under one sample and metric protocol."""
import argparse,csv,gzip,json,math,time
from pathlib import Path
import numpy as np
import torch
from agripsmnet.paths import ROOT
from agripsmnet.utils import configure,sha256,write_json
from agripsmnet.data import load_split,input_batch
from agripsmnet.cross_cell import target_blocks,unfold,build_local,infer,predictive_nll
from agripsmnet.iou_refinement import dihedral,undo_dihedral,marginal_decode
from agripsmnet.professional_spm import make_model
from agripsmnet.flair_moe import ContextMoE,FixedCount,VARIANTS
from agripsmnet.metrics import score_crop,aggregate
from agripsmnet.cross_metrics import score_structural
from agripsmnet.model import AgriPSMNet
from agripsmnet.mfunet_gibbs import hybrid_field
from agripsmnet.geometry_gibbs import prepare_geometry,geometry_field
from agripsmnet.baseline import configure_model,METHODS
from agripsmnet.classical_spm import pixel_swapping,l2_regularization
from scripts.train_dynamic_moe import encoder_path,counts
D=ROOT/'data/dynamic_training_v1';B=ROOT/'runs/dynamic_training_20261105';M=ROOT/'runs/dynamic_context_moe_20261105';O=M/'evaluation'
CONTEXT={v:'Context MoE'+('' if v=='full' else ' '+v.replace('_',' ')) for v in VARIANTS}
CONTEXT['without_pair']='Context MoE without fine pairs'
CONTEXT['without_meso']='Context MoE without quadrant interactions'
PROF={'jia_mfunet':'MF-U-Net','jia_mfunet_noise':'MF-U-Net (noise)','gan_srm':'GAN-SRM'}
CLASSIC={'hard':'Hard threshold','ps_srm':'PS-SRM','l2_srm':'L2-SRM'}
CONTROLS=['C0','C1','T1','H1','Prior full','G2']


def require_locks():
    locks={k:json.loads(p.read_text()) for k,p in [('baseline',B/'baselines_locked.json'),('context',M/'selection_locked.json')]}
    for lock in locks.values():
        for name,h in lock['checkpoints'].items():assert sha256(ROOT/name)==h,name
    assert locks['context']['module_sha256']==sha256(ROOT/'code/agripsmnet/flair_moe.py')
    assert locks['context']['source_sha256']==sha256(ROOT/'scripts/train_dynamic_moe.py')
    protocol=sha256(ROOT/'audit/dynamic_training_20261105/protocol.json')
    assert locks['context']['protocol_sha256']==locks['baseline']['protocol_sha256']==protocol
    verification=json.loads((ROOT/'audit/dynamic_training_20261105/verification.json').read_text())
    for name,h in verification['files_sha256'].items():assert sha256(D/name)==h,name
    for seed in [17,42,73]:
        folder=B/f'legacy/seed_{seed}';d=json.loads((folder/'done.json').read_text())
        assert d['complete'] and d['protocol_sha256']==protocol
        for name,h in d['checkpoints'].items():assert sha256(folder/name)==h
    return dict(baseline_lock=sha256(B/'baselines_locked.json'),context_lock=sha256(M/'selection_locked.json'),legacy_locks={str(s):sha256(B/f'legacy/seed_{s}/done.json') for s in [17,42,73]})


def evaluate(seed,method):
    locks=require_locks();device=configure();x,y,ids=load_split(D,'test')
    folder=O/f'seed_{seed}/{method}';folder.mkdir(parents=True,exist_ok=True)
    identity=dict(seed=seed,method=method,locks=locks,data={n:sha256(D/f'test_{n}') for n in ['x.npy','y.npy','ids.csv']},source_sha256=sha256(__file__))
    spatial=exact=net=expert=None;selected=None
    if method in VARIANTS or method=='controls':
        spatial=make_model('jia_mfunet').to(device).eval().requires_grad_(False);path=encoder_path(seed)
        spatial.load_state_dict(torch.load(path,map_location=device,weights_only=True)['model']);identity['encoder_sha256']=sha256(path)
        exact=FixedCount(device)
    if method in VARIANTS:
        net=ContextMoE(method).to(device).eval();path=M/f'seed_{seed}/{method}/best.pt'
        net.load_state_dict(torch.load(path,map_location=device,weights_only=True)['model']);identity['checkpoint_sha256']=sha256(path)
    elif method=='controls':
        expert=AgriPSMNet.from_directory(B/f'legacy/seed_{seed}',device,chunk=32)
        selected=json.loads((ROOT/'runs/h1_optuna_v1/selection_locked.json').read_text())['selected']['parameters']
        h1=json.loads((ROOT/f'runs/mfunet_gibbs_v1/seed_{seed}/selection_locked.json').read_text())['selected']
        g2=json.loads((ROOT/f'runs/geometry_gibbs_v2/seed_{seed}/selection_locked.json').read_text())['selected']
        identity.update(prior_full_settings=selected,H1_settings=h1,G2_settings=g2)
    elif method in METHODS:
        configure_model('agriculture',method)
        from models import ModelForOEM
        from exact_count import loss_and_parts,map_binary,marginals
        net=ModelForOEM(method).to(device).eval();rgb,n,t=input_batch(x[:1],y[:1],device)
        with torch.no_grad():net(rgb,n.float()/16)
        path=B/f'baselines/{method}/seed_{seed}/best.pt';net.load_state_dict(torch.load(path,map_location=device,weights_only=True)['model']);identity['checkpoint_sha256']=sha256(path)
    elif method in PROF:
        net=make_model('gan_srm' if method=='gan_srm' else 'jia_mfunet').to(device).eval()
        path=B/f'professional/{method}/seed_{seed}/best.pt';net.load_state_dict(torch.load(path,map_location=device,weights_only=True)['model']);identity['checkpoint_sha256']=sha256(path)
    elif method not in CLASSIC:raise ValueError(method)
    if (folder/'done.json').exists():
        assert json.loads((folder/'identity.json').read_text())==identity
        assert json.loads((folder/'done.json').read_text())['per_crop_sha256']==sha256(folder/'per_crop.csv.gz');print('REUSE',seed,method,flush=True);return
    write_json(folder/'identity.json',identity);rows=[];fast=np.zeros(11);started=time.monotonic()
    def record(name,start,pred,mu,nll,mixed):
        for j in range(len(pred)):
            truth=y[start+j].astype(bool);p=pred[j].astype(bool)
            row=score_crop(ids[start+j],truth,p,mu[j],nll[j],mixed[j]);row.update(score_structural(truth,p,mixed[j]));row['method']=name
            te=np.r_[(truth[1:]!=truth[:-1]).ravel(),(truth[:,1:]!=truth[:,:-1]).ravel()];pe=np.r_[(p[1:]!=p[:-1]).ravel(),(p[:,1:]!=p[:,:-1]).ravel()]
            row.update(edge_tp=int((te&pe).sum()),edge_fp=int((~te&pe).sum()),edge_fn=int((te&~pe).sum()));rows.append(row)
    for start in range(0,len(x),4):
        rgb,n,target=input_batch(x[start:start+4],y[start:start+4],device);mix=((n>0)&(n<16))[:,0].cpu().numpy();bs=len(rgb)
        if method in VARIANTS or method=='controls':
            with torch.no_grad():
                native=spatial(n.float()/16)[:,0];sym=torch.zeros_like(native,dtype=torch.float64)
                for flip in [False,True]:
                    for turn in range(4):sym+=undo_dihedral(spatial(dihedral(n.float()/16,turn,flip))[:,0],turn,flip).double()/8
                sym=sym.float()
        if method in VARIANTS:
            with torch.no_grad():
                p=net(rgb,n,native,sym);result=exact.predict(p,target_blocks(native),target_blocks(sym),n.flatten(),target_blocks(target));fast+=counts(result,n.flatten(),target)
            record(CONTEXT[method],start,unfold(result['pred']).cpu().numpy(),unfold(result['mu']).cpu().numpy(),result['nll'].reshape(bs,32,32).cpu().numpy(),mix)
        elif method=='controls':
            with torch.no_grad():
                field=build_local(expert,rgb,n);nn=field['n'];truth=target_blocks(target)
                configs=[('C0',native,dict(alpha=0.,beta=1.,coupling=0.),0,'MAP'),('C1',native,dict(alpha=0.,beta=1.,coupling=.25),5,'MAP'),('T1',sym,dict(alpha=0.,beta=1.,coupling=0.),0,'MAP'),('H1',native,h1['weights'],5,h1['decoder']),('Prior full',(1-selected['symmetry_blend'])*native+selected['symmetry_blend']*sym,selected,selected['sweeps'],selected['decoder'])]
                for name,unary,w,sweeps,decoder in configs:
                    f=hybrid_field(field,target_blocks(unary),w['alpha'],w['beta']);out=infer(f,w['coupling'],sweeps)
                    pred=out['map_blocks'] if decoder=='MAP' else marginal_decode(out['mu'],nn)
                    loss,nodes=predictive_nll(f,out,truth);nll=torch.zeros_like(nn,dtype=torch.float64);nll[nodes]=loss
                    assert torch.equal(pred.sum(1),nn)
                    record(name,start,unfold(pred).cpu().numpy(),unfold(out['mu']).cpu().numpy(),nll.reshape(bs,32,32).cpu().numpy(),mix)
                for name in ['G2','G2 no pair','G2 no cross','G2 no gibbs','G2 no symmetry']:
                    weights=dict(g2['weights'])
                    if name=='G2 no pair':weights['coupling']=0.
                    if name=='G2 no gibbs':weights['alpha']=0.
                    geometry=prepare_geometry(field,target_blocks(native if name=='G2 no symmetry' else sym))
                    f,edge=geometry_field(field,geometry,weights,remove_cross=name=='G2 no cross');out=infer(f,edge,5)
                    pred=out['map_blocks'] if g2['decoder']=='MAP' else marginal_decode(out['mu'],nn)
                    loss,nodes=predictive_nll(f,out,truth);nll=torch.zeros_like(nn,dtype=torch.float64);nll[nodes]=loss
                    assert torch.equal(pred.sum(1),nn)
                    record(name,start,unfold(pred).cpu().numpy(),unfold(out['mu']).cpu().numpy(),nll.reshape(bs,32,32).cpu().numpy(),mix)
        elif method in METHODS:
            with torch.no_grad():logits=net(rgb,n.float()/16);_,_,loss,mixed=loss_and_parts(logits,target[:,None]);pred=map_binary(logits,target[:,None])
            mu=marginals(logits,target[:,None]);record(method,start,pred[:,0].cpu().numpy(),mu[:,0].cpu().numpy(),loss.reshape(bs,32,32).cpu().numpy(),mix)
        elif method in PROF:
            with torch.no_grad():mu=net(n.float()/16).sigmoid()[:,0].cpu().numpy()
            record(PROF[method],start,mu>=.5,mu,np.zeros((bs,32,32)),mix)
        else:
            import hashlib
            predictions=[]
            for j in range(bs):
                seed_local=(seed+int.from_bytes(hashlib.sha256(ids[start+j]['crop_id'].encode()).digest()[:4],'little'))%(2**31-1000);count=n[j,0].cpu().numpy();fraction=count/16
                if method=='hard':pred=np.repeat(np.repeat(fraction>=.5,4,0),4,1)
                elif method=='ps_srm':pred,_=pixel_swapping(count,seed_local,iterations=120)
                else:pred,_=l2_regularization(fraction,seed_local,iterations=120)
                predictions.append(pred)
            pred=np.stack(predictions);record(CLASSIC[method],start,pred,pred.astype('float32'),np.zeros((bs,32,32)),mix)
        if start%128==0:print(json.dumps(dict(stage='test',seed=seed,method=method,crops=start,total=len(x),seconds=time.monotonic()-started)),flush=True)
    summaries={}
    for name in sorted({r['method'] for r in rows}):
        group=[r for r in rows if r['method']==name];m=aggregate(group);m['interior_edge_F1']=2*sum(r['edge_tp'] for r in group)/max(1,sum(2*r['edge_tp']+r['edge_fp']+r['edge_fn'] for r in group))
        if method in PROF or method in CLASSIC:m.pop('mixed_NLL',None)
        if method in CLASSIC:m.pop('mixed_Brier',None);m.pop('overall_Brier',None)
        if method in VARIANTS or method in METHODS or method=='controls':assert m['count_error_max']==0
        summaries[name]=dict(pooled=m,per_region={reg:aggregate([r for r in group if r['region']==reg]) for reg in sorted({r['region'] for r in group})})
    if method in VARIANTS:
        from agripsmnet.h1_optuna import count_metrics
        independent=count_metrics(fast);saved=summaries[CONTEXT[method]]['pooled']
        for k,v in independent.items():assert abs(v-saved['mixed_NLL' if k=='predictive_block_NLL' else k])<2e-7,(k,v,saved)
    with gzip.open(folder/'per_crop.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    write_json(folder/'summary.json',summaries);write_json(folder/'done.json',dict(complete=True,per_crop_sha256=sha256(folder/'per_crop.csv.gz'),rows=len(rows)))
    print('TRAINED_TEST_COMPLETE',seed,method,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=[17,42,73],required=True);p.add_argument('--method',choices=list(VARIANTS)+list(METHODS)+list(PROF)+list(CLASSIC)+['controls'],required=True);a=p.parse_args();evaluate(a.seed,a.method)
