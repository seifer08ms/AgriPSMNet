"""Train contextual mixtures on locked, geographically separated DynamicEarthNet splits."""
import argparse,json,time,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from agripsmnet.paths import ROOT,assert_training_data
from agripsmnet.utils import configure,seed_all,sha256,write_json,save_checkpoint
from agripsmnet.data import load_split,input_batch
from agripsmnet.professional_spm import make_model
from agripsmnet.iou_refinement import dihedral,undo_dihedral
from agripsmnet.cross_cell import target_blocks,unfold
from agripsmnet.h1_optuna import boundaries,dilate,kernel,count_metrics
from agripsmnet.flair_moe import ContextMoE,FixedCount,VARIANTS
from scripts.train_moe_gate import rank_score
D=ROOT/'data/dynamic_training_v1';O=ROOT/'runs/dynamic_context_moe_20261105';A=ROOT/'audit/dynamic_training_20261105';SEEDS=[17,42,73]


def encoder_path(seed):return ROOT/f'runs/dynamic_training_20261105/professional/jia_mfunet/seed_{seed}/best.pt'


def cache(seed,split,device):
    assert split in ['train','val'];x,y,ids=load_split(D,split);path=encoder_path(seed)
    done=json.loads(path.with_name('done.json').read_text());assert done['checkpoint_sha256']==sha256(path)
    folder=O/f'cache/seed_{seed}/{split}';folder.mkdir(parents=True,exist_ok=True)
    identity=dict(weights_sha256=sha256(path),data={n:sha256(D/f'{split}_{n}') for n in ['x.npy','y.npy','ids.csv']},source_sha256=sha256(__file__))
    if (folder/'done.json').exists():
        old=json.loads((folder/'done.json').read_text());assert old['identity']==identity
        for k in ['native','symmetric']:assert old['sha256'][k]==sha256(folder/f'{k}.npy')
    else:
        net=make_model('jia_mfunet').to(device).eval().requires_grad_(False);net.load_state_dict(torch.load(path,map_location=device,weights_only=True)['model'])
        arrays={k:np.lib.format.open_memmap(folder/f'{k}.npy',mode='w+',dtype='float32',shape=y.shape) for k in ['native','symmetric']}
        with torch.no_grad():
            for start in range(0,len(x),8):
                indices=np.array([j for j in range(start,min(start+8,len(x))) if int(ids[j]['mixed_cells'])>0],dtype=int)
                arrays['native'][start:start+8]=0.;arrays['symmetric'][start:start+8]=0.
                if not len(indices):continue
                rgb,n,target=input_batch(x[indices],y[indices],device);frac=n.float()/16
                native=net(frac)[:,0];sym=torch.zeros_like(native,dtype=torch.float64)
                for flip in [False,True]:
                    for turn in range(4):sym+=undo_dihedral(net(dihedral(frac,turn,flip))[:,0],turn,flip).double()/8
                arrays['native'][indices]=native.cpu().numpy();arrays['symmetric'][indices]=sym.float().cpu().numpy()
                if start%256==0:print(json.dumps(dict(stage='teacher_cache',seed=seed,split=split,crops=start,total=len(x))),flush=True)
        for a in arrays.values():a.flush()
        del arrays,net;torch.cuda.empty_cache()
        write_json(folder/'done.json',dict(identity=identity,sha256={k:sha256(folder/f'{k}.npy') for k in ['native','symmetric']}))
    return dict(x=x,y=y,ids=ids,native=np.load(folder/'native.npy',mmap_mode='r'),symmetric=np.load(folder/'symmetric.npy',mmap_mode='r'),identity=identity)


def batch(data,indices,device,augment=False):
    x,y=data['x'][indices],data['y'][indices];rgb,n,target=input_batch(x,y,device)
    native=torch.from_numpy(np.array(data['native'][indices],copy=True)).to(device);sym=torch.from_numpy(np.array(data['symmetric'][indices],copy=True)).to(device)
    if augment:
        turn=int(torch.randint(4,()).item());flip=bool(torch.randint(2,()).item())
        rgb,n,target,native,sym=[dihedral(a,turn,flip) for a in [rgb,n,target,native,sym]]
    return rgb,n,target,native,sym


@torch.no_grad()
def counts(result,n,target):
    pred=result['pred'];truth=target_blocks(target).bool();active=((n>0)&(n<16))[:,None]
    tp=(pred&truth&active).sum();fp=(pred&~truth&active).sum();fn=(~pred&truth&active).sum()
    k=kernel(pred.device);a=boundaries(unfold(pred),k);b=boundaries(target.bool(),k)
    phit=(a&dilate(dilate(b,k),k)).sum();thit=(b&dilate(dilate(a,k),k)).sum()
    return torch.stack([tp,fp,fn,tp.new_tensor(truth.numel()),active.sum()*16,result['nll'].sum(),((result['mu']-truth.double()).square()*active).sum(),a.sum(),b.sum(),phit,thit]).double().cpu().numpy()


@torch.no_grad()
def evaluate(net,data,exact,device,expert=None):
    net.eval();sums=np.zeros(11)
    for indices in np.array_split(np.arange(len(data['x'])),math.ceil(len(data['x'])/8)):
        rgb,n,target,native,sym=batch(data,indices,device)
        params=net(rgb,n,native,sym)
        result=exact.predict(params,target_blocks(native),target_blocks(sym),n.flatten(),target_blocks(target),expert)
        sums+=counts(result,n.flatten(),target)
    return count_metrics(sums)


def fit(seed,variant,train,val,device):
    seed_all(seed+8191);folder=O/f'seed_{seed}/{variant}';folder.mkdir(parents=True,exist_ok=True)
    identity=dict(seed=seed,variant=variant,train=train['identity'],val=val['identity'],sources={p.name:sha256(p) for p in [Path(__file__),ROOT/'code/agripsmnet/flair_moe.py']},protocol_sha256=sha256(A/'protocol.json'))
    if (folder/'identity.json').exists():assert json.loads((folder/'identity.json').read_text())==identity
    write_json(folder/'identity.json',identity)
    if (folder/'done.json').exists():
        done=json.loads((folder/'done.json').read_text());assert done['checkpoint_sha256']==sha256(folder/'best.pt');return
    net=ContextMoE(variant).to(device);exact=FixedCount(device);opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.001)
    refs_path=O/f'seed_{seed}/references.json'
    if refs_path.exists():refs=json.loads(refs_path.read_text())
    else:
        refs={e:evaluate(net,val,exact,device,e) for e in ['C0','T1']};write_json(refs_path,refs)
    active=np.array([i for i,r in enumerate(train['ids']) if int(r['mixed_cells'])>0]);assert len(active)
    best=(-float('inf'),-float('inf'));history=[];start=0
    if (folder/'last.pt').exists():
        saved=torch.load(folder/'last.pt',map_location=device,weights_only=True);net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);history=saved['history'];best=tuple(saved['best']);start=saved['epoch']+1
    for epoch in range(start,41):
        seed_all(seed+8191+epoch*1901);begun=time.monotonic();total=ncells=0
        if epoch:
            net.train();permutation=np.random.permutation(active)
            for indices in np.array_split(permutation,math.ceil(len(permutation)/8)):
                rgb,n,target,native,sym=batch(train,indices,device,True)
                params=net(rgb,n,native,sym);loss,size=exact.loss(params,target_blocks(native),target_blocks(sym),n.flatten(),target_blocks(target))
                assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);opt.step()
                total+=float(loss.detach())*size;ncells+=size
        metrics=evaluate(net,val,exact,device);rank=rank_score(metrics,refs)
        row=dict(epoch=epoch,training_loss=total/max(ncells,1),validation=metrics,rank=list(rank),seconds=time.monotonic()-begun)
        history.append(row)
        if rank>best:
            best=rank;save_checkpoint(folder/'best.pt',dict(model=net.state_dict(),variant=variant,epoch=epoch,validation=metrics,rank=list(rank)))
        write_json(folder/'history.json',history)
        save_checkpoint(folder/'last.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),history=history,best=list(best),epoch=epoch))
        print(json.dumps(dict(stage='context_training',seed=seed,variant=variant,**row)),flush=True)
    selected=torch.load(folder/'best.pt',map_location=device,weights_only=True);net.load_state_dict(selected['model']);replay=evaluate(net,val,exact,device)
    assert all(abs(replay[k]-selected['validation'][k])<1e-9 for k in replay)
    write_json(folder/'done.json',dict(complete=True,checkpoint_sha256=sha256(folder/'best.pt'),epoch=selected['epoch'],validation=replay,parameters=sum(p.numel() for p in net.parameters())))
    del net,exact;torch.cuda.empty_cache()


def smoke(device):
    seed_all(17);exact=FixedCount(device);net=ContextMoE().to(device)
    rgb=torch.rand(1,3,32,32,device=device);n=(torch.arange(1024,device=device)%17).reshape(1,1,32,32)
    a=torch.randn(1,128,128,device=device);b=torch.randn_like(a);target=(torch.arange(16,device=device)[None]<n.flatten()[:,None]).double()
    params=net(rgb,n,a,b);out=exact.predict(params,target_blocks(a),target_blocks(b),n.flatten(),target)
    unscored=exact.predict(params,target_blocks(a),target_blocks(b),n.flatten())
    assert torch.equal(out['pred'],unscored['pred']) and torch.equal(out['mu'],unscored['mu'])
    loss,size=exact.loss(params,target_blocks(a),target_blocks(b),n.flatten(),target);loss.backward()
    assert net.head.weight.grad.abs().max()>0 and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    assert net.head.weight.grad[16:40].abs().max()>0 and net.head.weight.grad[40:46].abs().max()>0
    for flip in [False,True]:
        for turn in range(4):
            transformed=dihedral(unfold(target),turn,flip)
            expected=dihedral(n,turn,flip).flatten()
            assert torch.equal(target_blocks(transformed).sum(1),expected)
    from agripsmnet.metrics import score_crop,aggregate
    ref=aggregate([score_crop(dict(crop_id='synthetic',region='synthetic'),unfold(target)[0].bool().cpu().numpy(),unfold(out['pred'])[0].cpu().numpy(),unfold(out['mu'])[0].cpu().numpy(),out['nll'].reshape(1,32,32)[0].cpu().numpy(),((n>0)&(n<16))[0,0].cpu().numpy())])
    quick=count_metrics(counts(out,n.flatten(),unfold(target)))
    assert all(abs(v-ref['mixed_NLL' if k=='predictive_block_NLL' else k])<2e-7 for k,v in quick.items())
    # Exact enumeration equals an independent coefficient dynamic program for the count normalizer.
    logits=target_blocks(b).double();maxerr=0.
    for c in [1,4,8,12,15]:
        ids=(n.flatten()==c).nonzero().flatten()[:3];z,edge,codes=exact.tables[c];v=logits[ids]
        coeff=torch.full((len(ids),17),-torch.inf,device=device,dtype=torch.float64);coeff[:,0]=0
        for j in range(16):coeff=torch.logaddexp(coeff,F.pad(coeff[:,:-1]+v[:,j,None],(1,0),value=-torch.inf))
        maxerr=max(maxerr,float((coeff[:,c]-torch.logsumexp(v@z.T,1)).abs().max()))
    assert maxerr<1e-10
    # RGB ablation must be exactly invariant to changing RGB; all six forward/loss paths must work.
    for variant in VARIANTS:
        m=ContextMoE(variant).to(device);p=m(rgb,n,a,b);v,k=exact.loss(p,logits,logits,n.flatten(),target);v.backward();assert torch.isfinite(v)
        if variant=='without_rgb':
            q=m(rgb*0,n,a,b);assert all(torch.equal(p[k],q[k]) for k in p)
    write_json(A/'context_smoke.json',dict(passed=True,count_error=float((out['mu'].sum(1)-n.flatten()).abs().max()),enumeration_dp_logZ_error=maxerr,gradients_finite=True,all_variants=True))
    print('CONTEXT_SMOKE_PASSED',maxerr,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','fit','lock']);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--variant',choices=VARIANTS);a=p.parse_args();device=configure();O.mkdir(parents=True,exist_ok=True)
    if a.action=='smoke':smoke(device);return
    if a.action=='lock':
        files={};results={}
        for seed in SEEDS:
            for variant in VARIANTS:
                folder=O/f'seed_{seed}/{variant}';done=json.loads((folder/'done.json').read_text());assert done['checkpoint_sha256']==sha256(folder/'best.pt')
                files[str((folder/'best.pt').relative_to(ROOT))]=sha256(folder/'best.pt');results[f'{seed}/{variant}']=done
        write_json(O/'selection_locked.json',dict(checkpoints=files,results=results,protocol_sha256=sha256(A/'protocol.json'),source_sha256=sha256(__file__),module_sha256=sha256(ROOT/'code/agripsmnet/flair_moe.py'),locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())));return
    assert_training_data(D);assert json.loads((A/'context_smoke.json').read_text())['passed'];assert a.seed is not None
    train=cache(a.seed,'train',device);val=cache(a.seed,'val',device)
    for variant in ([a.variant] if a.variant else VARIANTS):fit(a.seed,variant,train,val,device)
if __name__=='__main__':main()
