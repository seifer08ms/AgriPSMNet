"""Count-preserving mixture of frozen experts, trained on OEM train only."""
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from agripsmnet.paths import ROOT
from agripsmnet.utils import configure, seed_all, sha256, write_json, save_checkpoint
from agripsmnet.cross_experiment import cache_dir
from agripsmnet.cross_cell import unfold
from agripsmnet.h1_optuna import prepare_record, run_model, METRICS, LOWER, fast_counts, count_metrics, boundaries, dilate, kernel
from agripsmnet.iou_refinement import marginal_decode

SEEDS = [17, 42, 73]
EXPERT_NAMES = ['C0', 'T1', 'Full']
OUT = ROOT / 'runs/moe_gate_20261105'
AUDIT = ROOT / 'audit/moe_gate_20261105'
VARIANTS = ['full', 'global', 'without_gibbs', 'without_symmetry']


def params_for(seed):
    full = json.loads((ROOT / 'runs/h1_optuna_v1/selection_locked.json').read_text())['selected']['parameters']
    return [dict(alpha=0., beta=1., coupling=0., symmetry_blend=r, sweeps=0, decoder='MAP') for r in [0.,1.]] + [full]


def records_for(seed, split, device, dataset='oem'):
    folder = cache_dir(seed, dataset, split)
    info = json.loads((folder / 'done.json').read_text())
    for name in info['files']:
        rec = torch.load(folder / name, map_location=device, weights_only=True)
        native = torch.load(ROOT / f'cache/mfunet_gibbs_v1/seed_{seed}/{dataset}/{split}' / name, map_location=device, weights_only=True)
        symmetric = torch.load(ROOT / f'cache/geometry_gibbs_v2/seed_{seed}/{dataset}/{split}' / name, map_location=device, weights_only=True)
        yield prepare_record(rec, native, symmetric)


@torch.no_grad()
def expert_pack(rec, seed):
    """Cache sufficient statistics; feature construction never reads fine targets."""
    mus, logps, reference = [], [], []
    for p in params_for(seed):
        field, result, decision = run_model(rec, p)
        logtrue = torch.zeros(len(result['mu']), dtype=torch.float64, device=result['mu'].device)
        for g, lp, ix in zip(field['groups'], result['lps'], rec['target_indices'], strict=True):
            logtrue[g['nodes']] = lp.gather(1, ix[:,None])[:,0]
        mus.append(result['mu']); logps.append(logtrue)
        reference.append(fast_counts(rec, field, result, decision).sum(0))
    mu = torch.stack(mus, 1) # cells, experts, sites
    logtrue = torch.stack(logps, 1)
    n = rec['field']['n'].long(); mixed = (n > 0) & (n < 16)
    rgb = rec['rgb'].double(); countmap = n.reshape(-1,1,32,32).double()/16
    local = F.unfold(torch.cat([rgb,countmap],1),3,padding=1).transpose(1,2).reshape(-1,36)
    entropy = -(mu.clamp_min(1e-12).log()*mu + (1-mu).clamp_min(1e-12).log()*(1-mu)).sum(-1)
    features = torch.cat([local,mu.reshape(-1,48),entropy],1)
    assert torch.isfinite(features).all() and (mu.sum(-1)-n[:,None]).abs().max()<1e-8
    return dict(features=features[mixed].cpu().float(), mixed=mixed.cpu(), n=n.cpu(),
                target=rec['target'].cpu().bool(), mu=mu[mixed].cpu(), logtrue=logtrue[mixed].cpu(),
                identities=rec['identities'], reference=torch.from_numpy(np.stack(reference)),
                crops=len(rec['identities']))


def source_identity(seed, split, dataset='oem'):
    base = ROOT/'code/agripsmnet'
    return dict(seed=seed,split=split,dataset=dataset,format_version=1,
        code={p:sha256(base/p) for p in ['cross_cell.py','h1_optuna.py','mfunet_gibbs.py','iou_refinement.py']},
        params=params_for(seed),
        inputs={x:sha256(ROOT/f'cache/{x}/seed_{seed}/{dataset}/{split}/done.json') for x in ['cross_cell_v1','mfunet_gibbs_v1','geometry_gibbs_v2']})


def collect(seed, split, device, dataset='oem'):
    path=OUT/f'packs/seed_{seed}/{dataset}_{split}.pt'; identity=source_identity(seed,split,dataset)
    if path.exists():
        stored=torch.load(path,map_location='cpu',weights_only=True)
        assert stored['identity']==identity
        return stored['packs']
    packs=[];start=time.monotonic()
    for i,rec in enumerate(records_for(seed,split,device,dataset)):
        packs.append(expert_pack(rec,seed))
        if i%50==0: print(json.dumps(dict(stage='pack',seed=seed,split=split,batch=i,seconds=time.monotonic()-start)),flush=True)
    save_checkpoint(path,dict(packs=packs,identity=identity))
    return packs


class Gate(nn.Module):
    def __init__(self,mean,std,variant='full'):
        super().__init__();self.variant=variant
        self.register_buffer('mean',mean.float());self.register_buffer('std',std.float().clamp_min(1e-4))
        mask=torch.ones(3,dtype=torch.bool)
        if variant=='without_gibbs':mask[2]=False
        if variant=='without_symmetry':mask[1]=False
        self.register_buffer('mask',mask)
        if variant=='global':self.raw=nn.Parameter(torch.zeros(3))
        else:
            self.net=nn.Sequential(nn.Linear(len(mean),32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,3))
            nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        # Removed experts also have their marginal/entropy inputs masked.
        z=(x-self.mean)/self.std
        z=z.clone()
        for e in range(3):
            if not self.mask[e]: z[:,36+16*e:36+16*(e+1)]=0;z[:,84+e]=0
        logits=self.raw[None].expand(len(x),-1) if self.variant=='global' else self.net(z)
        return logits.masked_fill(~self.mask[None],-torch.inf).softmax(-1)


def mixture_values(w, mu, lp):
    # Expert probabilities are double precision; gate normalization is redone
    # in double precision to retain the exact-count marginal invariant.
    w=w.double();w=w/w.sum(1,keepdim=True)
    m=(w[:,:,None]*mu).sum(1)
    logw=torch.where(w>0,w.clamp_min(1e-300).log(),-torch.inf)
    return m,torch.logsumexp(logw+lp,1)


@torch.no_grad()
def metric_counts(pack,w):
    mixed=pack['mixed'];n=pack['n'];truth=pack['target']
    mixed_mu,logp=mixture_values(w,pack['mu'],pack['logtrue'])
    mu=(n==16).double()[:,None].expand(-1,16).clone();mu[mixed]=mixed_mu
    assert (mu.sum(1)-n).abs().max()<1e-8
    prediction=marginal_decode(mu,n)
    assert torch.equal(prediction.sum(1),n)
    active=mixed[:,None]
    tp=(prediction&truth&active).sum();fp=(prediction&~truth&active).sum();fn=(~prediction&truth&active).sum()
    image=unfold(prediction);target=unfold(truth);k=kernel('cpu')
    bp=boundaries(image,k);by=boundaries(target,k)
    phit=(bp&dilate(dilate(by,k),k)).sum();yhit=(by&dilate(dilate(bp,k),k)).sum()
    return np.array([tp,fp,fn,truth.numel(),mixed.sum()*16,-logp.sum(),
        (mixed_mu-truth[mixed].double()).square().sum(),bp.sum(),by.sum(),phit,yhit],dtype=float)


@torch.no_grad()
def evaluate(packs,net,device,constant=None):
    if net is not None:net.eval()
    sums=np.zeros(11);weight_sum=np.zeros(3);num=0
    for p in packs:
        size=len(p['features'])
        if constant is not None:w=torch.tensor(constant).expand(size,-1)
        else:w=net(p['features'].to(device)).cpu()
        sums+=metric_counts(p,w)
        weight_sum+=w.double().sum(0).numpy();num+=size
    return dict(mean=count_metrics(sums),counts=sums.tolist(),gate_mean=(weight_sum/max(num,1)).tolist())


def references(packs):
    values=torch.stack([p['reference'] for p in packs]).sum(0).numpy()
    return {name:count_metrics(v) for name,v in zip(EXPERT_NAMES,values,strict=True)}


def rank_score(metrics,refs):
    best={m:(min if m in LOWER else max)(r[m] for r in refs.values()) for m in METRICS}
    scale={m:max(best[m]*.1,1e-8) if m in LOWER else max(1-best[m],1e-5) for m in METRICS}
    gains={m:(best[m]-metrics[m] if m in LOWER else metrics[m]-best[m])/scale[m] for m in METRICS}
    return (min(gains.values()),float(np.mean(list(gains.values()))))


def train_one(train,val,seed,rank_weight,device,variant,epochs):
    seed_all(seed)
    x=torch.cat([p['features'] for p in train]).to(device)
    mu=torch.cat([p['mu'] for p in train]).to(device)
    lp=torch.cat([p['logtrue'] for p in train]).to(device)
    y=torch.cat([p['target'][p['mixed']] for p in train]).double().to(device)
    mean=x.mean(0);std=x.std(0,unbiased=False).clamp_min(1e-4)
    net=Gate(mean,std,variant).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    refs=references(val);best_rank=(-float('inf'),-float('inf'));best_state=None;history=[]
    for epoch in range(epochs+1):
        net.train();total=0.
        if epoch:
            for idx in torch.randperm(len(x),device=device).split(2048):
                w=net(x[idx]);m,l=mixture_values(w,mu[idx],lp[idx]);target=y[idx]
                pairmask=target[:,:,None]*(1-target[:,None,:])
                pairloss=F.relu(.1-m[:,:,None]+m[:,None,:])
                ranking=((pairloss*pairmask).sum((1,2))/pairmask.sum((1,2))).mean()
                loss=-l.mean()+16*(m-target).square().mean()+rank_weight*ranking
                opt.zero_grad(set_to_none=True);loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();total+=float(loss.detach())*len(idx)
        result=evaluate(val,net,device);score=rank_score(result['mean'],refs)
        history.append(dict(epoch=epoch,train_loss=total/max(len(x),1),validation=result,rank=list(score)))
        if score>best_rank:
            best_rank=score;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};best_epoch=epoch
        if epoch%10==0: print(json.dumps(dict(stage='epoch',seed=seed,variant=variant,rank_weight=rank_weight,epoch=epoch,validation=result['mean'],score=score)),flush=True)
    net.load_state_dict(best_state)
    return net,dict(best_epoch=best_epoch,train_cells=len(x),history=history,variant=variant)


def smoke(seed,device):
    rec=next(r for r in records_for(seed,'val',device) if r['field']['groups'])
    p=expert_pack(rec,seed);deltas={}
    for e in range(3):
        w=torch.eye(3)[e].expand(len(p['features']),-1)
        v=metric_counts(p,w);expected=p['reference'][e].numpy()
        # The independent C0/T1 distributions have a MAP identical to marginal-top-count.
        deltas[EXPERT_NAMES[e]]=float(np.max(np.abs(v-expected)))
        assert np.allclose(v,expected,atol=1e-8,rtol=0),(e,v,expected)
    # Check a true distribution mixture against compact marginals/NLL.
    w=torch.tensor([.2,.3,.5],device=device,dtype=torch.float64)
    results=[run_model(rec,q)[1] for q in params_for(seed)]
    maxerr=0.
    for j,g in enumerate(rec['field']['groups']):
        mixlp=torch.logsumexp(torch.stack([r['lps'][j] for r in results],1)+w.log()[None,:,None],1)
        mixmu=mixlp.exp()@g['states'];targetmu=sum(w[e]*results[e]['mu'][g['nodes']] for e in range(3))
        maxerr=max(maxerr,float((mixmu-targetmu).abs().max()))
        assert torch.allclose(mixlp.logsumexp(1),torch.zeros(len(mixlp),device=device,dtype=torch.float64),atol=1e-10,rtol=0)
    assert maxerr<1e-10
    # Labels cannot alter the already-computed inputs or gate predictions.
    net=Gate(p['features'].mean(0),p['features'].std(0,unbiased=False).clamp_min(1e-4)).to(device)
    features=p['features'].to(device);ww=net(features)
    mm,ll=mixture_values(ww,p['mu'].to(device),p['logtrue'].to(device));loss=-ll.mean()+16*(mm-p['target'][p['mixed']].to(device).double()).square().mean();loss.backward()
    assert all(torch.isfinite(q.grad).all() for q in net.parameters())
    write_json(AUDIT/'smoke.json',dict(passed=True,onehot_statistic_max_differences=deltas,explicit_mixture_marginal_error=maxerr,finite_training_gradient=True))
    print('SMOKE PASSED',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['smoke','fit']);ap.add_argument('--device',default='cuda:0');ap.add_argument('--epochs',type=int,default=60);a=ap.parse_args()
    device=configure(a.device);OUT.mkdir(parents=True,exist_ok=True);AUDIT.mkdir(parents=True,exist_ok=True)
    if a.action=='smoke':smoke(17,device);return
    assert json.loads((AUDIT/'smoke.json').read_text())['passed']
    if (OUT/'selection_locked.json').exists():print('ALREADY LOCKED');return
    all_results={};all_refs={}
    for seed in SEEDS:
        train=collect(seed,'train',device);val=collect(seed,'val',device);all_refs[str(seed)]=references(val);all_results[str(seed)]={}
        for variant in VARIANTS:
            all_results[str(seed)][variant]={}
            for rank in [0,4,16]:
                folder=OUT/f'seed_{seed}/{variant}/rank_{rank}';folder.mkdir(parents=True,exist_ok=True)
                if (folder/'validation.json').exists():result=json.loads((folder/'validation.json').read_text())
                else:
                    net,info=train_one(train,val,seed,rank,device,variant,a.epochs)
                    result=evaluate(val,net,device)
                    save_checkpoint(folder/'gate.pt',dict(state={k:v.cpu() for k,v in net.state_dict().items()},variant=variant,rank_weight=rank,best_epoch=info['best_epoch']))
                    write_json(folder/'history.json',info);write_json(folder/'validation.json',result)
                all_results[str(seed)][variant][str(rank)]=result
        all_results[str(seed)]['uniform']=evaluate(val,None,device,constant=[1/3]*3)
        write_json(OUT/'validation_progress.json',dict(results=all_results,references=all_refs))
        del train,val
    refs={e:{m:float(np.mean([all_refs[str(s)][e][m] for s in SEEDS])) for m in METRICS} for e in EXPERT_NAMES}
    choices={};candidates={}
    for variant in VARIANTS:
        candidates[variant]={r:{m:float(np.mean([all_results[str(s)][variant][str(r)]['mean'][m] for s in SEEDS])) for m in METRICS} for r in [0,4,16]}
        choices[variant]=max(candidates[variant],key=lambda r:rank_score(candidates[variant][r],refs))
    paths=[OUT/f'seed_{s}/{v}/rank_{choices[v]}/gate.pt' for s in SEEDS for v in VARIANTS]
    write_json(OUT/'selection_locked.json',dict(choices=choices,validation=candidates,references=refs,experts=EXPERT_NAMES,seeds=SEEDS,
        checkpoint_sha256={str(p.relative_to(ROOT)):sha256(p) for p in paths},source_sha256=sha256(__file__),
        protocol_sha256=sha256(AUDIT/'protocol.json'),selection_split='oem_v1/val',locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(json.dumps(dict(stage='locked',choices=choices,validation=candidates),indent=2),flush=True)

if __name__=='__main__':main()
