"""Validation-only D4 probability averaging with unchanged fitted checkpoints."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from agripsmnet.paths import ROOT
from agripsmnet.utils import configure,seed_all,sha256,write_json
from agripsmnet.flair_moe import ContextMoE,FixedCount,VARIANTS
from agripsmnet.cross_cell import target_blocks,unfold
from agripsmnet.iou_refinement import dihedral,undo_dihedral
from agripsmnet.h1_optuna import count_metrics
from scripts.train_flair2_moe import cache,batch,counts,O

A=ROOT/'audit/flair2_d4_20261105'
ORIENTATIONS=[(turn,flip) for flip in [False,True] for turn in range(4)]

@torch.no_grad()
def predict(net,rgb,n,target,native,symmetric,exact):
    mu=torch.zeros_like(target,dtype=torch.float64);logp=[];single=None
    for turn,flip in ORIENTATIONS:
        ri,ni,yi,ai,bi=[dihedral(x,turn,flip) for x in [rgb,n,target,native,symmetric]]
        result=exact.predict(net(ri,ni,ai,bi),target_blocks(ai),target_blocks(bi),ni.flatten(),target_blocks(yi))
        if single is None:single=result
        mu+=undo_dihedral(unfold(result['mu']),turn,flip)/8
        logp.append(undo_dihedral(-result['nll'].reshape(-1,32,32),turn,flip))
    mu=target_blocks(mu);nf=n.flatten();nll=-(torch.logsumexp(torch.stack(logp),0)-math.log(8)).flatten()
    assert (mu.sum(1)-nf).abs().max()<1e-8 and nll.min()>-1e-9
    order=mu.argsort(dim=1,descending=True,stable=True);pred=torch.zeros_like(mu,dtype=torch.bool)
    pred.scatter_(1,order,torch.arange(16,device=n.device)[None]<nf[:,None])
    assert torch.equal(pred.sum(1),nf)
    return single,dict(mu=mu,pred=pred,nll=nll)

def smoke(device):
    seed_all(824);net=ContextMoE().to(device).eval();exact=FixedCount(device)
    with torch.no_grad():net.head.weight.normal_(0,.02)
    rgb=torch.rand(1,3,32,32,device=device);n=(torch.arange(1024,device=device)%2*14+1).reshape(1,1,32,32)
    y=unfold((torch.arange(16,device=device)[None]<n.flatten()[:,None]).double())
    a=torch.randn_like(y).float();b=torch.randn_like(a)
    single,ref=predict(net,rgb,n,y,a,b,exact)
    direct=exact.predict(net(rgb,n,a,b),target_blocks(a),target_blocks(b),n.flatten(),target_blocks(y))
    assert all(torch.equal(single[k],direct[k]) for k in single)
    errors=[]
    for turn,flip in [(1,False),(2,True)]:
        values=[dihedral(x,turn,flip) for x in [rgb,n,y,a,b]]
        _,out=predict(net,*values,exact)
        errors.append(float((undo_dihedral(unfold(out['mu']),turn,flip)-unfold(ref['mu'])).abs().max()))
        errors.append(float((undo_dihedral(out['nll'].reshape(1,32,32),turn,flip)-ref['nll'].reshape(1,32,32)).abs().max()))
    assert max(errors)<1e-9
    # Explicit mixture of two probability tables independently checks the NLL identity.
    z,edge,codes=exact.tables[1];p=net(rgb,n,a,b);ids=torch.tensor([0],device=device)
    lp=exact.logprob(p,target_blocks(a),target_blocks(b),ids,z,edge)
    q=lp.roll(1,1);mix=torch.stack([lp.exp(),q.exp()]).mean(0)
    assert (mix.sum(1)-1).abs().max()<1e-9
    assert ((torch.logsumexp(torch.stack([lp,q]),0)-math.log(2))-mix.log()).abs().max()<1e-9
    write_json(A/'smoke.json',dict(passed=True,identity_replay=True,d4_mu_and_nll_invariance_max_error=max(errors),normalized_probability_mixture=True,source_sha256=sha256(__file__)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['smoke','run']);args=ap.parse_args();device=configure()
    if args.action=='smoke':smoke(device);return
    check=json.loads((A/'smoke.json').read_text());assert check['passed'] and check['source_sha256']==sha256(__file__)
    protocol=json.loads((A/'protocol.json').read_text());assert protocol['split']=='val' and protocol['variants']==list(VARIANTS)
    report=dict(split='val',diagnostic_only=True,checkpoint_selection_unchanged=True,seeds={},source_sha256=sha256(__file__),protocol_sha256=sha256(A/'protocol.json'))
    for seed in [17,42,73]:
        data=cache(seed,'val',device);exact=FixedCount(device);regions=sorted({r['region'] for r in data['ids']});result={}
        for variant in VARIANTS:
            folder=O/f'seed_{seed}/{variant}'
            while not (folder/'done.json').exists():time.sleep(30)
            done=json.loads((folder/'done.json').read_text());assert done['checkpoint_sha256']==sha256(folder/'best.pt')
            saved=torch.load(folder/'best.pt',map_location=device,weights_only=True);net=ContextMoE(variant).to(device).eval();net.load_state_dict(saved['model'])
            totals={k:np.zeros(11) for k in ['single','D4']};regional={};begun=time.monotonic()
            for region in regions:
                indices=np.array([i for i,row in enumerate(data['ids']) if row['region']==region]);sums={k:np.zeros(11) for k in totals}
                for ix in np.array_split(indices,math.ceil(len(indices)/8)):
                    rgb,n,y,a,b=batch(data,ix,device)
                    single,averaged=predict(net,rgb,n,y,a,b,exact)
                    for k,v in [('single',single),('D4',averaged)]:sums[k]+=counts(v,n.flatten(),y)
                regional[region]={k:dict(sufficient_statistics=v.tolist()) for k,v in sums.items()}
                for k in totals:totals[k]+=sums[k]
            metrics={k:count_metrics(v) for k,v in totals.items()}
            assert all(abs(value-done['validation'][key])<1e-9 for key,value in metrics['single'].items())
            result[variant]=dict(checkpoint_sha256=done['checkpoint_sha256'],metrics=metrics,regions=regional,endpoint_replay=True,seconds=time.monotonic()-begun)
            write_json(A/f'seed_{seed}_{variant}.json',result[variant]);print(json.dumps(dict(seed=seed,variant=variant,metrics=metrics,seconds=result[variant]['seconds'])),flush=True)
            del net;torch.cuda.empty_cache()
        report['seeds'][str(seed)]=result
    report['three_seed_means']={variant:{mode:{key:float(np.mean([v[variant]['metrics'][mode][key] for v in report['seeds'].values()])) for key in result[variant]['metrics'][mode]} for mode in ['single','D4']} for variant in VARIANTS}
    report['passed']=True;write_json(A/'diagnostic.json',report)

if __name__=='__main__':main()
