"""Count-constrained Gibbs models with explicitly attributed MF-U-Net unaries."""
import argparse,csv,gzip,json,time,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .cross_cell import target_blocks,unfold,infer,predictive_nll
from .cross_experiment import cache_dir,load_cache
from .iou_refinement import refine_field,marginal_decode,differentiable_infer
from .professional_spm import make_model
from .metrics import score_crop
from .cross_metrics import score_structural,summarize
from .utils import configure,seed_all,save_checkpoint,sha256,write_json
from .paths import ROOT,assert_output

EXPERIMENT='mfunet_gibbs_v1'

def log(event,**kw):print(json.dumps(dict(event=event,**kw)),flush=True)
def protocol():return json.loads((ROOT/f'audit/{EXPERIMENT}/protocol.json').read_text())
def code_identity():
    names=['mfunet_gibbs.py','professional_spm.py','iou_refinement.py','cross_cell.py','cross_metrics.py','metrics.py']
    return {name:sha256(Path(__file__).parent/name) for name in names}


def build_logits(seed,split,dataset,device):
    folder=ROOT/f'cache/{EXPERIMENT}/seed_{seed}/{dataset}/{split}';folder.mkdir(parents=True,exist_ok=True)
    src=cache_dir(seed,dataset,split);done=json.loads((src/'done.json').read_text())
    checkpoint=ROOT/f'checkpoints/mfunet_spatial/seed_{seed}/best.pt'
    identity=dict(encoder_sha256=sha256(checkpoint),data=done['identity']['data'],architecture_sha256=sha256(Path(__file__).with_name('professional_spm.py')),encoder_batch=16,cache_batch=done['identity']['batch'])
    if (folder/'done.json').exists():
        if json.loads((folder/'done.json').read_text())['identity']!=identity:raise ValueError('MF-U-Net cache identity changed')
        return folder
    net=make_model('jia_mfunet').to(device).eval().requires_grad_(False)
    saved=torch.load(checkpoint,map_location=device,weights_only=True);net.load_state_dict(saved['model'])
    with torch.no_grad():
        for i in range(0,len(done['files']),2):
            names=done['files'][i:i+2]
            records=[torch.load(src/name,map_location=device,weights_only=True) for name in names]
            sizes=[r['field']['shape'][0] for r in records]
            counts=torch.cat([r['field']['n'].reshape(size,1,32,32).float() for r,size in zip(records,sizes,strict=True)])
            logits=net(counts/16)[:,0]
            if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite MF-U-Net logits')
            for name,rec,pred in zip(names,records,logits.split(sizes),strict=True):
                save_checkpoint(folder/name,dict(logits=target_blocks(pred).cpu(),identities=rec['identities']))
            if i%60==0:log('unary_cache',seed=seed,split=split,dataset=dataset,batches=i+1,total=len(done['files']))
    write_json(folder/'done.json',dict(identity=identity,files=done['files']))
    return folder


def load_records(seed,split,device):
    records=load_cache(cache_dir(seed,'oem',split),device)
    folder=build_logits(seed,split,'oem',device)
    names=json.loads((folder/'done.json').read_text())['files']
    for rec,name in zip(records,names,strict=True):
        item=torch.load(folder/name,map_location=device,weights_only=True)
        assert item['identities']==rec['identities'];rec['mfunet_logits']=item['logits']
    return records


def hybrid_field(field,logits,alpha,beta):
    tempered=dict(field,groups=[dict(g,lp0=g['lp0']*alpha) for g in field['groups']])
    return refine_field(tempered,logits*beta)


class Coefficients(nn.Module):
    def __init__(self,alpha=.25,beta=1.,coupling=.25):
        super().__init__();values=torch.tensor([alpha/2,beta/4,coupling/4])
        self.raw=nn.Parameter(torch.logit(values))
    def forward(self):
        v=torch.sigmoid(self.raw)*self.raw.new_tensor([2.,4.,4.])
        return dict(alpha=v[0],beta=v[1],coupling=v[2])


def validate(records,weights):
    totals={name:dict(tp=0,fp=0,fn=0,exact=0,mixed=0,nll=0.,brier=0.) for name in ['MAP','marginal_topk']}
    with torch.no_grad():
        for rec in records:
            field=hybrid_field(rec['field'],rec['mfunet_logits'],weights['alpha'],weights['beta'])
            r=infer(field,weights['coupling'],5);loss,nodes=predictive_nll(field,r,rec['target'])
            truth=rec['target'][nodes].bool()
            for name,pred in [('MAP',r['map_blocks']),('marginal_topk',marginal_decode(r['mu'],field['n']))]:
                assert torch.equal(pred.sum(1),field['n'])
                p=pred[nodes];t=totals[name];t['tp']+=int((p&truth).sum());t['fp']+=int((p&~truth).sum());t['fn']+=int((~p&truth).sum())
                t['exact']+=int((p==truth).all(1).sum());t['mixed']+=len(nodes);t['nll']+=float(loss.sum())
                t['brier']+=float((r['mu'][nodes]-truth.double()).square().sum())
    return {k:dict(mixed_IoU=v['tp']/(v['tp']+v['fp']+v['fn']),mixed_F1=2*v['tp']/(2*v['tp']+v['fp']+v['fn']),
                   mixed_exact_match_ratio=v['exact']/v['mixed'],predictive_block_NLL=v['nll']/v['mixed'],
                   mixed_Brier=v['brier']/(16*v['mixed']),mixed_hamming_loss=(v['fp']+v['fn'])/(16*v['mixed']),mixed_blocks=v['mixed']) for k,v in totals.items()}


def pick(metrics):return min(metrics,key=lambda k:(-metrics[k]['mixed_IoU'],metrics[k]['predictive_block_NLL'],k!='MAP'))
def rank(metrics,decoder):return (-metrics[decoder]['mixed_IoU'],metrics[decoder]['predictive_block_NLL'])


def fit(seed,device):
    p=protocol();cfg=p['optimizer'];out=assert_output(ROOT/f'runs/{EXPERIMENT}/seed_{seed}');out.mkdir(parents=True,exist_ok=True)
    identity=dict(code=code_identity(),protocol_sha256=sha256(ROOT/f'audit/{EXPERIMENT}/protocol.json'),seed=seed,
                  encoder_sha256=sha256(ROOT/f'checkpoints/mfunet_spatial/seed_{seed}/best.pt'),
                  train_cache=sha256(cache_dir(seed,'oem','train')/'done.json'),val_cache=sha256(cache_dir(seed,'oem','val')/'done.json'))
    if (out/'identity.json').exists() and json.loads((out/'identity.json').read_text())!=identity:raise ValueError('Hybrid training identity changed')
    write_json(out/'identity.json',identity)
    if (out/'selection_locked.json').exists():log('already_locked',seed=seed);return
    seed_all(seed);val=load_records(seed,'val',device);anchors=[]
    for anchor in p['anchors']:
        weights={k:anchor[k] for k in ['alpha','beta','coupling']};metrics=validate(val,weights);decoder=pick(metrics)
        anchors.append(dict(name=anchor['name'],weights=weights,validation=metrics,decoder=decoder,epoch=0))
    best=min(anchors,key=lambda x:rank(x['validation'],x['decoder']));best_epoch=0
    write_json(out/'anchor_validation.json',anchors);write_json(out/'best_selection.json',best)
    net=Coefficients(**p['training_initial_weights']).to(device);optimizer=torch.optim.Adam(net.parameters(),lr=cfg['learning_rate'])
    history=[];start=1
    if (out/'last.pt').exists():
        saved=torch.load(out/'last.pt',map_location=device,weights_only=True);net.load_state_dict(saved['state']);optimizer.load_state_dict(saved['optimizer'])
        start=saved['epoch']+1;history=saved['history'];best=saved['best'];best_epoch=best['epoch']
        write_json(out/'best_selection.json',best)
    train=load_records(seed,'train',device);active=[i for i,r in enumerate(train) if r['field']['groups']]
    log('training_start',seed=seed,anchors=anchors,train_records=len(active))
    for epoch in range(start,cfg['epochs']+1):
        rng=np.random.default_rng(seed+epoch*7919);start_time=time.monotonic();total=number=0
        for index in rng.permutation(active):
            rec=train[int(index)];optimizer.zero_grad(set_to_none=True);weights=net()
            field=hybrid_field(rec['field'],rec['mfunet_logits'],weights['alpha'],weights['beta'])
            # The cross-edge coefficient remains differentiable through the exact
            # checkerboard updates; the frozen encoder is never updated.
            result=differentiable_solver(field,weights['coupling'],5)
            losses,nodes=predictive_nll(field,result,rec['target'])
            brier=(result['mu'][nodes]-rec['target'][nodes].double()).square().mean()
            loss=losses.mean()+16*brier
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['gradient_clip'],error_if_nonfinite=True);optimizer.step()
            total+=float(loss.detach())*len(nodes);number+=len(nodes)
        weights={k:float(v.detach()) for k,v in net().items()};metrics=validate(val,weights);decoder=pick(metrics)
        if rank(metrics,decoder)<rank(best['validation'],best['decoder']):
            best=dict(name='H1_trained_hybrid',weights=weights,validation=metrics,decoder=decoder,epoch=epoch);best_epoch=epoch
            write_json(out/'best_selection.json',best)
        row=dict(epoch=epoch,train_objective=total/number,weights=weights,validation=metrics,decoder=decoder,best_epoch=best_epoch,seconds=time.monotonic()-start_time)
        history.append(row);write_json(out/'history.json',history)
        save_checkpoint(out/'last.pt',dict(state=net.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,history=history,best=best))
        log('epoch',seed=seed,**row)
        if epoch>=cfg['min_epochs'] and epoch-best_epoch>=cfg['patience']:break
    replay=validate(val,best['weights'])
    assert max(abs(replay[k][m]-best['validation'][k][m]) for k in replay for m in replay[k])<1e-8
    lock=dict(identity=identity,seed=seed,selected=best,anchors=anchors,sweeps=5,trainable_parameters=3,
              locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write_json(out/'selection_locked.json',lock);log('locked',seed=seed,selection=best)


def differentiable_solver(field,weight,sweeps):
    from .cross_cell import external_field
    mu=field['base_mu'];lps=[g['lp0'] for g in field['groups']]
    weights=weight.double().expand(len(field['a']))
    for _ in range(sweeps):
        for color in [0,1]:
            h=external_field(mu,field['a'],field['b'],weights)
            for j,g in enumerate(field['groups']):
                ids=(field['color'][g['nodes']]==color).nonzero().flatten()
                if len(ids):
                    lp=torch.log_softmax(g['lp0'][ids]-h[g['nodes'][ids]]@g['states'].T,1)
                    lps[j]=lps[j].index_copy(0,ids,lp);mu=mu.index_copy(0,g['nodes'][ids],lp.exp()@g['states'])
    return dict(mu=mu,lps=lps)


def evaluate(seed,dataset,device):
    p=protocol()
    for s in p['seeds']:
        if not (ROOT/f'runs/{EXPERIMENT}/seed_{s}/selection_locked.json').exists():raise ValueError('All hybrid seeds must be locked first')
    out=ROOT/f'runs/{EXPERIMENT}/seed_{seed}';lock=json.loads((out/'selection_locked.json').read_text())
    if lock['identity']['code']!=code_identity():raise ValueError('Hybrid code changed after selection lock')
    if sha256(ROOT/f'checkpoints/mfunet_spatial/seed_{seed}/best.pt')!=lock['identity']['encoder_sha256']:raise ValueError('Encoder changed')
    folder=build_logits(seed,'test',dataset,device);names=json.loads((folder/'done.json').read_text())['files']
    source=cache_dir(seed,dataset,'test');stages={'C0':dict(alpha=0.,beta=1.,coupling=0.),'C1':dict(alpha=0.,beta=1.,coupling=.25),'H1':lock['selected']['weights']}
    rows={k:[] for k in [*stages,'MFUNet_native']};maxerr=0.;diagrams=[];chosen=set()
    for index,name in enumerate(names):
        rec=torch.load(source/name,map_location=device,weights_only=True);logits=torch.load(folder/name,map_location=device,weights_only=True)
        assert logits['identities']==rec['identities'];logits=logits['logits'];field=rec['field'];shape=field['shape']
        truth=unfold(rec['target']).cpu().numpy();mixed=((field['n']>0)&(field['n']<16)).reshape(shape).cpu().numpy()
        for i,identity in enumerate(rec['identities']):
            if len(chosen)<8 and mixed[i].any():chosen.add(identity['crop_id'])
        with torch.no_grad():
            for stage,weights in list(stages.items())+[('MFUNet_native',None)]:
                if stage=='MFUNet_native':
                    prob=unfold(logits.sigmoid()).cpu().numpy();maps=prob>=.5;nll=np.zeros(shape)
                else:
                    f=hybrid_field(field,logits,weights['alpha'],weights['beta']);result=infer(f,weights['coupling'],5,True)
                    if any(b>a+1e-7 for a,b in zip(result['free_energy'],result['free_energy'][1:])):raise AssertionError('Free energy ascent')
                    decoder=lock['selected']['decoder'] if stage=='H1' else 'MAP'
                    decision=result['map_blocks'] if decoder=='MAP' else marginal_decode(result['mu'],field['n'])
                    assert torch.equal(decision.sum(1),field['n']);maxerr=max(maxerr,result['max_count_error'])
                    losses,nodes=predictive_nll(f,result,rec['target']);n=torch.zeros_like(field['n'],dtype=torch.float64);n[nodes]=losses
                    nll=n.reshape(shape).cpu().numpy();maps=unfold(decision).cpu().numpy();prob=unfold(result['mu']).float().cpu().numpy()
                for i,identity in enumerate(rec['identities']):
                    row=score_crop(identity,truth[i],maps[i],prob[i],nll[i],mixed[i]);row.update(score_structural(truth[i],maps[i],mixed[i]));rows[stage].append(row)
                    if identity['crop_id'] in chosen:
                        diagrams.append(dict(stage=stage,crop_id=identity['crop_id'],target=truth[i],prediction=maps[i],probability=prob[i]))
        if index%30==0:log('evaluation_progress',seed=seed,dataset=dataset,batches=index+1,total=len(names))
    dest=out/'evaluation'/dataset;dest.mkdir(parents=True,exist_ok=True)
    for stage,values in rows.items():
        with gzip.open(dest/f'{stage}_per_crop.csv.gz','wt',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    summaries={stage:summarize(values) for stage,values in rows.items()};summaries['MFUNet_native'].pop('predictive_block_NLL')
    write_json(dest/'summary.json',dict(seed=seed,dataset=dataset,results=summaries,lock=lock,max_marginal_count_residual=maxerr))
    np.savez_compressed(dest/'qualitative.npz',**{f'{i}_{k}':v for i,d in enumerate(diagrams) for k,v in d.items()})
    log('evaluation_complete',seed=seed,dataset=dataset,results=summaries)


if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('action',choices=['fit','evaluate']);q.add_argument('--seed',type=int,required=True);q.add_argument('--dataset',choices=['oem','deepglobe','loveda'],default='oem');q.add_argument('--device',default='cuda:0');a=q.parse_args();d=configure(a.device)
    if a.action=='fit':fit(a.seed,d)
    else:evaluate(a.seed,a.dataset,d)
