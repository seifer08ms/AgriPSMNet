"""Joint validation-only Optuna optimization of the frozen H1 model family."""
import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .paths import ROOT, assert_output
from .utils import configure, sha256, write_json, fingerprint
from .cross_cell import unfold, state_index, infer, predictive_nll
from .cross_experiment import cache_dir, load_cache
from .mfunet_gibbs import hybrid_field
from .iou_refinement import marginal_decode
from .metrics import score_crop
from .cross_metrics import score_structural, summarize

EXPERIMENT='h1_optuna_relative_v1'
SEEDS=[17,42,73]
METRICS=['mixed_IoU','mixed_F1','overall_accuracy','boundary_F1_2px','predictive_block_NLL','mixed_Brier']
LOWER={'predictive_block_NLL','mixed_Brier'}
OBJECTIVES=['mixed_IoU','boundary_F1_2px','predictive_block_NLL','mixed_Brier']
ROOT_OUT=ROOT/f'runs/{EXPERIMENT}'
AUDIT=ROOT/f'audit/{EXPERIMENT}'


def log(event,**kwargs):
    print(json.dumps(dict(event=event,**kwargs),ensure_ascii=False),flush=True)


def identity():
    names=['h1_optuna_relative.py','mfunet_gibbs.py','professional_spm.py','cross_cell.py','cross_experiment.py','cross_metrics.py','metrics.py','iou_refinement.py']
    return dict(code={n:sha256(Path(__file__).with_name(n)) for n in names},
                protocol=sha256(AUDIT/'protocol.json'),
                encoders={str(s):sha256(ROOT/f'checkpoints/mfunet_spatial/seed_{s}/best.pt') for s in SEEDS},
                validation_caches={str(s):sha256(cache_dir(s,'oem','val')/'done.json') for s in SEEDS},
                native_unaries={str(s):sha256(ROOT/f'cache/mfunet_gibbs_v1/seed_{s}/oem/val/done.json') for s in SEEDS},
                symmetric_unaries={str(s):sha256(ROOT/f'cache/geometry_gibbs_v2/seed_{s}/oem/val/done.json') for s in SEEDS})


def kernel(device):
    return torch.tensor([[0,1,0],[1,1,1],[0,1,0]],dtype=torch.float32,device=device)[None,None]


def boundaries(mask,k):
    return mask & (F.conv2d(mask[:,None].float(),k,padding=1)[:,0]<5)


def dilate(mask,k):
    return F.conv2d(mask[:,None].float(),k,padding=1)[:,0]>0


def prepare_record(rec,native,symmetric):
    assert native['identities']==rec['identities']==symmetric['identities']
    rec['native']=native['logits'];rec['symmetric']=symmetric['logits']
    rec['kernel']=kernel(rec['target'].device)
    rec['truth_map']=unfold(rec['target']).bool()
    rec['truth_boundary']=boundaries(rec['truth_map'],rec['kernel'])
    rec['truth_boundary_d2']=dilate(dilate(rec['truth_boundary'],rec['kernel']),rec['kernel'])
    rec['target_indices']=[state_index(g['states'],rec['target'][g['nodes']]) for g in rec['field']['groups']]
    return rec


def load_validation(device):
    result={}
    for seed in SEEDS:
        folder=cache_dir(seed,'oem','val');names=json.loads((folder/'done.json').read_text())['files']
        records=load_cache(folder,device)
        h1_reference=json.loads((ROOT/f'runs/mfunet_gibbs_v1/seed_{seed}/selection_locked.json').read_text())['selected']
        for rec,name in zip(records,names,strict=True):
            native=torch.load(ROOT/f'cache/mfunet_gibbs_v1/seed_{seed}/oem/val'/name,map_location=device,weights_only=True)
            symmetric=torch.load(ROOT/f'cache/geometry_gibbs_v2/seed_{seed}/oem/val'/name,map_location=device,weights_only=True)
            prepare_record(rec,native,symmetric)
            rec['h1_reference']=h1_reference
        result[seed]=records
    return result


def run_model(rec,params,diagnostics=False):
    if params.get('weight_mode','relative')=='relative':
        ref=rec['h1_reference']
        params=dict(params,**{k:params[k]*ref['weights'][k] for k in ['alpha','beta','coupling']})
        if params['decoder']=='H1':params['decoder']=ref['decoder']
    ratio=params['symmetry_blend']
    logits=rec['native'] if ratio==0 else rec['symmetric'] if ratio==1 else (1-ratio)*rec['native']+ratio*rec['symmetric']
    field=hybrid_field(rec['field'],logits,params['alpha'],params['beta'])
    result=infer(field,params['coupling'],params['sweeps'],diagnostics)
    decision=result['map_blocks'] if params['decoder']=='MAP' else marginal_decode(result['mu'],field['n'])
    assert torch.equal(decision.sum(1),field['n'])
    return field,result,decision


@torch.no_grad()
def fast_counts(rec,field,result,prediction):
    """Per-crop sufficient statistics; fine labels are accessed only here."""
    batch=field['shape'][0];truth=rec['target'].bool()
    mixed=((field['n']>0)&(field['n']<16))[:,None]
    summ=lambda v:v.reshape(batch,-1).double().sum(1)
    tp=summ(prediction&truth&mixed);fp=summ(prediction&~truth&mixed);fn=summ(~prediction&truth&mixed)
    mixed_pixels=summ(mixed.expand_as(truth))
    nll=torch.zeros_like(field['n'],dtype=torch.float64)
    for g,lp,ix in zip(field['groups'],result['lps'],rec['target_indices'],strict=True):
        nll[g['nodes']]=-lp.gather(1,ix[:,None])[:,0]
    brier=summ((result['mu']-truth.double()).square()*mixed)
    image=unfold(prediction);bp=boundaries(image,rec['kernel']);d2=dilate(dilate(bp,rec['kernel']),rec['kernel'])
    by=rec['truth_boundary']
    return torch.stack([tp,fp,fn,torch.full_like(tp,128*128),mixed_pixels,summ(nll),brier,
                        summ(bp),summ(by),summ(bp&rec['truth_boundary_d2']),summ(by&d2)],1).cpu().numpy()


def count_metrics(v):
    tp,fp,fn,total,pixels,nll,brier,bp,by,phit,yhit=map(float,v)
    ratio=lambda a,b: a/b if b else 1.
    precision=ratio(phit,bp);recall=ratio(yhit,by)
    return dict(mixed_IoU=ratio(tp,tp+fp+fn),mixed_F1=ratio(2*tp,2*tp+fp+fn),
                overall_accuracy=1-(fp+fn)/total,boundary_F1_2px=2*precision*recall/(precision+recall) if precision+recall else 0.,
                predictive_block_NLL=nll/(pixels/16) if pixels else None,mixed_Brier=brier/pixels if pixels else None)


@torch.no_grad()
def validate(records,parameters):
    per_seed={};per_region={};max_residual=0.
    for seed,recs in records.items():
        params=parameters[seed] if seed in parameters else parameters
        arrays=[];regions=[]
        for rec in recs:
            f,result,decision=run_model(rec,params)
            max_residual=max(max_residual,result['max_count_error'])
            arrays.append(fast_counts(rec,f,result,decision));regions.extend(i['region'] for i in rec['identities'])
        values=np.concatenate(arrays);regions=np.array(regions)
        per_seed[str(seed)]=count_metrics(values.sum(0))
        per_region[str(seed)]={name:count_metrics(values[regions==name].sum(0)) for name in sorted(set(regions))}
    means={k:float(np.mean([r[k] for r in per_seed.values()])) for k in METRICS}
    assert all(np.isfinite(v) for v in means.values()) and max_residual<1e-8
    return dict(mean=means,per_seed=per_seed,per_region=per_region,max_marginal_count_residual=max_residual)


def references(records):
    h1={}
    for seed in SEEDS:
        x=json.loads((ROOT/f'runs/mfunet_gibbs_v1/seed_{seed}/selection_locked.json').read_text())['selected']
        h1[seed]=dict(**x['weights'],symmetry_blend=0.,sweeps=5,decoder=x['decoder'],weight_mode='absolute')
    c0=dict(alpha=0.,beta=1.,coupling=0.,symmetry_blend=0.,sweeps=0,decoder='MAP',weight_mode='absolute')
    values=dict(H1=validate(records,h1),C0=validate(records,c0))
    for seed in SEEDS:
        old=json.loads((ROOT/f'runs/mfunet_gibbs_v1/seed_{seed}/selection_locked.json').read_text())['selected']
        for name,value in values['H1']['per_seed'][str(seed)].items():
            if name in old['validation'][old['decoder']]:
                assert abs(value-old['validation'][old['decoder']][name])<2e-7,(seed,name,value)
    values['best']={k:(min if k in LOWER else max)(values[m]['mean'][k] for m in ['H1','C0']) for k in METRICS}
    values['scales']={k:max(values['best'][k]*.1,1e-8) if k in LOWER else max(1-values['best'][k],1e-5) for k in METRICS}
    return values


def scores(validation,reference):
    m=validation['mean'];best=reference['best'];scale=reference['scales']
    gains={k:(best[k]-m[k] if k in LOWER else m[k]-best[k])/scale[k] for k in METRICS}
    constraints=[-gains[k]-1e-10 for k in METRICS]
    h1=reference['H1']['mean']
    h1_ok=all((h1[k]-m[k] if k in LOWER else m[k]-h1[k])>=-1e-12 for k in METRICS)
    worst=min(gains.values());average=float(np.mean(np.clip(list(gains.values()),-2,2)))
    return dict(gains=gains,constraints=constraints,feasible=all(x<=0 for x in constraints),
                noninferior_to_H1=h1_ok,worst_gain=worst,average_gain=average,scalar=worst+.05*average)


def final_rank(record):
    s=record['score'];m=record['validation']['mean']
    return (s['feasible'],s['noninferior_to_H1'],s['worst_gain'],s['average_gain'],m['mixed_IoU'],-m['predictive_block_NLL'])


def suggest(trial):
    return dict(alpha=trial.suggest_float('alpha',0.,2.),beta=trial.suggest_float('beta',.25,2.,log=True),
                coupling=trial.suggest_float('coupling',0.,4.),symmetry_blend=trial.suggest_float('symmetry_blend',0.,1.),
                sweeps=trial.suggest_categorical('sweeps',[0,1,3,5,8,12]),
                decoder=trial.suggest_categorical('decoder',['H1','MAP','marginal_topk']))


def diagnostic(device):
    started=time.monotonic();records=load_validation(device);ref=references(records)
    # Independently check GPU sufficient statistics against the reporting metric implementation.
    rec=next(x for x in records[17] if x['field']['groups'])
    p=dict(alpha=.4,beta=.4,coupling=.12,symmetry_blend=.25,sweeps=5,decoder='MAP')
    f,res,dec=run_model(rec,p);fast=fast_counts(rec,f,res,dec)
    nll=torch.zeros_like(f['n'],dtype=torch.float64);loss,nodes=predictive_nll(f,res,rec['target']);nll[nodes]=loss
    truths=unfold(rec['target']).cpu().numpy();maps=unfold(dec).cpu().numpy();probs=unfold(res['mu']).cpu().numpy()
    mixed=((f['n']>0)&(f['n']<16)).reshape(f['shape']).cpu().numpy();rows=[]
    for i,identifier in enumerate(rec['identities']):
        row=score_crop(identifier,truths[i],maps[i],probs[i],nll.reshape(f['shape'])[i].cpu().numpy(),mixed[i]);row.update(score_structural(truths[i],maps[i],mixed[i]));rows.append(row)
    slow=summarize(rows);actual=count_metrics(fast.sum(0));errors={k:actual[k]-slow[k] for k in METRICS}
    assert all(abs(v)<2e-7 for v in errors.values()),errors
    bench=time.monotonic();v=validate(records,p);seconds=time.monotonic()-bench
    write_json(AUDIT/'diagnostic.json',dict(reference=ref,report_metric_differences=errors,seconds_per_three_seed_trial=seconds,
                                         load_and_diagnostic_seconds=time.monotonic()-started,example=v,identity=identity()))
    log('diagnostic_complete',seconds_per_three_seed_trial=seconds,metric_errors=errors)


def search(device):
    sys.path.insert(0,str(ROOT/'environment/hpo'))
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out=assert_output(ROOT_OUT);out.mkdir(parents=True,exist_ok=True)
    current=identity()
    if (out/'identity.json').exists():assert json.loads((out/'identity.json').read_text())==current
    write_json(out/'identity.json',current)
    if (out/'selection_locked.json').exists():log('already_locked');return
    records=load_validation(device);reference=references(records);write_json(out/'validation_reference.json',reference)
    storage=JournalStorage(JournalFileBackend(str(out/'optuna.journal')))
    constraints=lambda t:t.user_attrs['score']['constraints']
    global_study=optuna.create_study(study_name='H1_relative_multiobjective',storage=storage,load_if_exists=True,
        sampler=optuna.samplers.NSGAIISampler(population_size=48,seed=20261103,constraints_func=constraints),
        directions=['maximize','maximize','minimize','minimize'])
    if not global_study.trials:
        anchors=[dict(alpha=1.,beta=1.,coupling=1.,symmetry_blend=0.,sweeps=5,decoder='H1')]
        anchors += [dict(alpha=a,beta=b,coupling=c,symmetry_blend=ratio,sweeps=5,decoder=d)
                    for a,b,c in [(1.,1.,1.),(.75,1.,1.),(1.,.75,1.),(1.,1.,.5),(1.,1.,2.)]
                    for ratio in [0.,.25,.5] for d in ['H1','marginal_topk']]
        for p in anchors:global_study.enqueue_trial(p)
    cache=out/'validation_trials';cache.mkdir(exist_ok=True)

    def evaluate(trial,multi):
        p=suggest(trial);key=fingerprint(p);file=cache/f'{key}.json';start=time.monotonic()
        if file.exists():rec=json.loads(file.read_text())
        else:
            v=validate(records,p);rec=dict(parameters=p,validation=v,score=scores(v,reference));write_json(file,rec)
        for name in ['validation','score']:trial.set_user_attr(name,rec[name])
        trial.set_user_attr('validation_key',key);trial.set_user_attr('seconds',time.monotonic()-start)
        if trial.number%8==0:
            log('trial',study=trial.study.study_name,number=trial.number,parameters=p,mean=rec['validation']['mean'],
                feasible=rec['score']['feasible'],H1_noninferior=rec['score']['noninferior_to_H1'],worst_gain=rec['score']['worst_gain'],seconds=time.monotonic()-start)
        return [rec['validation']['mean'][k] for k in OBJECTIVES] if multi else rec['score']['scalar']

    cfg=json.loads((AUDIT/'protocol.json').read_text())['budgets']
    completed=sum(t.state==optuna.trial.TrialState.COMPLETE for t in global_study.trials)
    global_study.optimize(lambda t:evaluate(t,True),n_trials=max(0,cfg['NSGAII_trials']-completed),gc_after_trial=False)
    log('global_search_complete',trials=len(global_study.trials),pareto=len(global_study.best_trials))
    bayes=optuna.create_study(study_name='H1_relative_constrained_TPE',storage=storage,load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=20261104,multivariate=True,n_startup_trials=24,n_ei_candidates=64,constraints_func=constraints),direction='maximize')
    if not bayes.trials:
        for t in global_study.trials:
            if t.state==optuna.trial.TrialState.COMPLETE:
                attrs=dict(t.user_attrs,imported_global_trial=t.number)
                bayes.add_trial(optuna.trial.create_trial(params=t.params,distributions=t.distributions,value=t.user_attrs['score']['scalar'],user_attrs=attrs))
    own=sum(t.state==optuna.trial.TrialState.COMPLETE and 'imported_global_trial' not in t.user_attrs for t in bayes.trials)
    bayes.optimize(lambda t:evaluate(t,False),n_trials=max(0,cfg['TPE_trials']-own),gc_after_trial=False)
    candidates=[json.loads(p.read_text()) for p in cache.glob('*.json')];best=max(candidates,key=final_rank)
    replay=validate(records,best['parameters'])
    assert max(abs(replay['mean'][k]-best['validation']['mean'][k]) for k in METRICS)<1e-9
    lock=dict(identity=current,selected=best,reference=reference,validation_unique_configurations=len(candidates),
              framework=optuna.__version__,seeds=SEEDS,shared_parameters=True,
              global_trials=len(global_study.trials),TPE_new_trials=cfg['TPE_trials'],
              locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              promotion_validation_passed=best['score']['noninferior_to_H1'],parameterization='multipliers of each seed frozen H1 coefficients')
    write_json(out/'selection_locked.json',lock)
    rows=[]
    for study in [global_study,bayes]:
        for t in study.trials:
            if t.state!=optuna.trial.TrialState.COMPLETE:continue
            row=dict(study=study.study_name,trial=t.number,imported=('imported_global_trial' in t.user_attrs),**t.params,
                     **t.user_attrs['validation']['mean'],feasible=t.user_attrs['score']['feasible'],
                     H1_noninferior=t.user_attrs['score']['noninferior_to_H1'],worst_gain=t.user_attrs['score']['worst_gain'],
                     scalar=t.user_attrs['score']['scalar'],seconds=t.user_attrs['seconds']);rows.append(row)
    with (out/'trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(out/'pareto_trials.json',[dict(number=t.number,parameters=t.params,values=t.values,validation=t.user_attrs['validation'],score=t.user_attrs['score']) for t in global_study.best_trials])
    log('search_locked',unique_configurations=len(candidates),selected=best['parameters'],metrics=best['validation']['mean'],score=best['score'])


def evaluate(seed,dataset,device):
    lock=json.loads((ROOT_OUT/'selection_locked.json').read_text());assert lock['identity']==identity()
    selected=lock['selected']['parameters'];rows={k:[] for k in ['H1_HPO','H1_replay','C0_replay','HPO_no_Gibbs','HPO_no_cross','HPO_no_sym']}
    maximum={k:0. for k in rows};files=json.loads((cache_dir(seed,dataset,'test')/'done.json').read_text())['files']
    old=json.loads((ROOT/f'runs/mfunet_gibbs_v1/seed_{seed}/selection_locked.json').read_text())['selected']
    old_parameters=dict(**old['weights'],symmetry_blend=0.,sweeps=5,decoder=old['decoder'],weight_mode='absolute')
    diagrams=[];chosen=set();times={k:0. for k in rows}
    with torch.no_grad():
        for index,name in enumerate(files):
            rec=torch.load(cache_dir(seed,dataset,'test')/name,map_location=device,weights_only=True)
            native=torch.load(ROOT/f'cache/mfunet_gibbs_v1/seed_{seed}/{dataset}/test'/name,map_location=device,weights_only=True)
            symmetric=torch.load(ROOT/f'cache/geometry_gibbs_v2/seed_{seed}/{dataset}/test'/name,map_location=device,weights_only=True)
            prepare_record(rec,native,symmetric)
            rec['h1_reference']=old
            truth=unfold(rec['target']).cpu().numpy();shape=rec['field']['shape'];mixed=((rec['field']['n']>0)&(rec['field']['n']<16)).reshape(shape).cpu().numpy()
            for i,ident in enumerate(rec['identities']):
                if len(chosen)<8 and mixed[i].any():chosen.add(ident['crop_id'])
            for stage in rows:
                p=dict(selected)
                if stage=='H1_replay':p=old_parameters
                elif stage=='C0_replay':p=dict(alpha=0.,beta=1.,coupling=0.,symmetry_blend=0.,sweeps=0,decoder='MAP',weight_mode='absolute')
                elif stage=='HPO_no_Gibbs':p['alpha']=0.
                elif stage=='HPO_no_cross':p['coupling']=0.
                elif stage=='HPO_no_sym':p['symmetry_blend']=0.
                started=time.monotonic();f,res,decision=run_model(rec,p,True)
                assert all(b<=a+1e-7 for a,b in zip(res['free_energy'],res['free_energy'][1:]))
                maximum[stage]=max(maximum[stage],res['max_count_error']);nll=torch.zeros_like(f['n'],dtype=torch.float64)
                loss,nodes=predictive_nll(f,res,rec['target']);nll[nodes]=loss
                maps=unfold(decision).cpu().numpy();probability=unfold(res['mu']).float().cpu().numpy();nll=nll.reshape(shape).cpu().numpy();times[stage]+=time.monotonic()-started
                for i,ident in enumerate(rec['identities']):
                    row=score_crop(ident,truth[i],maps[i],probability[i],nll[i],mixed[i]);row.update(score_structural(truth[i],maps[i],mixed[i]));rows[stage].append(row)
                    if ident['crop_id'] in chosen and stage in ['H1_HPO','H1_replay']:
                        diagrams.append(dict(stage=stage,crop_id=ident['crop_id'],target=truth[i],prediction=maps[i],probability=probability[i]))
            if index%30==0:log('test_progress',seed=seed,dataset=dataset,batches=index+1,total=len(files))
    results={k:summarize(v) for k,v in rows.items()};previous=json.loads((ROOT/f'runs/mfunet_gibbs_v1/seed_{seed}/evaluation/{dataset}/summary.json').read_text())['results']
    replay={stage:{k:results[stage][k]-v for k,v in previous[oldname].items() if isinstance(v,(int,float)) and k in results[stage]} for stage,oldname in [('H1_replay','H1'),('C0_replay','C0')]}
    assert max(abs(v) for d in replay.values() for v in d.values())<2e-6
    dest=assert_output(ROOT_OUT/f'seed_{seed}/evaluation/{dataset}');dest.mkdir(parents=True,exist_ok=True)
    for stage,values in rows.items():
        with gzip.open(dest/f'{stage}_per_crop.csv.gz','wt',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    write_json(dest/'summary.json',dict(seed=seed,dataset=dataset,results=results,lock=lock,
                                      max_marginal_count_residual=maximum,replay_differences=replay,seconds=times))
    np.savez_compressed(dest/'qualitative.npz',**{f'{i}_{k}':v for i,d in enumerate(diagrams) for k,v in d.items()})
    log('test_complete',seed=seed,dataset=dataset,H1_HPO={k:results['H1_HPO'][k] for k in METRICS})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['diagnostic','search','evaluate']);parser.add_argument('--seed',type=int);parser.add_argument('--dataset',choices=['oem','deepglobe','loveda'],default='oem');parser.add_argument('--device',default='cuda:0');args=parser.parse_args();device=configure(args.device)
    if args.action=='diagnostic':diagnostic(device)
    elif args.action=='search':search(device)
    else:evaluate(args.seed,args.dataset,device)
