"""Frozen-local E0/E1/E2 experiments with validation-only model selection."""
import argparse,csv,gzip,json,time,sys,os
from pathlib import Path
import numpy as np
import torch
from .cross_cell import build_local,move_field,infer,unfold,target_blocks,predictive_nll,conditional_pseudolikelihood,EdgeWeightNet
from .data import load_split,input_batch
from .model import AgriPSMNet
from .metrics import score_crop
from .cross_metrics import score_structural,summarize
from .utils import configure,seed_all,write_json,sha256,save_checkpoint
from .paths import ROOT,assert_output

DATA={'oem':'oem_v1','deepglobe':'deepglobe_benchmark_v2','loveda':'loveda_benchmark_v2'}

def log(stage,**kw):print(json.dumps(dict(stage=stage,**kw)),flush=True)

def code_identity():
    return {p.name:sha256(p) for p in (Path(__file__).parent/'cross_cell.py',Path(__file__).parent/'cross_experiment.py',Path(__file__).parent/'cross_metrics.py')}


def cache_dir(seed,dataset,split):return ROOT/'cache/cross_cell_v1'/f'seed_{seed}'/dataset/split


def build_cache(seed,dataset,split,device):
    folder=cache_dir(seed,dataset,split);folder.mkdir(parents=True,exist_ok=True)
    weight_folder=ROOT/'checkpoints'/f'seed_{seed}'
    data=ROOT/'data'/DATA[dataset]
    identity=dict(seed=seed,dataset=dataset,split=split,batch=8,
                  core=sha256(Path(__file__).parent/'cross_cell.py'),
                  data={x:sha256(data/f'{split}_{x}') for x in ['x.npy','y.npy','ids.csv']},
                  weights={x:sha256(weight_folder/x) for x in ['FrozenIsing.pt','ExtraPair45.pt','heads.pt','model_protocol.json']})
    done=folder/'done.json'
    if done.exists():
        previous=json.loads(done.read_text())
        if previous['identity']!=identity:raise ValueError(f'Stale cache {folder}')
        return folder
    model=AgriPSMNet.from_directory(weight_folder,device,chunk=32)
    x,y,ids=load_split(data,split);start_time=time.monotonic();max_prob=max_nll=0.;map_mismatch=0
    mixed_total=0;files=[];byte_count=0
    for start in range(0,len(x),8):
        rgb,counts,target=input_batch(x[start:start+8],y[start:start+8],device)
        field=build_local(model,rgb,counts)
        truth=target_blocks(target)
        result=infer(field,0,0);losses,nodes=predictive_nll(field,result,truth)
        # Verify the new adapter against the original public inference interface.
        original=model.predict(rgb,counts,target)
        fine_map=unfold(result['map_blocks']);fine_prob=unfold(result['mu']).float()
        map_mismatch+=int((fine_map!=original['map']).sum())
        max_prob=max(max_prob,float((fine_prob-original['probability']).abs().max()))
        if len(losses):max_nll=max(max_nll,float((losses-original['nll'].reshape(-1)[nodes]).abs().max()))
        if map_mismatch or max_prob>2e-6 or max_nll>1e-6:raise AssertionError(dict(map_mismatch=map_mismatch,max_prob=max_prob,max_nll=max_nll))
        f=folder/f'batch_{start:05d}.pt'
        record=dict(field=move_field(field,'cpu'),target=truth.cpu(),identities=ids[start:start+8],start=start,
                    rgb=rgb.cpu())
        save_checkpoint(f,record);files.append(f.name);byte_count+=f.stat().st_size;mixed_total+=len(losses)
        if start%160==0:log('cache',seed=seed,dataset=dataset,split=split,crops=min(start+8,len(x)),total=len(x))
    write_json(done,dict(identity=identity,files=files,crops=len(x),mixed=mixed_total,bytes=byte_count,
                         adapter_verification=dict(map_mismatch=map_mismatch,max_probability_difference=max_prob,max_nll_difference=max_nll),
                         seconds=time.monotonic()-start_time))
    log('cache_complete',seed=seed,dataset=dataset,split=split,mixed=mixed_total,seconds=time.monotonic()-start_time)
    return folder


def load_cache(folder,device):
    info=json.loads((folder/'done.json').read_text())
    records=[]
    for name in info['files']:
        v=torch.load(folder/name,map_location=device,weights_only=True)
        records.append(v)
    return records


@torch.no_grad()
def validation(records,weight_model,sweeps):
    total=n=0;free_energy_increases=0;max_count_error=0.
    for rec in records:
        field=rec['field'];w=weight_model(field['features']) if callable(weight_model) else weight_model
        result=infer(field,w,sweeps,diagnostics=True)
        losses,_=predictive_nll(field,result,rec['target'])
        total+=float(losses.sum());n+=len(losses)
        free_energy_increases+=sum(b>a+1e-7 for a,b in zip(result['free_energy'],result['free_energy'][1:]))
        max_count_error=max(max_count_error,result['max_count_error'])
    if not n:raise ValueError('No mixed validation cells')
    if free_energy_increases:raise AssertionError('Free energy increased')
    return dict(predictive_block_NLL=total/n,mixed=n,free_energy_increases=free_energy_increases,max_count_error=max_count_error)


def fit_seed(seed,device):
    seed_all(seed);out=ROOT/'runs/cross_cell_v1'/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((ROOT/'audit/cross_cell_protocol.json').read_text())
    val=load_cache(build_cache(seed,'oem','val',device),device)
    grid=[]
    for lam in protocol['E1_grid']['coupling']:
        for sweeps in protocol['E1_grid']['sweeps']:
            result=validation(val,float(lam),sweeps)
            grid.append(dict(coupling=lam,sweeps=sweeps,**result))
    best=min(grid,key=lambda r:(r['predictive_block_NLL'],r['coupling'],r['sweeps']))
    write_json(out/'E1_validation.json',dict(grid=grid,selected=best))
    log('E1_selected',seed=seed,**best)
    train=load_cache(build_cache(seed,'oem','train',device),device)
    features=[r['field']['features'].double() for r in train if len(r['field']['features'])]
    count=sum(len(f) for f in features)
    mean=sum(f.sum(0) for f in features)/count
    std=(sum((f-mean).square().sum(0) for f in features)/count).sqrt().clamp_min(1e-4)
    config=protocol['E2_initial_config']
    net=EdgeWeightNet(mean,std,initial=max(.02,best['coupling']),hidden=config['hidden_units'],max_weight=config['max_edge_weight']).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    sweeps=5
    initial=validation(val,net,sweeps)
    best_val=initial['predictive_block_NLL'];best_epoch=0;history=[dict(epoch=0,validation=initial)]
    save_checkpoint(out/'E2_best.pt',dict(state=net.state_dict(),epoch=0,config=config,sweeps=sweeps,validation=initial))
    rng=np.random.default_rng(seed);training_start=time.monotonic()
    active=[i for i,r in enumerate(train) if r['field']['groups']]
    for epoch in range(1,config['epochs']+1):
        net.train();total=number=0
        for index in rng.permutation(active):
            rec=train[int(index)];field=rec['field'];optimizer.zero_grad(set_to_none=True)
            loss,n=conditional_pseudolikelihood(field,net(field['features']),rec['target'])
            (loss/n).backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()):raise AssertionError('Invalid edge gradient')
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            optimizer.step();total+=float(loss.detach());number+=n
        net.eval();result=validation(val,net,sweeps)
        if result['predictive_block_NLL']<best_val-1e-8:
            best_val=result['predictive_block_NLL'];best_epoch=epoch
            save_checkpoint(out/'E2_best.pt',dict(state=net.state_dict(),epoch=epoch,config=config,sweeps=sweeps,validation=result))
        history.append(dict(epoch=epoch,train_conditional_pseudolikelihood=total/number,validation=result,best_epoch=best_epoch))
        write_json(out/'E2_history.json',history)
        log('E2_epoch',seed=seed,epoch=epoch,train_PL=total/number,val_NLL=result['predictive_block_NLL'],best_epoch=best_epoch)
        if epoch>=config['min_epochs'] and epoch-best_epoch>=config['patience']:break
    saved=torch.load(out/'E2_best.pt',map_location=device,weights_only=True);net.load_state_dict(saved['state']);net.eval()
    with torch.no_grad():
        w=torch.cat([net(r['field']['features']) for r in val if len(r['field']['features'])])
        distribution=dict(min=float(w.min()),max=float(w.max()),mean=float(w.mean()),std=float(w.std(unbiased=False)))
    lock=dict(seed=seed,E0=dict(coupling=0,sweeps=0),E1=best,
              E2=dict(epoch=saved['epoch'],sweeps=sweeps,validation=saved['validation'],weight_distribution=distribution,
                      checkpoint_sha256=sha256(out/'E2_best.pt'),trained_parameters=sum(p.numel() for p in net.parameters())),
              objective='validation predictive block-factor NLL',selection_split='oem val',
              training_seconds=time.monotonic()-training_start,code=code_identity(),
              protocol_sha256=sha256(ROOT/'audit/cross_cell_protocol.json'),
              locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write_json(out/'selection_locked.json',lock)
    log('selection_locked',seed=seed,E1=best,E2=lock['E2'])


def evaluate_seed(seed,dataset,device):
    out=ROOT/'runs/cross_cell_v1'/f'seed_{seed}';lock=json.loads((out/'selection_locked.json').read_text())
    if lock['code']!=code_identity():raise ValueError('Code changed after parameter lock')
    saved=torch.load(out/'E2_best.pt',map_location=device,weights_only=True)
    if sha256(out/'E2_best.pt')!=lock['E2']['checkpoint_sha256']:raise ValueError('Checkpoint changed after lock')
    net=EdgeWeightNet(saved['state']['mean'],saved['state']['std'],hidden=saved['config']['hidden_units'],max_weight=saved['config']['max_edge_weight']).to(device)
    net.load_state_dict(saved['state']);net.eval()
    folder=build_cache(seed,dataset,'test',device)
    cache=json.loads((folder/'done.json').read_text());rows={k:[] for k in ['E0','E1','E2']};timing={k:0. for k in rows}
    diagrams=[];chosen_crops=set();maxcount=0.;violations=0
    for name in cache['files']:
        rec=torch.load(folder/name,map_location=device,weights_only=True);field=rec['field']
        shape=field['shape'];target=unfold(rec['target']).cpu().numpy();mixed=((field['n']>0)&(field['n']<16)).reshape(shape).cpu().numpy()
        for i,identity in enumerate(rec['identities']):
            if len(chosen_crops)<8 and mixed[i].any():chosen_crops.add(identity['crop_id'])
        for stage,weight,sweeps in [('E0',0,0),('E1',lock['E1']['coupling'],lock['E1']['sweeps']),('E2',None,lock['E2']['sweeps'])]:
            torch.cuda.synchronize();t=time.monotonic()
            with torch.no_grad():
                if stage=='E2':weight=net(field['features'])
                result=infer(field,weight,sweeps,True)
                losses,nodes=predictive_nll(field,result,rec['target'])
                nll=torch.zeros_like(field['n'],dtype=torch.float64);nll[nodes]=losses
            torch.cuda.synchronize();timing[stage]+=time.monotonic()-t
            maps=unfold(result['map_blocks']).cpu().numpy();prob=unfold(result['mu']).float().cpu().numpy();nll=nll.reshape(shape).cpu().numpy()
            maxcount=max(maxcount,result['max_count_error'])
            violations+=sum(b>a+1e-7 for a,b in zip(result['free_energy'],result['free_energy'][1:]))
            for i,identity in enumerate(rec['identities']):
                row=score_crop(identity,target[i],maps[i],prob[i],nll[i],mixed[i])
                row.update(score_structural(target[i],maps[i],mixed[i]));rows[stage].append(row)
            # Predetermined sample: first eight crops containing mixed cells.
            for i,identity in enumerate(rec['identities']):
                if identity['crop_id'] in chosen_crops:
                    diagrams.append(dict(stage=stage,crop_id=identity['crop_id'],rgb=rec['rgb'][i].cpu().numpy(),target=target[i],prediction=maps[i],probability=prob[i]))
        log('test_batch',seed=seed,dataset=dataset,crops=len(rows['E0']))
    if violations:raise AssertionError('Test free energy ascent')
    dest=out/'evaluation'/dataset;dest.mkdir(parents=True,exist_ok=True)
    for stage,observations in rows.items():
        with gzip.open(dest/f'{stage}_per_crop.csv.gz','wt',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(observations[0]));writer.writeheader();writer.writerows(observations)
    results={k:summarize(v) for k,v in rows.items()}
    original=json.loads((ROOT/'audit/original_e0'/dataset/f'seed_{seed}'/'summary.json').read_text())['pooled']
    compare={k:abs(results['E0'][k]-original[k]) for k in ['mixed_IoU','mixed_F1','mixed_Brier','mixed_exact_match_ratio','mixed_hamming_loss']}
    compare['predictive_block_NLL']=abs(results['E0']['predictive_block_NLL']-original['mixed_NLL'])
    if max(compare.values())>2e-6:raise AssertionError(compare)
    write_json(dest/'summary.json',dict(seed=seed,dataset=dataset,results=results,inference_seconds=timing,
              e0_original_differences=compare,count_residual_max=maxcount,free_energy_increases=violations,
              selection_lock_sha256=sha256(out/'selection_locked.json'),gpu_peak_bytes=torch.cuda.max_memory_allocated(),
              note='Field energies include cross-cell edges incident to at least one mixed cell; pure-pure terms are omitted constants.'))
    np.savez_compressed(dest/'qualitative.npz',**{f'{i}_{k}':v for i,d in enumerate(diagrams) for k,v in d.items()})
    log('test_complete',seed=seed,dataset=dataset,results=results)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['fit','test','cache']);parser.add_argument('--seed',type=int,required=True);parser.add_argument('--dataset',default='oem',choices=list(DATA));parser.add_argument('--split',default='train');parser.add_argument('--device',default='cuda:0');a=parser.parse_args()
    device=configure(a.device);seed_all(a.seed)
    if a.action=='fit':fit_seed(a.seed,device)
    elif a.action=='test':evaluate_seed(a.seed,a.dataset,device)
    else:build_cache(a.seed,a.dataset,a.split,device)

if __name__=='__main__':main()
