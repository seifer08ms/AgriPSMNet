"""Train unary refinements and freeze validation-selected decisions before testing."""
import argparse, csv, gzip, json, math, time
from pathlib import Path
import numpy as np
import torch
from .cross_cell import infer, unfold, predictive_nll
from .cross_experiment import cache_dir, load_cache, DATA
from .iou_refinement import UnaryRefiner, marginal_decode, unary_for_record, refine_field, differentiable_infer
from .cross_metrics import score_structural, summarize
from .metrics import score_crop
from .utils import configure, seed_all, save_checkpoint, sha256, write_json
from .paths import ROOT, assert_output

EXPERIMENT = 'iou_refinement_v1'


def log(event, **kw):
    print(json.dumps(dict(event=event, **kw)), flush=True)


def code_identity():
    names = ['iou_refinement.py', 'refinement_experiment.py', 'cross_cell.py', 'cross_metrics.py', 'metrics.py']
    return {name: sha256(Path(__file__).parent/name) for name in names}


def config():
    return json.loads((ROOT/f'audit/{EXPERIMENT}/protocol.json').read_text())


def e1_settings(seed):
    p = ROOT/f'runs/cross_cell_v1/seed_{seed}/selection_locked.json'
    value = json.loads(p.read_text())
    return value['E1']['coupling'], value['E1']['sweeps']


def validation(records, net, coupling, sweeps):
    totals = {k: dict(tp=0, fp=0, fn=0, exact=0, mixed=0, nll=0., brier=0.) for k in ['MAP', 'marginal_topk']}
    if net is not None: net.eval()
    with torch.no_grad():
        for rec in records:
            field = rec['field']
            if net is not None: field = refine_field(field, unary_for_record(net, rec))
            result = infer(field, coupling, sweeps)
            losses, nodes = predictive_nll(field, result, rec['target'])
            truth = rec['target'][nodes].bool()
            for name, decision in [('MAP', result['map_blocks']), ('marginal_topk', marginal_decode(result['mu'], field['n']))]:
                assert torch.equal(decision.sum(1), field['n'])
                p = decision[nodes]; t = totals[name]
                t['tp'] += int((p & truth).sum()); t['fp'] += int((p & ~truth).sum()); t['fn'] += int((~p & truth).sum())
                t['exact'] += int((p == truth).all(1).sum()); t['mixed'] += len(nodes)
                t['nll'] += float(losses.sum()); t['brier'] += float((result['mu'][nodes]-truth.double()).square().sum())
    results = {}
    for name, t in totals.items():
        results[name] = dict(mixed_IoU=t['tp']/(t['tp']+t['fp']+t['fn']), mixed_F1=2*t['tp']/(2*t['tp']+t['fp']+t['fn']),
                             predictive_block_NLL=t['nll']/t['mixed'], mixed_Brier=t['brier']/(16*t['mixed']),
                             mixed_exact_match_ratio=t['exact']/t['mixed'], mixed_hamming_loss=(t['fp']+t['fn'])/(16*t['mixed']),
                             mixed_blocks=t['mixed'])
    return results


def select_decoder(results):
    return min(results, key=lambda k: (-results[k]['mixed_IoU'], results[k]['predictive_block_NLL'], k != 'MAP'))


def fit(seed, device):
    seed_all(seed)
    out = assert_output(ROOT/f'runs/{EXPERIMENT}/seed_{seed}'); out.mkdir(parents=True, exist_ok=True)
    protocol = config(); cfg = next(v for v in protocol['candidates'] if v['id']=='R1')
    identity = dict(seed=seed, config=cfg, protocol_sha256=sha256(ROOT/f'audit/{EXPERIMENT}/protocol.json'), code=code_identity(),
                    train=sha256(cache_dir(seed,'oem','train')/'done.json'), validation=sha256(cache_dir(seed,'oem','val')/'done.json'))
    path = out/'identity.json'
    if path.exists() and json.loads(path.read_text()) != identity: raise ValueError('Training identity changed; use a new experiment')
    write_json(path, identity)
    if (out/'selection_locked.json').exists():
        log('already_complete', seed=seed); return
    coupling, sweeps = e1_settings(seed)
    val = load_cache(cache_dir(seed,'oem','val'), device)
    reference = validation(val, None, coupling, sweeps)
    write_json(out/'baseline_validation.json', reference)
    net = UnaryRefiner().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    initial = validation(val, net, coupling, sweeps)
    assert max(abs(initial[k][m]-reference[k][m]) for k in initial for m in initial[k]) < 1e-8
    decoder = select_decoder(initial); best_iou=initial[decoder]['mixed_IoU']; best_nll=initial[decoder]['predictive_block_NLL']; best_epoch=0
    history = [dict(epoch=0, validation=initial, decoder=decoder)]
    save_checkpoint(out/'initial.pt', dict(state=net.state_dict(),epoch=0,decoder=decoder,validation=initial))
    start_epoch = 1
    if (out/'last.pt').exists():
        saved = torch.load(out/'last.pt', map_location=device, weights_only=True)
        net.load_state_dict(saved['state']); optimizer.load_state_dict(saved['optimizer'])
        best_iou,best_nll,best_epoch = saved['best_iou'],saved['best_nll'],saved['best_epoch']
        history=saved['history']; start_epoch=saved['epoch']+1
    else:
        save_checkpoint(out/'best.pt',dict(state=net.state_dict(),epoch=0,decoder=decoder,validation=initial))
    log('load_training', seed=seed, validation=reference, parameters=sum(p.numel() for p in net.parameters()))
    train = load_cache(cache_dir(seed,'oem','train'), device)
    active = [i for i,r in enumerate(train) if r['field']['groups']]
    for epoch in range(start_epoch,cfg['epochs']+1):
        seed_all(seed+epoch*2029); rng=np.random.default_rng(seed+epoch*2029)
        net.train(); total=nblocks=0; started=time.monotonic()
        lr=cfg['lr']*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/cfg['epochs'])))
        for group in optimizer.param_groups: group['lr']=lr
        for step,index in enumerate(rng.permutation(active)):
            rec=train[int(index)]; optimizer.zero_grad(set_to_none=True)
            augment=(int(rng.integers(4)),bool(rng.integers(2)))
            field=refine_field(rec['field'],unary_for_record(net,rec,augment))
            result=differentiable_infer(field,coupling,sweeps)
            nll,nodes=predictive_nll(field,result,rec['target'])
            brier=(result['mu'][nodes]-rec['target'][nodes].double()).square().mean()
            loss=nll.mean()+16*brier
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['gradient_clip'],error_if_nonfinite=True);optimizer.step()
            total+=float(loss.detach())*len(nodes);nblocks+=len(nodes)
            if epoch==1 and step in [0,49]: log('training_progress',seed=seed,epoch=epoch,batch=step+1,batches=len(active))
        metrics=validation(val,net,coupling,sweeps);decoder=select_decoder(metrics)
        value=metrics[decoder]['mixed_IoU'];nll_value=metrics[decoder]['predictive_block_NLL']
        if value>best_iou+1e-12 or (abs(value-best_iou)<1e-12 and nll_value<best_nll-1e-8):
            best_iou,best_nll,best_epoch=value,nll_value,epoch
            save_checkpoint(out/'best.pt',dict(state=net.state_dict(),epoch=epoch,decoder=decoder,validation=metrics))
        row=dict(epoch=epoch,train_objective=total/nblocks,learning_rate=lr,validation=metrics,decoder=decoder,best_epoch=best_epoch,seconds=time.monotonic()-started)
        history.append(row);write_json(out/'history.json',history)
        save_checkpoint(out/'last.pt',dict(state=net.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,best_iou=best_iou,best_nll=best_nll,best_epoch=best_epoch,history=history))
        log('epoch',seed=seed,**row)
        if epoch>=cfg['min_epochs'] and epoch-best_epoch>=cfg['patience']:break
    saved=torch.load(out/'best.pt',map_location=device,weights_only=True);net.load_state_dict(saved['state']);net.eval()
    replay=validation(val,net,coupling,sweeps)
    assert max(abs(replay[k][m]-saved['validation'][k][m]) for k in replay for m in replay[k])<1e-8
    lock=dict(identity=identity,seed=seed,epoch=saved['epoch'],decoder=saved['decoder'],coupling=coupling,sweeps=sweeps,
              checkpoint_sha256=sha256(out/'best.pt'),validation=replay,baseline_validation=reference,
              baseline_decoder=select_decoder(reference),parameters=sum(p.numel() for p in net.parameters()),
              locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write_json(out/'selection_locked.json',lock)
    log('locked',seed=seed,epoch=saved['epoch'],decoder=saved['decoder'],validation=replay)


def evaluate(seed,dataset,device):
    # All three models must have completed validation selection before any tests.
    for s in config()['seeds']:
        if not (ROOT/f'runs/{EXPERIMENT}/seed_{s}/selection_locked.json').exists(): raise ValueError('All seeds must be locked first')
    out=ROOT/f'runs/{EXPERIMENT}/seed_{seed}';lock=json.loads((out/'selection_locked.json').read_text())
    if lock['identity']['code']!=code_identity():raise ValueError('Code changed after selection lock')
    if sha256(out/'best.pt')!=lock['checkpoint_sha256']:raise ValueError('Selected checkpoint changed')
    seed_all(seed); net=UnaryRefiner().to(device)
    saved=torch.load(out/'best.pt',map_location=device,weights_only=True);net.load_state_dict(saved['state']);net.eval()
    folder=cache_dir(seed,dataset,'test'); info=json.loads((folder/'done.json').read_text())
    rows={stage:[] for stage in ['D1','R1']};maxerr=0.;diagrams=[];selected=set()
    for filename in info['files']:
        rec=torch.load(folder/filename,map_location=device,weights_only=True);base=rec['field'];shape=base['shape']
        target=unfold(rec['target']).cpu().numpy();mixed=((base['n']>0)&(base['n']<16)).reshape(shape).cpu().numpy()
        for i,identity in enumerate(rec['identities']):
            if len(selected)<8 and mixed[i].any():selected.add(identity['crop_id'])
        with torch.no_grad():
            fields={'D1':base,'R1':refine_field(base,unary_for_record(net,rec))}
            for stage,field in fields.items():
                result=infer(field,lock['coupling'],lock['sweeps'],diagnostics=True)
                if any(b>a+1e-7 for a,b in zip(result['free_energy'],result['free_energy'][1:])):raise AssertionError('Free energy increases')
                decoder=lock['baseline_decoder'] if stage=='D1' else lock['decoder']
                decision=result['map_blocks'] if decoder=='MAP' else marginal_decode(result['mu'],field['n'])
                assert torch.equal(decision.sum(1),field['n'])
                maxerr=max(maxerr,result['max_count_error'])
                loss,nodes=predictive_nll(field,result,rec['target'])
                nll=torch.zeros_like(field['n'],dtype=torch.float64);nll[nodes]=loss;nll=nll.reshape(shape).cpu().numpy()
                maps=unfold(decision).cpu().numpy();prob=unfold(result['mu']).float().cpu().numpy()
                for i,identity in enumerate(rec['identities']):
                    row=score_crop(identity,target[i],maps[i],prob[i],nll[i],mixed[i]);row.update(score_structural(target[i],maps[i],mixed[i]));rows[stage].append(row)
                    if identity['crop_id'] in selected:
                        diagrams.append(dict(stage=stage,crop_id=identity['crop_id'],rgb=rec['rgb'][i].cpu().numpy(),target=target[i],prediction=maps[i],probability=prob[i]))
        if len(rows['R1'])%160<8:log('test_progress',seed=seed,dataset=dataset,crops=len(rows['R1']))
    dest=out/'evaluation'/dataset;dest.mkdir(parents=True,exist_ok=True)
    for stage,values in rows.items():
        with gzip.open(dest/f'{stage}_per_crop.csv.gz','wt',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    results={stage:summarize(values) for stage,values in rows.items()}
    write_json(dest/'summary.json',dict(seed=seed,dataset=dataset,lock=lock,results=results,max_marginal_count_residual=maxerr,cache_identity=info['identity']))
    np.savez_compressed(dest/'qualitative.npz',**{f'{i}_{k}':v for i,d in enumerate(diagrams) for k,v in d.items()})
    log('test_complete',seed=seed,dataset=dataset,results=results)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['fit','evaluate']);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--dataset',choices=sorted(DATA),default='oem');parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args();device=configure(args.device)
    if args.action=='fit':fit(args.seed,device)
    else:evaluate(args.seed,args.dataset,device)


if __name__=='__main__':main()
