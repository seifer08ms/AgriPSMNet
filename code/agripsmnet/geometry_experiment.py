"""Bounded validation-selected orientation and geometry refinement experiments."""
import argparse, csv, gzip, json, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .paths import ROOT, assert_output
from .utils import configure, seed_all, sha256, write_json, save_checkpoint
from .professional_spm import make_model
from .cross_experiment import cache_dir, load_cache
from .cross_cell import unfold, target_blocks, infer, predictive_nll
from .iou_refinement import dihedral, undo_dihedral, marginal_decode
from .geometry_gibbs import prepare_geometry, geometry_field, differentiable_geometry_solver, boundary_event_brier, GeometryCoefficients
from .metrics import score_crop
from .cross_metrics import score_structural, summarize

EXPERIMENT = 'geometry_gibbs_v2'
COUNT_ONLY = dict(alpha=0., beta=1., coupling=0., gamma=4.)


def log(event, **values):
    print(json.dumps(dict(event=event, **values)), flush=True)


def protocol():
    return json.loads((ROOT / f'audit/{EXPERIMENT}/protocol.json').read_text())


def code_identity():
    names = ['geometry_gibbs.py', 'geometry_experiment.py', 'professional_spm.py', 'mfunet_gibbs.py',
             'iou_refinement.py', 'cross_cell.py', 'cross_experiment.py', 'cross_metrics.py', 'metrics.py']
    return {name: sha256(Path(__file__).with_name(name)) for name in names}


@torch.no_grad()
def build_d4_logits(seed, split, dataset, device):
    if split == 'test':
        for other in protocol()['contract']['seeds']:
            if not (ROOT / f'runs/{EXPERIMENT}/seed_{other}/selection_locked.json').exists():
                raise PermissionError('All seed selections must be locked before new test inference')
    source = cache_dir(seed, dataset, split)
    info = json.loads((source / 'done.json').read_text())
    native = ROOT / f'cache/mfunet_gibbs_v1/seed_{seed}/{dataset}/{split}'
    checkpoint = ROOT / f'checkpoints/mfunet_spatial/seed_{seed}/best.pt'
    identity = dict(encoder=sha256(checkpoint), source_cache=sha256(source / 'done.json'),
                    source_code=code_identity(), batch=16, transformations=8, aggregation='mean_inverse_aligned_logits')
    folder = assert_output(ROOT / f'cache/{EXPERIMENT}/seed_{seed}/{dataset}/{split}')
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'done.json').exists():
        assert json.loads((folder / 'done.json').read_text())['identity'] == identity
        return folder
    net = make_model('jia_mfunet').to(device).eval().requires_grad_(False)
    net.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)['model'])
    replay_error = 0.
    start = time.monotonic()
    for offset in range(0, len(info['files']), 2):
        names = info['files'][offset:offset+2]
        records = [torch.load(source / name, map_location=device, weights_only=True) for name in names]
        sizes = [r['field']['shape'][0] for r in records]
        fractions = torch.cat([r['field']['n'].reshape(n, 1, 32, 32).float()/16 for r, n in zip(records, sizes, strict=True)])
        average = None
        for flip in [False, True]:
            for rotation in range(4):
                value = undo_dihedral(net(dihedral(fractions, rotation, flip))[:, 0], rotation, flip)
                if not flip and rotation == 0:
                    raw = value.clone()
                average = value.double() if average is None else average + value.double()
        average = (average / 8).float()
        assert torch.isfinite(average).all()
        for name, rec, logits, raw_logits in zip(names, records, average.split(sizes), raw.split(sizes), strict=True):
            previous = torch.load(native / name, map_location=device, weights_only=True)
            assert previous['identities'] == rec['identities']
            delta = float((target_blocks(raw_logits) - previous['logits']).abs().max())
            replay_error = max(replay_error, delta)
            if replay_error > 2e-5:
                raise AssertionError(('native encoder replay', replay_error))
            save_checkpoint(folder / name, dict(logits=target_blocks(logits).cpu(), native_logits=previous['logits'].cpu(), identities=rec['identities']))
        if offset % 60 == 0:
            log('d4_cache', seed=seed, split=split, dataset=dataset, batches=offset+len(names), total=len(info['files']))
    write_json(folder / 'done.json', dict(identity=identity, files=info['files'], native_replay_max_error=replay_error,
                                        seconds=time.monotonic()-start))
    log('d4_cache_complete', seed=seed, split=split, dataset=dataset, replay_error=replay_error, seconds=time.monotonic()-start)
    return folder


def records_for_fit(seed, split, device):
    folder = build_d4_logits(seed, split, 'oem', device)
    names = json.loads((folder / 'done.json').read_text())['files']
    records = load_cache(cache_dir(seed, 'oem', split), device)
    for rec, name in zip(records, names, strict=True):
        item = torch.load(folder / name, map_location=device, weights_only=True)
        assert item['identities'] == rec['identities']
        rec['geometry'] = prepare_geometry(rec['field'], item['logits'])
        if split == 'val':
            rec['native_geometry'] = prepare_geometry(rec['field'], item['native_logits'])
    return records


def decide(result, field, decoder):
    if decoder == 'marginal_topk':
        return marginal_decode(result['mu'], field['n'])
    maps = (field['n'] == 16)[:, None].expand(-1, 16).clone()
    for g, lp in zip(field['groups'], result['lps'], strict=True):
        maps[g['nodes']] = g['states'][lp.argmax(1)].bool()
    return maps


def boundary_counts(target, prediction):
    kernel = target.new_tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=torch.float32)[None, None]
    y, p = unfold(target).bool(), unfold(prediction).bool()
    by = y & ~(F.conv2d(y[:, None].float(), kernel, padding=1)[:, 0] == 5)
    bp = p & ~(F.conv2d(p[:, None].float(), kernel, padding=1)[:, 0] == 5)
    return int(by.sum()), int(bp.sum()), int((by & bp).sum())


@torch.no_grad()
def validate(records, weights, native=False):
    totals = {k: dict(tp=0, fp=0, fn=0, nll=0., brier=0., blocks=0, by=0, bp=0, hit=0) for k in ['MAP', 'marginal_topk']}
    for rec in records:
        geometry = rec['native_geometry'] if native else rec['geometry']
        field, edge = geometry_field(rec['field'], geometry, weights)
        result = infer(field, edge, 5)
        loss, nodes = predictive_nll(field, result, rec['target'])
        y = rec['target'][nodes].bool()
        for decoder, t in totals.items():
            decision = decide(result, field, decoder)
            assert torch.equal(decision.sum(1), field['n'])
            p = decision[nodes]
            t['tp'] += int((p & y).sum()); t['fp'] += int((p & ~y).sum()); t['fn'] += int((~p & y).sum())
            t['nll'] += float(loss.sum()); t['blocks'] += len(nodes)
            t['brier'] += float((result['mu'][nodes]-y.double()).square().sum())
            by, bp, hit = boundary_counts(rec['target'], decision)
            t['by'] += by; t['bp'] += bp; t['hit'] += hit
    return {decoder: dict(mixed_IoU=t['tp']/(t['tp']+t['fp']+t['fn']),
                          mixed_F1=2*t['tp']/(2*t['tp']+t['fp']+t['fn']),
                          predictive_block_NLL=t['nll']/t['blocks'], mixed_Brier=t['brier']/(16*t['blocks']),
                          boundary_F1_0px=2*t['hit']/(t['by']+t['bp']), mixed_blocks=t['blocks']) for decoder, t in totals.items()}


def qualified(metric, reference):
    return metric['predictive_block_NLL'] <= reference['predictive_block_NLL']+1e-12 and metric['mixed_Brier'] <= reference['mixed_Brier']+1e-12


def rank(metric, reference):
    return (not qualified(metric, reference), -metric['mixed_IoU'], -metric['boundary_F1_0px'], metric['predictive_block_NLL'])


def selection(metrics, weights, name, epoch, reference):
    decoder = min(metrics, key=lambda k: (*rank(metrics[k], reference), k != 'MAP'))
    return dict(name=name, epoch=epoch, weights=weights, decoder=decoder, validation=metrics,
                probability_guards_passed=qualified(metrics[decoder], reference))


def fit(seed, device):
    p = protocol(); cfg = p['optimizer']
    out = assert_output(ROOT / f'runs/{EXPERIMENT}/seed_{seed}'); out.mkdir(parents=True, exist_ok=True)
    identity = dict(code=code_identity(), protocol_sha256=sha256(ROOT/f'audit/{EXPERIMENT}/protocol.json'), seed=seed,
                    encoder_sha256=sha256(ROOT/f'checkpoints/mfunet_spatial/seed_{seed}/best.pt'),
                    train_cache=sha256(cache_dir(seed,'oem','train')/'done.json'), val_cache=sha256(cache_dir(seed,'oem','val')/'done.json'))
    if (out/'identity.json').exists():
        assert json.loads((out/'identity.json').read_text()) == identity
    write_json(out/'identity.json', identity)
    if (out/'selection_locked.json').exists():
        log('already_locked', seed=seed); return
    seed_all(seed)
    val = records_for_fit(seed, 'val', device)
    reference_metrics = validate(val, COUNT_ONLY, native=True)
    reference = reference_metrics['MAP']
    anchor_metrics = validate(val, COUNT_ONLY)
    best = selection(anchor_metrics, COUNT_ONLY, 'T1_D4_count_only', 0, reference)
    net = GeometryCoefficients(**p['initial']).to(device)
    initial_weights = {k:float(v.detach()) for k,v in net().items()}
    initial = selection(validate(val,initial_weights), initial_weights,'G2_initial_geometry',0,reference)
    if rank(initial['validation'][initial['decoder']],reference) < rank(best['validation'][best['decoder']],reference):
        best = initial
    write_json(out/'anchor_validation.json',dict(T0_native_count=reference_metrics,T1_D4_count=anchor_metrics,initial=initial))
    write_json(out/'best_selection.json',best)
    optimizer = torch.optim.Adam(net.parameters(),lr=cfg['learning_rate'])
    history=[]; start_epoch=1; best_epoch=best['epoch']
    if (out/'last.pt').exists():
        saved=torch.load(out/'last.pt',map_location=device,weights_only=True)
        net.load_state_dict(saved['state']);optimizer.load_state_dict(saved['optimizer'])
        history=saved['history'];best=saved['best'];best_epoch=best['epoch'];start_epoch=saved['epoch']+1
    train=records_for_fit(seed,'train',device)
    active=[i for i,rec in enumerate(train) if rec['field']['groups']]
    log('training_start',seed=seed,active_batches=len(active),reference=reference,initial_best=best)
    for epoch in range(start_epoch,cfg['epochs']+1):
        rng=np.random.default_rng(seed+epoch*7919);started=time.monotonic();totals=np.zeros(4);number=0
        for index in rng.permutation(active):
            rec=train[int(index)];optimizer.zero_grad(set_to_none=True)
            field,edge=geometry_field(rec['field'],rec['geometry'],net())
            result=differentiable_geometry_solver(field,edge,5)
            losses,nodes=predictive_nll(field,result,rec['target'])
            brier=(result['mu'][nodes]-rec['target'][nodes].double()).square().mean()
            boundary=boundary_event_brier(field,rec['geometry'],result,rec['target'])
            loss=losses.mean()+16*brier+8*boundary
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['gradient_clip'],error_if_nonfinite=True);optimizer.step()
            totals+=np.array([float(loss.detach()),float(losses.mean().detach()),float(brier.detach()),float(boundary.detach())])*len(nodes);number+=len(nodes)
        weights={k:float(v.detach()) for k,v in net().items()}
        metrics=validate(val,weights);candidate=selection(metrics,weights,'G2_trained_geometry',epoch,reference)
        if rank(metrics[candidate['decoder']],reference) < rank(best['validation'][best['decoder']],reference):
            best=candidate;best_epoch=epoch;write_json(out/'best_selection.json',best)
        row=dict(epoch=epoch,train=dict(zip(['objective','NLL','Brier','boundary_Brier'],(totals/number).tolist(),strict=True)),
                 weights=weights,validation=metrics,decoder=candidate['decoder'],probability_guards_passed=candidate['probability_guards_passed'],best_epoch=best_epoch,seconds=time.monotonic()-started)
        history.append(row);write_json(out/'history.json',history)
        save_checkpoint(out/'last.pt',dict(state=net.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,history=history,best=best))
        log('epoch',seed=seed,**row)
        if epoch>=cfg['min_epochs'] and epoch-best_epoch>=cfg['patience']:break
    replay=validate(val,best['weights'])
    assert max(abs(replay[k][m]-best['validation'][k][m]) for k in replay for m in replay[k])<1e-8
    lock=dict(identity=identity,selected=best,reference=reference,trainable_parameters=4,sweeps=5,
              locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),D4_encoder_passes=8)
    write_json(out/'selection_locked.json',lock);log('locked',seed=seed,selected=best)


def evaluate(seed,dataset,device):
    p=protocol()
    for other in p['contract']['seeds']:
        assert (ROOT/f'runs/{EXPERIMENT}/seed_{other}/selection_locked.json').exists()
    out=ROOT/f'runs/{EXPERIMENT}/seed_{seed}';lock=json.loads((out/'selection_locked.json').read_text())
    assert lock['identity']['code']==code_identity()
    assert lock['identity']['protocol_sha256']==sha256(ROOT/f'audit/{EXPERIMENT}/protocol.json')
    assert lock['identity']['encoder_sha256']==sha256(ROOT/f'checkpoints/mfunet_spatial/seed_{seed}/best.pt')
    folder=build_d4_logits(seed,'test',dataset,device);names=json.loads((folder/'done.json').read_text())['files']
    stages=['T0','T1','G2','G2_no_pair','G2_no_cross','G2_no_gibbs','G2_no_sym'];rows={k:[] for k in stages};residuals={k:0. for k in stages};timing={k:0. for k in stages}
    diagrams=[];chosen=set()
    with torch.no_grad():
        for index,name in enumerate(names):
            rec=torch.load(cache_dir(seed,dataset,'test')/name,map_location=device,weights_only=True)
            encoded=torch.load(folder/name,map_location=device,weights_only=True);assert encoded['identities']==rec['identities']
            field=rec['field'];shape=field['shape'];truth=unfold(rec['target']).cpu().numpy();mixed=((field['n']>0)&(field['n']<16)).reshape(shape).cpu().numpy()
            symmetric=prepare_geometry(field,encoded['logits']);native=prepare_geometry(field,encoded['native_logits'])
            for i,identity in enumerate(rec['identities']):
                if len(chosen)<8 and mixed[i].any():chosen.add(identity['crop_id'])
            for stage in stages:
                started=time.monotonic();weights=dict(COUNT_ONLY if stage in ['T0','T1'] else lock['selected']['weights'])
                geometry=native if stage in ['T0','G2_no_sym'] else symmetric
                if stage=='G2_no_pair':weights['coupling']=0.
                if stage=='G2_no_gibbs':weights['alpha']=0.
                f,edge=geometry_field(field,geometry,weights,remove_cross=stage=='G2_no_cross')
                result=infer(f,edge,5,True)
                assert all(b<=a+1e-7 for a,b in zip(result['free_energy'],result['free_energy'][1:]))
                decoder='MAP' if stage in ['T0','T1'] else lock['selected']['decoder']
                decision=decide(result,f,decoder);assert torch.equal(decision.sum(1),field['n'])
                residuals[stage]=max(residuals[stage],result['max_count_error'])
                losses,nodes=predictive_nll(f,result,rec['target']);nll=torch.zeros_like(field['n'],dtype=torch.float64);nll[nodes]=losses
                maps=unfold(decision).cpu().numpy();prob=unfold(result['mu']).float().cpu().numpy();nll=nll.reshape(shape).cpu().numpy()
                timing[stage]+=time.monotonic()-started
                for i,identity in enumerate(rec['identities']):
                    row=score_crop(identity,truth[i],maps[i],prob[i],nll[i],mixed[i]);row.update(score_structural(truth[i],maps[i],mixed[i]));rows[stage].append(row)
                    if identity['crop_id'] in chosen and stage in ['T0','T1','G2']:
                        diagrams.append(dict(stage=stage,crop_id=identity['crop_id'],target=truth[i],prediction=maps[i],probability=prob[i]))
            if index%30==0:log('evaluation_progress',seed=seed,dataset=dataset,batches=index+1,total=len(names))
    dest=out/'evaluation'/dataset;dest.mkdir(parents=True,exist_ok=True)
    for stage,values in rows.items():
        with gzip.open(dest/f'{stage}_per_crop.csv.gz','wt',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    results={stage:summarize(values) for stage,values in rows.items()}
    previous=json.loads((ROOT/f'runs/mfunet_gibbs_v1/seed_{seed}/evaluation/{dataset}/summary.json').read_text())['results']['C0']
    replay={k:results['T0'][k]-v for k,v in previous.items() if isinstance(v,(int,float)) and k in results['T0']}
    assert max(abs(v) for v in replay.values())<2e-6,replay
    write_json(dest/'summary.json',dict(seed=seed,dataset=dataset,results=results,max_marginal_count_residual=residuals,seconds=timing,native_count_replay_differences=replay,lock=lock))
    np.savez_compressed(dest/'qualitative.npz',**{f'{i}_{k}':v for i,d in enumerate(diagrams) for k,v in d.items()})
    log('evaluation_complete',seed=seed,dataset=dataset,results={k:{m:results[k][m] for m in ['mixed_IoU','boundary_F1_0px','boundary_F1_1px','boundary_F1_2px','predictive_block_NLL','mixed_Brier']} for k in stages})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['fit','evaluate']);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--dataset',choices=['oem','deepglobe','loveda'],default='oem');parser.add_argument('--device',default='cuda:0');args=parser.parse_args();device=configure(args.device)
    if args.action=='fit':fit(args.seed,device)
    else:evaluate(args.seed,args.dataset,device)
