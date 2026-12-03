#!/usr/bin/env python3
"""Unified exact-count OEM retraining (single GPU/process per run).

Methods are task-adapted open-source architectures, not published scores.
Requires user-provided arrays and provenance CSVs (see README).
"""
from __future__ import annotations
import argparse, contextlib, csv, hashlib, json, math, os, random, sys, time, warnings
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from exact_count import blocks, loss_and_parts, log_partition, map_binary, marginals, uniform_mixed_baseline
from oem_data import OEMCrops, check_splits
from models import ModelForOEM

DEFAULT_LR={
    'lwganet':5e-4, 'd2ls':8e-5, 'unetformer':6e-4,'buildformer':1e-3,
    'segformer':6e-5, 'pyramidmamba':6e-4, 'efficient_pyramidmamba':6e-4,'toy':5e-4, 'fine_dual':1e-4}
METHODS=list(DEFAULT_LR)

def opts():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--data',required=True,help='Directory with train_x.npy/train_y.npy etc and *_ids.csv')
    p.add_argument('--model',choices=METHODS,required=True)
    p.add_argument('--own-entry',default='',help='Real own-model file.py:factory, required for fine_dual')
    p.add_argument('--own-kwargs',default='{}',help='JSON architecture arguments for FineDual factory')
    p.add_argument('--eval-only',action='store_true',help='Evaluate saved best checkpoint once, without training')
    p.add_argument('--init-checkpoint',default='',help='Optional model state dict to fine-tune from')
    p.add_argument('--auto-resume',action='store_true')
    p.add_argument('--output',default='runs')
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--batch-size',default='auto',help='auto or positive integer; physical microbatch')
    p.add_argument('--max-batch',type=int,default=32)
    p.add_argument('--effective-batch',type=int,default=32,help='Gradient accumulation target')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--patience',type=int,default=12)
    p.add_argument('--min-epochs',type=int,default=12)
    p.add_argument('--lr',type=float,default=0,help='0 = method-specific author-inspired default')
    p.add_argument('--weight-decay',type=float,default=0.01)
    p.add_argument('--num-workers',type=int,default=4)
    p.add_argument('--precision',choices=['auto','fp32','fp16','bf16'],default='auto')
    p.add_argument('--grad-clip',type=float,default=3.)
    p.add_argument('--positive-value',type=int,default=1)
    p.add_argument('--allow-missing-ids',action='store_true',help='Exploration only: disables split identity audit')
    p.add_argument('--ignore-protocol-counts',action='store_true',help='Only for smoke/overfit tests')
    p.add_argument('--no-augmentation',action='store_true')
    p.add_argument('--overfit',type=int,default=0,help='Use same K training crops for train/val; NO test')
    p.add_argument('--overfit-indices',default='',help='Exact comma-separated TRAIN indices for diagnostic overfit only')
    p.add_argument('--eval-batch',type=int,default=2)
    p.add_argument('--skip-test',action='store_true')
    p.add_argument('--resume',default='',help='Path to last.pt checkpoint')
    p.add_argument('--device',default='auto',help='auto / cpu / cuda:0')
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--probe-only',action='store_true')
    return p.parse_args()

def seed_everything(seed):
    random.seed(seed);np.random.seed(seed % (2**32-1));torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def precision_mode(device,requested):
    if device.type!='cuda': return 'fp32'
    if requested!='auto': return requested
    major,minor=torch.cuda.get_device_capability(device)
    return 'bf16' if major>=8 and torch.cuda.is_bf16_supported() else 'fp16'


def autocast_ctx(device,precision):
    if device.type=='cuda' and precision!='fp32':
        return torch.autocast('cuda',dtype={'bf16':torch.bfloat16,'fp16':torch.float16}[precision])
    return contextlib.nullcontext()


def batches(loader):
    for rgb,y,count,ids in loader:
        yield rgb,y,count,ids


def write_csv(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def probe_microbatch(model,ds,device,precision,max_batch):
    """Run real mixed-precision forward/backward with candidate batches, no optimizer step.
    Keep max CUDA peak reserved < 85% physical memory when possible.
    """
    if device.type!='cuda':return min(max_batch,2,len(ds))
    memory=torch.cuda.get_device_properties(device).total_memory
    # For large GPUs, 32 is an ordinary and useful upper bound, not a paper batch.
    candidates=[x for x in (1,2,4,8,12,16,24,32,48,64,96,128) if x<=max_batch and x<=len(ds)]
    if not candidates: candidates=[1]
    good=0
    for n in candidates:
        try:
            # Request real, varied training samples (not synthetic constant labels).
            elems=[ds[i] for i in range(n)]
            rgb=torch.stack([e[0] for e in elems]).to(device)
            y=torch.stack([e[1] for e in elems]).to(device)
            count=torch.stack([e[2] for e in elems]).to(device)
            model.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats(device)
            model.train()
            with autocast_ctx(device,precision):
                pred=model(rgb,count)
                total,k,_,_=loss_and_parts(pred,y)
            if k==0: # still exercises graph if only pure blocks present
                total=(pred**2).mean()
            (total/max(1,k)).backward()
            reserved=torch.cuda.max_memory_reserved(device)
            print(f'[auto-batch] batch={n}, peak_reserved={reserved/2**30:.2f} GiB / {memory/2**30:.1f} GiB',flush=True)
            if reserved > .85*memory:
                break
            good=n
        except (RuntimeError,torch.cuda.OutOfMemoryError) as e:
            if not ('out of memory' in str(e).lower() or isinstance(e,torch.cuda.OutOfMemoryError)):
                raise
            print(f'[auto-batch] batch={n}: OOM; choose prior feasible batch',flush=True)
            break
        finally:
            model.zero_grad(set_to_none=True)
            # Large tensors are released when their local references go out of
            # scope; don't create or retain a batch cache across candidates.
            for name in ('rgb','y','count','pred','total'):
                if name in locals():
                    locals()[name]=None
            torch.cuda.empty_cache()
    if good==0: raise RuntimeError('Even batch=1 failed; use smaller model/GPU or checkpointing')
    return good


def use_batch(dl, device):
    rgb,y,c,ids=dl
    return rgb.to(device,non_blocking=True),y.to(device,non_blocking=True),c.to(device,non_blocking=True),ids


def evaluate(model,ds,device,precision,batch_size,workers,per_crop_path=None):
    model.eval()
    loader=DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=workers,pin_memory=device.type=='cuda')
    total_loss=0.;mix_count=0;TP=FP=FN=0
    mtp=mfp=mfn=0; brier_sum=0.; brier_n=0; uniform_sum=0.
    mixed_density_num=0; mixed_density_den=0; subpixel_variance_sum=0.
    rows=[]
    for xyz in loader:
        rgb,y,c,ids=use_batch(xyz,device)
        with torch.no_grad(),autocast_ctx(device,precision): pred=model(rgb,c)
        pred=pred.float()
        # Evaluation mixed NLL uses labels only to construct exact constraints.
        with torch.no_grad():
            _,_,nll,mixed=loss_and_parts(pred,y)
            hit=map_binary(pred,y)
            mix_img=F.interpolate(mixed.reshape(rgb.size(0),1,32,32).float(),scale_factor=4,mode='nearest').bool()
            pvar=blocks(pred).std(-1,unbiased=False)
        # Marginals are derivatives of the exact partition; detached from model.
        prob=marginals(pred,y)
        ub,un=uniform_mixed_baseline(y)
        uniform_sum+=ub
        all_tp=((hit>0.5)&(y>0.5)).sum().item()
        all_fp=((hit>0.5)&(y<0.5)).sum().item()
        all_fn=((hit<0.5)&(y>0.5)).sum().item()
        TP+=all_tp;FP+=all_fp;FN+=all_fn
        mtp+=((hit>0.5)&(y>0.5)&mix_img).sum().item()
        mfp+=((hit>0.5)&(y<0.5)&mix_img).sum().item()
        mfn+=((hit<0.5)&(y>0.5)&mix_img).sum().item()
        if bool(mix_img.any()):
            brier_sum+=((prob-y)**2)[mix_img].sum().item()
            brier_n+=mix_img.sum().item()
        subpixel_variance_sum+=pvar[mixed].sum().item()
        total_loss+=nll[mixed].sum().item();mix_count+=mixed.sum().item()
        mixed_density_num+=int(mixed.sum().item());mixed_density_den+=mixed.numel()
        for j,idx in enumerate(ids.tolist()):
            crop_meta=ds.ids[int(idx)]
            nm=int(mixed[j].sum().item())
            mk=mix_img[j]
            rTP=((hit[j]>0.5)&(y[j]>0.5)&mk).sum().item()
            rFP=((hit[j]>0.5)&(y[j]<0.5)&mk).sum().item()
            rFN=((hit[j]<0.5)&(y[j]>0.5)&mk).sum().item()
            rows.append({'crop_id':crop_meta['crop_id'],'scene_id':crop_meta['scene_id'],
                         'region':crop_meta['region'],'mixed_blocks':nm,
                         'mixed_nll_sum':float(nll[j][mixed[j]].sum().item()),
                         'mixed_tp':int(rTP),'mixed_fp':int(rFP),'mixed_fn':int(rFN),
                         'mixed_brier_sum':float(((prob[j]-y[j])**2)[mk].sum().item()),
                         'mixed_pixels':int(mk.sum().item())})
    result={'mixed_NLL':total_loss/mix_count if mix_count else 0.,
            'uniform_NLL':uniform_sum/mix_count if mix_count else 0.,
            'mixed_blocks':int(mix_count),'mixed_fraction':mixed_density_num/mixed_density_den,
            'mixed_IoU':mtp/(mtp+mfp+mfn) if mtp+mfp+mfn else 1.,
            'overall_IoU':TP/(TP+FP+FN) if TP+FP+FN else 1.,
            'mixed_Brier':brier_sum/brier_n if brier_n else 0.,
            'mixed_logits_std':subpixel_variance_sum/mix_count if mix_count else 0.,
            'samples':len(ds),'scene_count':len(set(r['scene_id'] for r in rows))}
    if per_crop_path:write_csv(per_crop_path,rows)
    return result


def run():
    a=opts();seed_everything(a.seed)
    data=Path(a.data).expanduser().resolve()
    if a.device=='auto':dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    else:dev=torch.device(a.device)
    if dev.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    precision=precision_mode(dev,a.precision)
    root=Path(a.output).expanduser().resolve()/a.model/f'seed_{a.seed}'
    root.mkdir(parents=True,exist_ok=True)
    require=not a.allow_missing_ids
    if a.overfit:
        print('OVERFIT DIAGNOSTIC MODE: results must not be used as final test scores')
        selected=np.asarray([int(z) for z in a.overfit_indices.split(',')],dtype='int64') if a.overfit_indices else np.arange(a.overfit)
        if len(selected)!=a.overfit:raise ValueError('--overfit and --overfit-indices length mismatch')
        train=OEMCrops(data,'train',a.positive_value,require,indices=selected,augment=False)
        val=OEMCrops(data,'train',a.positive_value,require,indices=selected,augment=False)
    else:
        check_splits(data,a.positive_value,require,not a.ignore_protocol_counts)
        train=OEMCrops(data,'train',a.positive_value,require,augment=not a.no_augmentation)
        val=OEMCrops(data,'val',a.positive_value,require,augment=False)
    if a.check_only:
        print(json.dumps({'train':len(train),'validation':len(val),'device':str(dev)},indent=2))
        return
    print(f'[device] {dev}; precision={precision}; train={len(train)} val={len(val)}')
    model=ModelForOEM(a.model,a.own_entry,json.loads(a.own_kwargs)).to(dev)
    if a.eval_only:
        best_path=root/'best.pt'
        if not best_path.exists():raise FileNotFoundError(f'No best checkpoint for evaluation: {best_path}')
        # Initialize lazy layers before loading checkpoint.
        model.eval()
        with torch.no_grad():
            rgb0,y0,c0,_=train[0]
            model(rgb0.unsqueeze(0).to(dev),c0.unsqueeze(0).to(dev))
        saved=torch.load(best_path,map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model']);model.eval()
        previous=root/'summary.json'
        if not previous.exists():raise FileNotFoundError('Missing completed validation summary')
        report=json.loads(previous.read_text())
        if 'test' in report:
            print(f'[eval-only] existing test result preserved: {previous}',flush=True)
            return
        if a.overfit:raise ValueError('Test prohibited in overfit mode')
        test=OEMCrops(data,'test',a.positive_value,require,augment=False)
        report['test']=evaluate(model,test,dev,precision,a.eval_batch,a.num_workers,root/'test_per_crop.csv')
        report['explored_test']=True
        previous.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
        return
    if a.batch_size=='auto':
        # Disable stochastic geometry during probing to make diagnostics deterministic.
        temp=train.augment; train.augment=False
        try: mb=probe_microbatch(model,train,dev,precision,a.max_batch)
        finally: train.augment=temp
    else:
        mb=int(a.batch_size)
        if mb<1:raise ValueError('batch-size must be positive')
    accum=max(1,math.ceil(a.effective_batch/mb))
    effective=mb*accum
    print(f'[batch] micro={mb}, accumulation={accum}, effective={effective}',flush=True)
    if a.probe_only:
        (root/'batch_probe.json').write_text(json.dumps({'microbatch':mb,'accumulation':accum,'effective_batch':effective},indent=2),encoding='utf-8')
        return
    # Lazy phase decoder has been initialized by auto probe; explicit microbatch
    # must initialize with one real forward BEFORE optimizer construction.
    if a.batch_size!='auto' or dev.type=='cpu':
        model.eval()
        with torch.no_grad():
            rgb,y,c,_=train[0]
            model(rgb.unsqueeze(0).to(dev),c.unsqueeze(0).to(dev))
    if a.init_checkpoint:
        source=torch.load(a.init_checkpoint,map_location='cpu',weights_only=True)
        state=source.get('model',source) if isinstance(source,dict) else source
        model.load_state_dict(state,strict=True)
        print(f'[init-checkpoint] loaded pretrained weights from {a.init_checkpoint}',flush=True)
    lr=a.lr if a.lr>0 else DEFAULT_LR[a.model]
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=a.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.epochs,eta_min=lr*0.02)
    scaler=torch.amp.GradScaler('cuda',enabled=(dev.type=='cuda' and precision=='fp16'))
    initial_epoch=0;best=float('inf');best_epoch=0;bad=0;history=[]
    resume_file=(root/'last.pt') if a.auto_resume and (root/'last.pt').exists() else (Path(a.resume) if a.resume else None)
    if resume_file:
        ck=torch.load(resume_file,map_location='cpu',weights_only=False)
        if ck['model_name']!=a.model or ck['seed']!=a.seed:raise ValueError('checkpoint method/seed mismatch')
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        initial_epoch=ck['epoch'];best=ck['best'];best_epoch=ck['best_epoch'];bad=ck['bad']
        history=ck.get('history',[])
        if 'rng' in ck:
            rng=ck['rng'];torch.set_rng_state(rng['torch'])
            if dev.type=='cuda':torch.cuda.set_rng_state_all(rng['cuda'])
            np.random.set_state(rng['numpy']);random.setstate(rng['python'])
        print(f'[resume] completed_epoch={initial_epoch}; best_epoch={best_epoch}',flush=True)
    data_meta_file=data/'dataset_meta.json'
    data_meta=json.loads(data_meta_file.read_text()) if data_meta_file.exists() else {}
    env={'args':vars(a),'dataset_manifest_sha256':data_meta.get('manifest_sha256',''),
         'dataset_protocol':data_meta,
         'torch':torch.__version__,'cuda':torch.version.cuda,
         'gpu':torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'CPU',
         'precision':precision,'train':len(train),'val':len(val),
         'microbatch':mb,'accumulate':accum,'effective_batch':effective,
         'lr':lr,'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
         'model_parameters':sum(p.numel() for p in model.parameters()),
         'git_revisions':{}}
    for name in ('LWGANet','D2LS','GeoSeg','BuildFormer'):
        repo=Path(os.environ['PHYDSMNET_THIRD_PARTY'])/name
        if (repo/'.git').exists():
            import subprocess
            env['git_revisions'][name]=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    (root/'run_config.json').write_text(json.dumps(env,indent=2,ensure_ascii=False),encoding='utf-8')
    epoch=initial_epoch
    train.augment_seed=a.seed
    for epoch in range(initial_epoch+1,a.epochs+1):
        train.epoch=epoch
        start=time.monotonic()
        gen=torch.Generator().manual_seed(a.seed+epoch)
        loader=DataLoader(train,batch_size=mb,shuffle=True,generator=gen,
                          num_workers=a.num_workers,pin_memory=dev.type=='cuda',
                          persistent_workers=a.num_workers>0,drop_last=False)
        model.train();optimizer.zero_grad(set_to_none=True)
        mixed_total=0; loss_total=0.;grad_window_mixed=0;micro_in_window=0; updates=0
        grad_norm_last=0.;std_total=0.;nan_fail=False
        for step,batch in enumerate(loader):
            rgb,y,c,_=use_batch(batch,dev)
            with autocast_ctx(dev,precision):
                pred=model(rgb,c)
                total,n,_,mixed=loss_and_parts(pred,y)
            if not bool(torch.isfinite(total).all()):raise FloatingPointError(f'nonfinite training loss epoch={epoch} step={step}')
            # AMP backward on SUM of mixed-cell log likelihoods. Normalize
            # all microbatches jointly before optimizer step (not mean of means).
            if n>0:scaler.scale(total).backward()
            mixed_total+=n;loss_total+=total.item();grad_window_mixed+=n
            if n:
                std_total+=blocks(pred.detach())[mixed].std(-1,unbiased=False).sum().item()
            micro_in_window+=1
            final=(step+1==len(loader))
            if micro_in_window==accum or final:
                if grad_window_mixed>0:
                    scaler.unscale_(optimizer)
                    for par in model.parameters():
                        if par.grad is not None: par.grad.div_(grad_window_mixed)
                    grad_norm=nn.utils.clip_grad_norm_(model.parameters(),a.grad_clip)
                    grad_norm_last=float(grad_norm)
                    if not math.isfinite(grad_norm_last):
                        raise FloatingPointError(f'NaN/Inf gradient norm epoch={epoch}')
                    scaler.step(optimizer);scaler.update();updates+=1
                optimizer.zero_grad(set_to_none=True)
                micro_in_window=0;grad_window_mixed=0
        scheduler.step()
        v=evaluate(model,val,dev,precision,min(a.eval_batch,mb),a.num_workers)
        train_mean=loss_total/mixed_total if mixed_total else float('nan')
        row={'epoch':epoch,'train_NLL':train_mean,'validation_NLL':v['mixed_NLL'],
             'mixed_train_blocks':mixed_total,'mixed_val_blocks':v['mixed_blocks'],
             'train_logits_std':std_total/mixed_total if mixed_total else 0.,
             'val_logits_std':v['mixed_logits_std'],'val_uniform_NLL':v['uniform_NLL'],
             'val_mixed_IoU':v['mixed_IoU'],'updates':updates,'grad_norm_last':grad_norm_last,
             'seconds':round(time.monotonic()-start,2)}
        history.append(row)
        improvement=v['mixed_NLL'] < best-1e-4
        if improvement:
            best=v['mixed_NLL'];best_epoch=epoch;bad=0
            torch.save({'model':model.state_dict(),'model_name':a.model,'seed':a.seed,
                        'best_epoch':best_epoch,'best_validation_NLL':best,'epoch':epoch},root/'best.pt')
        else:bad+=1
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
               'scaler':scaler.state_dict(),'epoch':epoch,'model_name':a.model,
               'seed':a.seed,'best':best,'best_epoch':best_epoch,'bad':bad,'history':history,
               'rng':{'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if dev.type=='cuda' else [],
                      'numpy':np.random.get_state(),'python':random.getstate()}}
        torch.save(state,root/'last.tmp.pt')
        (root/'last.tmp.pt').replace(root/'last.pt')
        write_csv(root/'history.csv',history)
        print(f'[{a.model}/{a.seed}] {epoch:03d} train={train_mean:.5f} val={v["mixed_NLL"]:.5f} uniform={v["uniform_NLL"]:.5f} '
              f'val_logits_std={v["mixed_logits_std"]:.4f} best_ep={best_epoch} elapsed={row["seconds"]:.1f}s',flush=True)
        if epoch>=a.min_epochs and bad>=a.patience:
            print(f'[early stop] epoch={epoch}; best_epoch={best_epoch}',flush=True)
            break
    best_file=root/'best.pt'
    if not best_file.exists():raise RuntimeError('No best checkpoint was saved')
    ck=torch.load(best_file,map_location='cpu',weights_only=False)
    model.load_state_dict(ck['model']);model.to(dev)
    v=evaluate(model,val,dev,precision,a.eval_batch,a.num_workers,root/'validation_per_crop.csv')
    result={'model':a.model,'seed':a.seed,'completed_epochs':epoch,'best_epoch':best_epoch,
            'physical_batch':mb,'accum_steps':accum,'effective_batch':effective,
            'train_samples':len(train),'validation':v,'explored_test':False,
            'protocol':'agriculture-oracle-4x-author-adapted-v1','dataset_manifest_sha256':data_meta.get('manifest_sha256','')}
    if not a.skip_test and not a.overfit:
        test=OEMCrops(data,'test',a.positive_value,require,augment=False)
        t=evaluate(model,test,dev,precision,a.eval_batch,a.num_workers,root/'test_per_crop.csv')
        result['test']=t;result['explored_test']=True
    (root/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    try:run()
    except Exception as e:
        print(f'FAILED: {type(e).__name__}: {e}',file=sys.stderr,flush=True)
        raise
