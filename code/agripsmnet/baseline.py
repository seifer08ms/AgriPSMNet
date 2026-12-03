"""Train or evaluate one task-adapted comparison architecture per process."""
import argparse
import csv
import gzip
import json
import os
import runpy
import sys
from pathlib import Path
import torch
from .data import load_split,input_batch
from .metrics import score_crop,summarize
from .utils import configure,sha256,write_json
from .paths import assert_output,assert_agriculture_data,assert_training_data

PACKAGE=Path(__file__).resolve().parent.parent
CODE=Path(__file__).resolve().parent/'baselines'
METHODS=('lwganet','d2ls','buildformer','unetformer','segformer','pyramidmamba')


def configure_model(task,method):
    sys.path.insert(0,str(CODE))
    if task in ('roads','agriculture') and method=='pyramidmamba':
        from pyramidmamba_numerics import install_factory
        install_factory()


def train(args):
    assert_output(args.output);assert_training_data(args.data)
    configure(args.device);configure_model(args.task,args.method)
    config=json.loads((PACKAGE/'configs/baselines.json').read_text())[args.method]
    epochs=args.epochs or config['epochs']
    precision='fp32' if args.task in ('roads','agriculture') or args.method=='buildformer' else 'bf16'
    minimum=min(epochs,12 if args.task in ('roads','agriculture') else 13)
    folder=args.output/args.method/f'seed_{args.seed}';folder.mkdir(parents=True,exist_ok=True)
    identity=dict(task=args.task,method=args.method,seed=args.seed,config=config,epochs=epochs,precision=precision,
                  sources={str(p.relative_to(CODE)):sha256(p) for p in sorted(CODE.rglob('*.py'))},
                  data={f'{s}_{k}':sha256(args.data/f'{s}_{k}') for s in ['train','val'] for k in ['x.npy','y.npy','ids.csv']})
    identfile=folder/'release_identity.json'
    if identfile.exists() and json.loads(identfile.read_text())!=identity:raise ValueError('Baseline output belongs to another experiment')
    write_json(identfile,identity)
    if (folder/'release_done.json').exists():
        done=json.loads((folder/'release_done.json').read_text())
        if sha256(folder/'best.pt')!=done['best_sha256']:raise ValueError('Baseline checkpoint hash mismatch')
        print('REUSE BASELINE',folder,flush=True);return
    sys.argv=[str(CODE/'train_oem.py'),'--data',str(args.data),'--model',args.method,'--seed',str(args.seed),
              '--output',str(args.output),'--batch-size',str(config['batch_size']),'--effective-batch',str(config['batch_size']),
              '--epochs',str(epochs),'--lr',str(config['lr']),'--weight-decay',str(config['weight_decay']),
              '--num-workers','0','--precision',precision,'--patience','10','--min-epochs',str(minimum),
              '--auto-resume','--skip-test','--device',args.device]
    if args.ignore_protocol_counts:sys.argv.append('--ignore-protocol-counts')
    runpy.run_path(str(CODE/'train_oem.py'),run_name='__main__')
    ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    if any(not torch.isfinite(v).all() for v in ck['model'].values() if torch.is_tensor(v)):
        raise FloatingPointError('Baseline checkpoint contains nonfinite values')
    write_json(folder/'release_done.json',dict(complete=True,best_sha256=sha256(folder/'best.pt')))


def evaluate(args):
    assert_output(args.output);assert_agriculture_data(args.data)
    device=configure(args.device);configure_model(args.task,args.method)
    from models import ModelForOEM
    from exact_count import loss_and_parts,map_binary,marginals
    if args.checkpoint is None:raise ValueError('--checkpoint is required for baseline evaluation')
    x,y,ids=load_split(args.data,'test',args.limit)
    model=ModelForOEM(args.method).to(device).eval()
    rgb,n,target=input_batch(x[:1],y[:1],device)
    with torch.no_grad():model(rgb,n.float()/16)
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)['model'],strict=True)
    args.output.mkdir(parents=True,exist_ok=True);rows=[]
    identity=dict(method=args.method,task=args.task,seed=args.seed,checkpoint=sha256(args.checkpoint),limit=args.limit,
                  data={k:sha256(args.data/f'test_{k}') for k in ['x.npy','y.npy','ids.csv']})
    if (args.output/'identity.json').exists() and json.loads((args.output/'identity.json').read_text())!=identity:
        raise ValueError('Evaluation output belongs to another experiment')
    write_json(args.output/'identity.json',identity)
    with gzip.open(args.output/'per_crop.csv.gz.partial','wt',newline='') as handle:
        writer=None
        for start in range(0,len(x),args.batch_size):
            end=min(start+args.batch_size,len(x));rgb,n,target=input_batch(x[start:end],y[start:end],device)
            with torch.no_grad():
                logits=model(rgb,n.float()/16);_,_,nll,mixed=loss_and_parts(logits,target[:,None]);prediction=map_binary(logits,target[:,None])
            probability=marginals(logits,target[:,None])
            group=[score_crop(ids[start+i],y[start+i],prediction[i,0].cpu().numpy(),probability[i,0].cpu().numpy(),
                              nll[i].reshape(32,32).cpu().numpy(),mixed[i].reshape(32,32).cpu().numpy()) for i in range(end-start)]
            if writer is None:writer=csv.DictWriter(handle,fieldnames=group[0]);writer.writeheader()
            writer.writerows(group);rows.extend(group)
            if end%1000<args.batch_size or end==len(x):print('BASELINE EVAL',args.method,end,len(x),flush=True)
    report=summarize(rows)
    if report['pooled']['count_error_max']!=0:raise AssertionError('Count conservation failed')
    (args.output/'per_crop.csv.gz.partial').replace(args.output/'per_crop.csv.gz')
    write_json(args.output/'summary.json',report)
    write_json(args.output/'done.json',dict(complete=True,per_crop_sha256=sha256(args.output/'per_crop.csv.gz')))
    print(json.dumps(report['pooled'],indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['train','evaluate'])
    p.add_argument('--task',required=True,choices=['agriculture'])
    p.add_argument('--method',required=True,choices=METHODS)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--epochs',type=int)
    p.add_argument('--ignore-protocol-counts',action='store_true')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    if args.batch_size<1:p.error('--batch-size must be positive')
    (train if args.action=='train' else evaluate)(args)

if __name__=='__main__':main()
