"""Run data preparation, training and evaluation with one command."""
import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from .utils import write_json

ROOT=Path(__file__).resolve().parents[1]
SEEDS=[17,42,73]
DATASETS={'building':['oem_building','inria','spacenet2'],'roads':['oem_roads','loveda','massachusetts']}
BASELINES=['lwganet','d2ls','buildformer','unetformer','segformer','pyramidmamba']
ABLATIONS=['FrozenPrior','MesoOnly','FineOnly','JointNSF','DirectMesoFine','MesoWide','FineWide']


def invoke(module,*arguments):
    cmd=[sys.executable,'-m',module,*map(str,arguments)]
    print('RUN',subprocess.list2cmdline(cmd),flush=True)
    subprocess.run(cmd,check=True,cwd=ROOT)


def summarize_results(root):
    records=[]
    for path in sorted(root.glob('*/*/*/seed_*/summary.json')):
        task,dataset,method,seed=path.relative_to(root).parts[:4]
        result=json.loads(path.read_text())
        for region,values in [('Overall',result['pooled']),*result['per_region'].items()]:
            records.append(dict(task=task,dataset=dataset,method=method,seed=int(seed[5:]),region=region,**values))
    if not records:return
    keys=list(dict.fromkeys(k for r in records for k in r))
    root.mkdir(parents=True,exist_ok=True)
    with (root/'per_seed_metrics.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=keys);writer.writeheader();writer.writerows(records)
    grouped={}
    for row in records:grouped.setdefault((row['task'],row['dataset'],row['method'],row['region']),[]).append(row)
    summary=[]
    for identity,rows in grouped.items():
        out=dict(zip(['task','dataset','method','region'],identity),seeds=len(rows))
        for metric in keys:
            if metric in ['task','dataset','method','region','seed']:continue
            values=[r.get(metric) for r in rows]
            if any(v is None for v in values):continue
            out[metric+'_mean']=statistics.mean(values)
            out[metric+'_std']=statistics.stdev(values) if len(values)>1 else None
        summary.append(out)
    fields=list(dict.fromkeys(k for r in summary for k in r))
    with (root/'mean_std_metrics.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','train','evaluate','reproduce','ablations','baselines','summary'])
    p.add_argument('--task',choices=['building','roads','both'],default='both')
    p.add_argument('--work-dir',type=Path,default=ROOT/'workspace')
    p.add_argument('--seeds',default='all',help='all or comma-separated integers')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--checkpoint-source',choices=['released','trained'],default='released')
    p.add_argument('--skip-prepare',action='store_true')
    p.add_argument('--from-scratch',action='store_true',help='Train the two prior stages before the residual heads')
    p.add_argument('--oem-raw',type=Path)
    p.add_argument('--inria-raw',type=Path)
    p.add_argument('--loveda-archive',type=Path)
    p.add_argument('--massachusetts-parquet',type=Path)
    p.add_argument('--methods',default='all',help='Baseline methods or ablation variants separated by commas')
    p.add_argument('--dry-run',action='store_true',help='Print the command plan without executing it')
    a=p.parse_args();a.work_dir=a.work_dir.expanduser().resolve()
    tasks=['building','roads'] if a.task=='both' else [a.task]
    seeds=SEEDS if a.seeds=='all' else [int(x) for x in a.seeds.split(',')]
    if not seeds or len(set(seeds))!=len(seeds):p.error('Seeds must be a nonempty list of distinct integers')
    plan=[]
    def add(module,*args):plan.append([module,*map(str,args)])
    if a.action in ['prepare','reproduce'] or (a.action in ['train','ablations','baselines'] and not a.skip_prepare):
        datasets=['oem']
        if a.action in ['prepare','reproduce','ablations','baselines']:
            datasets+=['inria','spacenet2'] if 'building' in tasks else []
            datasets+=['loveda','massachusetts'] if 'roads' in tasks else []
        for dataset in datasets:
            command=['--dataset',dataset,'--work-dir',a.work_dir]
            for key in ['oem_raw','inria_raw','loveda_archive','massachusetts_parquet']:
                if getattr(a,key) is not None:command+=['--'+key.replace('_','-'),getattr(a,key).expanduser().resolve()]
            add('agripsmnet.prepare',*command)
    if a.skip_prepare:
        plan=[cmd for cmd in plan if cmd[0]!='agripsmnet.prepare']
    if a.action in ['train','reproduce']:
        for task in tasks:
            for seed in seeds:
                training=['--data',a.work_dir/f'data/oem_{task}','--output',a.work_dir/f'runs/{task}/seed_{seed}',
                          '--task',task,'--seed',seed,'--device',a.device]
                training+=['--stage','all'] if a.from_scratch else ['--stage','heads','--init-priors',ROOT/f'checkpoints/{task}/seed_{seed}']
                add('agripsmnet.train',*training)
    if a.action in ['evaluate','reproduce']:
        for task in tasks:
            for seed in seeds:
                checkpoints=(a.work_dir/f'runs/{task}/seed_{seed}') if a.action=='reproduce' or a.checkpoint_source=='trained' else ROOT/f'checkpoints/{task}/seed_{seed}'
                for dataset in DATASETS[task]:
                    add('agripsmnet.evaluate','--data',a.work_dir/f'data/{dataset}','--checkpoints',checkpoints,
                        '--output',a.work_dir/f'evaluation/{task}/{dataset}/FineDual/seed_{seed}','--device',a.device)
    if a.action=='ablations':
        if tasks!=['building']:p.error('Paper ablations use --task building')
        variants=ABLATIONS if a.methods=='all' else a.methods.split(',')
        if not set(variants).issubset(ABLATIONS):p.error('Unknown ablation variant')
        for seed in seeds:
            folder=a.work_dir/f'runs/building/seed_{seed}'
            for variant in variants:
                add('agripsmnet.train','--data',a.work_dir/'data/oem_building','--output',folder,'--task','building','--seed',seed,
                    '--device',a.device,'--stage','heads','--variant',variant,'--init-priors',ROOT/f'checkpoints/building/seed_{seed}')
                for dataset in DATASETS['building']:
                    add('agripsmnet.evaluate','--data',a.work_dir/f'data/{dataset}','--checkpoints',folder,'--output',a.work_dir/f'evaluation/building/{dataset}/{variant}/seed_{seed}',
                        '--device',a.device,'--variant',variant)
    if a.action=='baselines':
        methods=BASELINES if a.methods=='all' else a.methods.split(',')
        if not set(methods).issubset(BASELINES):p.error('Unknown baseline method')
        for task in tasks:
            for method in methods:
                for seed in seeds:
                    folder=a.work_dir/f'baselines/{task}'
                    add('agripsmnet.baseline','train','--task',task,'--method',method,'--data',a.work_dir/f'data/oem_{task}',
                        '--output',folder,'--seed',seed,'--device',a.device)
                    for dataset in DATASETS[task]:
                        add('agripsmnet.baseline','evaluate','--task',task,'--method',method,'--data',a.work_dir/f'data/{dataset}',
                            '--checkpoint',folder/f'{method}/seed_{seed}/best.pt','--output',a.work_dir/f'evaluation/{task}/{dataset}/{method}/seed_{seed}',
                            '--seed',seed,'--device',a.device)
    if a.dry_run:
        for cmd in plan:print(subprocess.list2cmdline([sys.executable,'-m',*cmd]))
        return
    a.work_dir.mkdir(parents=True,exist_ok=True)
    write_json(a.work_dir/'last_command_plan.json',plan)
    for cmd in plan:invoke(*cmd)
    if a.action in ['evaluate','reproduce','ablations','baselines','summary']:summarize_results(a.work_dir/'evaluation')

if __name__=='__main__':main()
