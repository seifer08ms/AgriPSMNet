"""Evaluate a frozen task model on a prepared dataset."""
import argparse
import csv
import gzip
import json
import time
from pathlib import Path
from .data import load_split, input_batch
from .model import AgriPSMNet, VARIANTS
from .metrics import score_crop, summarize
from .utils import configure, sha256, write_json


def evaluate(data, checkpoints, output, device='cuda:0', split='test', variant='FineDual', batch_size=8, limit=None):
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError('Batch size and limit must be positive')
    device = configure(device)
    data, checkpoints, output = Path(data), Path(checkpoints), Path(output)
    x, y, ids = load_split(data, split, limit)
    files = ['FrozenIsing.pt', 'ExtraPair45.pt'] + ([] if variant=='FrozenPrior' else ['heads.pt' if variant=='FineDual' else f'{variant}.pt'])
    identity = dict(data={k:sha256(data/f'{split}_{k}') for k in ['x.npy','y.npy','ids.csv']},
                    checkpoints={k:sha256(checkpoints/k) for k in files}, variant=variant, limit=limit, batch_size=batch_size)
    output.mkdir(parents=True, exist_ok=True)
    if (output/'identity.json').exists() and json.loads((output/'identity.json').read_text()) != identity:
        raise ValueError('Output directory belongs to another experiment; choose a different --output')
    write_json(output/'identity.json', identity)
    if (output/'done.json').exists():
        done=json.loads((output/'done.json').read_text())
        if sha256(output/'per_crop.csv.gz')!=done['per_crop_sha256'] or sha256(output/'summary.json')!=done['summary_sha256']:
            raise ValueError('Completed evaluation files have changed')
        print('REUSE',output,flush=True)
        return json.loads((output/'summary.json').read_text())
    model = AgriPSMNet.from_directory(checkpoints, device=device, variant=variant)
    rows, started = [], time.monotonic()
    partial=output/'per_crop.csv.gz.partial'
    with gzip.open(partial,'wt',newline='') as handle:
        writer=None
        for start in range(0,len(x),batch_size):
            end=min(start+batch_size,len(x))
            rgb,counts,target=input_batch(x[start:end],y[start:end],device)
            result={k:v.cpu().numpy() for k,v in model.predict(rgb,counts,target).items()}
            group=[score_crop(ids[start+j],y[start+j],result['map'][j],result['probability'][j],
                              result['nll'][j],result['mixed'][j],result['meso_nll'][j]) for j in range(end-start)]
            if writer is None:
                writer=csv.DictWriter(handle,fieldnames=group[0]);writer.writeheader()
            writer.writerows(group);rows.extend(group)
            if end%1000<batch_size or end==len(x):
                print(f'EVAL {end}/{len(x)} crops, {time.monotonic()-started:.1f}s',flush=True)
    report=summarize(rows)
    if report['pooled']['count_error_max']!=0:
        raise AssertionError('Count conservation failed')
    partial.replace(output/'per_crop.csv.gz')
    write_json(output/'summary.json',report)
    write_json(output/'done.json',dict(complete=True,crops=len(rows),seconds=time.monotonic()-started,
                                     per_crop_sha256=sha256(output/'per_crop.csv.gz'),summary_sha256=sha256(output/'summary.json')))
    print(json.dumps(report['pooled'],indent=2),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--checkpoints',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--split',default='test',choices=['train','val','test'])
    parser.add_argument('--variant',choices=VARIANTS,default='FineDual')
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--limit',type=int)
    evaluate(**vars(parser.parse_args()))

if __name__=='__main__':main()
