"""Evaluate the frozen proposed model using the archived metric implementation."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'code')]
from scripts.revision_inference_api_20261128 import AgriPSMNet
from scripts.revision_eval_20261128 import views, distributions, score, pooled
from agripsmnet.data import load_split, input_batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--domain', choices=['dynamic', 'ai4'], required=True)
    p.add_argument('--seeds', nargs='+', type=int, choices=[17, 42, 73], default=[17, 42, 73])
    p.add_argument('--split', default='test')
    p.add_argument('--outer-views', type=int, choices=[1, 8], default=8)
    p.add_argument('--limit', type=int)
    p.add_argument('--device', default='cpu')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    x, y, ids = load_split(args.data, args.split, args.limit)
    if not len(ids):
        raise ValueError('No tiles to evaluate')
    summaries = []
    for seed in args.seeds:
        net = AgriPSMNet(args.domain, seed, args.device)
        rows = []
        for i, identity in enumerate(ids):
            rgb, counts, target = input_batch(x[i:i+1], y[i:i+1], net.device)
            f = counts.float() / 16
            with torch.no_grad():
                vv, _ = views([net.spatial, net.context], 'agripsmnet', rgb, f, counts, args.outer_views)
                result = distributions(vv, counts, target, net.exact, include_map=False)
            pred = result['eight' if args.outer_views == 8 else 'single']
            from agripsmnet.cross_cell import unfold
            row = score(identity, y[i], unfold(pred['pred'])[0].cpu().numpy(),
                        pred['nll'].reshape(32, 32).cpu().numpy(),
                        counts[0, 0].cpu().numpy(), f[0, 0].cpu().numpy(), counts[0, 0].cpu().numpy())
            rows.append(row)
        summaries.append(dict(seed=seed, pooled=pooled(rows), per_crop=rows))
        print(f'Completed seed {seed}: {len(rows)} tiles', flush=True)
    keys = ['IoU', 'F1', 'EMR', 'TEF1', 'NLL']
    means = {k: float(np.mean([r['pooled'][k] for r in summaries]))
             if all(r['pooled'][k] is not None for r in summaries) else None for k in keys}
    output = dict(domain=args.domain, outer_views=args.outer_views, tiles=len(ids),
                  units='IoU/F1/EMR/TEF1 are proportions; NLL is nats per reference mixed cell',
                  means=means, seeds=summaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(json.dumps(means, indent=2))


if __name__ == '__main__':
    main()
