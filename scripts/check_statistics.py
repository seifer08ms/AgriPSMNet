"""Recompute saved conditional means and audit fixed partitions without imagery."""
from pathlib import Path
import argparse
import csv
import gzip
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=Path('outputs/statistics.json'))
    args = p.parse_args()
    counts = {}
    for ds in ['dynamic', 'ai4']:
        scene_sets = []
        for split in ['train', 'val', 'test']:
            rows = list(csv.DictReader((ROOT / f'data/{ds}_training_v1/{split}_ids.csv').open()))
            assert len(rows) == len({r['crop_id'] for r in rows})
            scene_sets.append({r['scene_id'] for r in rows})
            counts[f'{ds}/{split}'] = dict(tiles=len(rows), scenes=len(scene_sets[-1]),
                                           mixed_cells=sum(int(r['mixed_cells']) for r in rows))
        assert not any(scene_sets[i] & scene_sets[j] for i in range(3) for j in range(i))
    result = json.loads((ROOT / 'results/conditional_metrics.json').read_text())
    for row in result['seed_results']:
        assert np.isclose(row['EMR'], row['count_mixed'] * row['EMR_correct'] / 100, atol=1e-10)
        assert np.isclose(row['count_mixed'], 100*row['mixed_correct_counts']/row['mixed_cells'])
        assert np.isclose(row['EMR_correct'], 100*row['exact']/row['mixed_correct_counts'])
    for mean in result['means']:
        rows = [r for r in result['seed_results'] if all(r[k] == mean[k] for k in ['dataset','condition','method','orientation'])]
        assert len(rows) == 3
        for key in ['count_all','count_mixed','EMR','EMR_correct']:
            assert np.isclose(mean[key], np.mean([r[key] for r in rows]), atol=1e-10)
    clean_means = {}
    for ds in ['dynamic', 'ai4', 'fbp', 'fbp_confirmation']:
        scores = []
        for seed in [17, 42, 73]:
            folder = ROOT / f'results/reference_clean/{ds}/seed_{seed}'
            with gzip.open(folder / 'per_crop.csv.gz', 'rt') as stream:
                rows = [r for r in csv.DictReader(stream) if r['orientation'] == 'eight' and r['decoder'] == 'marginal']
            total = lambda k: sum(int(r[k]) for r in rows)
            tp, fp, fn = [total(k) for k in ['tp','fp','fn']]
            et, ef, en = [total(k) for k in ['edge_tp','edge_fp','edge_fn']]
            mixed = total('mixed_cells')
            assert total('nll_infinite_cells') == 0
            values = dict(IoU=tp/(tp+fp+fn), F1=2*tp/(2*tp+fp+fn),
                          EMR=total('exact')/mixed, TEF1=2*et/(2*et+ef+en),
                          NLL=sum(float(r['nll_finite_sum']) for r in rows)/mixed)
            reference = json.loads((folder / 'summary.json').read_text())['clean/eight/marginal']['pooled']
            for key, value in values.items():
                assert np.isclose(value, reference[key], atol=1e-12)
            scores.append(values)
        clean_means[ds] = {key: float(np.mean([s[key] for s in scores])) for key in scores[0]}
    output = dict(passed=True, partitions=counts, conditional_seed_records=len(result['seed_results']),
                  conditional_mean_records=len(result['means']), clean_three_seed_means=clean_means,
                  units='Spatial metrics are proportions; NLL is nats per mixed cell')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
