"""Verify packaged files and all six frozen models on a synthetic input."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.revision_inference_api_20261128 import AgriPSMNet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('outputs/check.json'))
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    for rel, digest in manifest.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    sample = np.load(ROOT / 'examples/synthetic_input.npz')
    checks = []
    for domain in ['dynamic', 'ai4']:
        for seed in [17, 42, 73]:
            model = AgriPSMNet(domain, seed, device='cpu')
            for views in [1, 8]:
                result = model.predict(sample['rgb'], sample['fraction'], views)
                expected = np.floor(16 * sample['fraction'][:, 0] + .5).astype('int64')
                actual = result['binary'].reshape(1, 32, 4, 32, 4).sum((2, 4))
                marginal = result['marginals'].reshape(1, 32, 4, 32, 4).sum((2, 4))
                assert np.array_equal(actual, expected)
                assert np.array_equal(result['counts'], expected)
                assert np.isfinite(result['marginals']).all()
                assert np.max(np.abs(marginal - expected)) < 1e-8
                checks.append(dict(domain=domain, seed=seed, outer_views=views,
                                   count_error=0, marginal_count_error=float(np.max(np.abs(marginal-expected)))))
    report = dict(passed=True, files_verified=len(manifest), device='cpu',
                  python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                  input='synthetic; checks execution and count preservation, not scientific accuracy', checks=checks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
