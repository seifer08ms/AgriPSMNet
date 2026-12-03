# AgriPSMNet

Official repository for **AgriPSMNet: Recovering Agricultural Spatial Configurations with Count-Constrained Expert Mixtures**.

**Authors:** Chenliang Wang, Jianpeng Dai, Pengfei Lu, Liu Yuke, Xuefeng Liao, and Wenjiao Shi.

## Overview

AgriPSMNet reconstructs fine-resolution agricultural spatial configurations from coarse RGB imagery and agricultural fractions. It combines native and symmetry-averaged spatial experts with a context-conditioned Gibbs expert through learned mixture weights. Exact-count constraints preserve the supplied agricultural amount within each coarse cell.

The manuscript evaluates agricultural land-cover reconstruction on DynamicEarthNet, registered agricultural parcel reconstruction on AI4Boundaries, and geographic transfer on the Five-Billion-Pixels validation and held-out confirmation cohorts.

## Quick start: frozen-model inference

Use Python 3.12. Create a virtual environment and install the minimal inference dependencies:

```bash
git clone https://github.com/seifer08ms/AgriPSMNet.git
cd AgriPSMNet
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inference.txt
python -m scripts.check_minimal --output outputs/check.json
python -m scripts.revision_inference_api_20261128 --input examples/synthetic_input.npz --output outputs/prediction.npz --domain ai4 --seed 42 --device cpu
```

The check verifies the file manifest, loads all six model pairs, and tests both one-view and eight-view inference on CPU. It checks exact count preservation and finite occupancy marginals. The synthetic example contains counts from 0 through 16 and tests execution; it does not measure agricultural reconstruction accuracy. No GPU is required for this check. For CUDA inference, install the appropriate PyTorch build and use `--device cuda:0`.

## Repository layout

| Directory | Contents |
| --- | --- |
| [code/agripsmnet](code/agripsmnet/) | Model architecture, exact-count inference, and training code |
| [scripts](scripts/) | Inference, evaluation, preprocessing, and verification commands |
| [data](data/) | Fixed partitions and scene inventories |
| [runs](runs/) | Spatial and contextual checkpoints for both training domains and all three seeds |
| [examples](examples/) | Synthetic input for the CPU quick start |
| [results](results/) | Reference results and per-crop records for the four evaluation cohorts |
| [audit](audit/) | Evaluation protocol and checkpoint metadata |

## Included materials

- The spatial encoder, contextual Gibbs mixture, exact-count inference, training implementations, and original evaluation scripts.
- Twelve checkpoint files: spatial and contextual weights for DynamicEarthNet and AI4Boundaries, each with seeds 17, 42, and 73. Five-Billion-Pixels uses the frozen AI4Boundaries weights.
- Training, validation, and test crop identifiers for both fitted domains, plus the Five-Billion-Pixels validation and reserved confirmation identifiers.
- Original scene retrieval manifests, preprocessing instructions, and a portable preprocessing entry point.
- Clean-input reference scores and per-crop records for all four evaluation cohorts and all three seeds; round-two conditional-count statistics.
- A SHA-256 file manifest, minimal dependency lists, and the verified CPU environment.

The selected contextual variant is `without_meso`. Its stored head has 50 channels, of which 44 contribute to the reported configuration. The inference entry point validates each checkpoint against the experiment protocol before loading it.

## Input and output

The input NPZ contains `rgb` of shape `[N,3,32,32]` and `fraction` of shape `[N,1,32,32]`, both finite and in `[0,1]`. Supplied counts are `floor(16*fraction+0.5)`. Outputs contain binary labels and occupancy marginals of shape `[N,128,128]`, and counts of shape `[N,32,32]`. Eight outer views are the default. `--outer-views 1` retains the internal symmetry-averaged spatial expert. Reference labels are not needed for inference.

## Reproduce evaluation

Install the evaluation dependencies and prepare the original rasters following [DATA.md](DATA.md). Then run, for example:

```bash
python -m pip install -r requirements-evaluation.txt
python -m scripts.evaluate_minimal --data prepared/dynamic --domain dynamic --device cpu --output outputs/dynamic.json
```

The evaluator uses all three seeds and eight outer views by default. `--limit 2 --seeds 42` runs a short diagnostic only. For AI4Boundaries and both Five-Billion-Pixels cohorts, use `--domain ai4`. Spatial scores in its JSON are proportions; multiply by 100 to compare with percentage tables. NLL is in nats per reference mixed cell. Reference records are under `results/reference_clean/`; use the `clean/eight/marginal` entry in each summary. Use [scripts/check_statistics.py](scripts/check_statistics.py) to reproduce the stored conditional-statistic means and verify the partition counts without imagery:

```bash
python -m scripts.check_statistics --output outputs/statistics.json
```

The archived original comparison scripts are also included. They require the full prepared datasets, official third-party backbone implementations, and comparison checkpoints; this minimum package supplies the proposed model's six pairs. Full training from the original initialization additionally requires the seed-specific OpenEarthMap pretrained checkpoints. Those initialization checkpoints, other methods' trained checkpoints, and raw rasters are not included here. The supplied final checkpoints support verification of the proposed method without retraining.

## Environments and data access

The minimal CPU workflow is checked separately from the original CUDA experiment environment. In checks of one real tile from each of the three datasets across all three seeds, spatial sufficient statistics matched the archived results exactly; CPU NLL differed from the archived CUDA results by at most 0.000136 nats per mixed cell. These are representative execution checks, not a new full-dataset evaluation. Use the two requirements files above for the supported minimal workflow. Obtain dataset rasters from their providers under their licenses, as described in [DATA.md](DATA.md).

## Versioned release

The [R2 reproducibility release](https://github.com/seifer08ms/AgriPSMNet/releases/tag/r2-reproducibility) provides a downloadable snapshot.

## Citation

Publication details and a BibTeX entry will be added when available.
