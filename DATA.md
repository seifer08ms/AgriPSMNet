# Data preparation and partition mapping

## Sources

- DynamicEarthNet: https://github.com/aysim/dynnet
- AI4Boundaries: https://doi.org/10.5194/essd-15-317-2023
- Five-Billion-Pixels: https://github.com/x-ytong/DPA
- OpenEarthMap (original pretraining): https://open-earth-map.org/

`data/sources/ai4_scenes.json` supplies scene-specific image and mask URLs. `dynamic_scenes.json` identifies the July 1, 2018 scenes, label archive members, and satellite archive groups. `fbp_scenes.json` supplies the original scene listing, image/label download identifiers, and geographic groups. Dataset access remains governed by the providers.

## Fixed partitions

| Cohort | Manifest directory | Train / validation / test tiles | Test mixed cells |
|---|---|---|---|
| DynamicEarthNet | `data/dynamic_training_v1` | 1779 / 394 / 512 | 24154 |
| AI4Boundaries | `data/ai4_training_v1` | 3584 / 896 / 1344 | 42782 |
| Five-Billion-Pixels validation | `data/fbp_difficult_scout_v1` | test manifest: 373 | 12266 |
| Five-Billion-Pixels confirmation | `data/fbp_confirmation_r1_v1` | test manifest: 570 | 20010 |

Rows specify scene identity, top/left crop origin in fine pixels, and mixed-cell support. Preserve row order. DynamicEarthNet partitions have 28/8/8 sites; AI4Boundaries partitions have 224/56/84 scenes across seven countries. The confirmation set has 15 scenes in 12 geographic groups. The evaluation cohort is defined by these crop CSVs; the broader source listings are not substitutes for the crop selection.

## Original raster conventions

- DynamicEarthNet: four-channel surface reflectance and seven-channel one-hot labels on the native 3-m grid, July 1, 2018. Use zero-based image channels 2,1,0, divide by 10000, then clip to [0,1]. Agricultural positives are label channel 1 equal to 255. Valid pixels have exactly one label channel equal to 255, no snow/ice (channel 6), finite image values, and at least one positive value among the first three image channels. Every pixel in a selected crop must be valid.
- AI4Boundaries: first three image bands, uint8, and first mask band containing binary parcel occupancy. Keep the nominal 1-m grid and require valid pixels in all three image bands. Average raw RGB over 4x4 blocks, cast to float32, and divide by 255.
- Five-Billion-Pixels: the distributed four-band uint8 imagery, with zero-based channels 1,2,3 used as RGB. Read the TIFF with Pillow in its stored CMYK mode and select these stored channels without color conversion; GDAL-based color conversion changes the inputs. Labels 2–5 are positive; only crops whose labels are all 1–24 are valid. Average raw RGB over 4x4 blocks, cast to float32, and divide by 255. Retain the native 4-m reference grid.

All selected crops are 128x128 fine pixels. The coarse RGB grid is 32x32, using nonoverlapping 4x4 arithmetic means. Reference fractions are the corresponding means of the binary mask. Prepared arrays are float32 RGB `[N,32,32,3]` and uint8 masks `[N,128,128]`.

## Portable preparation

Create a JSON mapping each selected `scene_id` to its local original image and label raster paths. Paths may be absolute or relative to this JSON. Example:

```json
{
  "AT_9464": {
    "image": "raw/AT_9464_ortho_1m_512.tif",
    "label": "raw/AT_9464_ortholabel_1m_512.tif"
  }
}
```

Then run:

```bash
python -m scripts.prepare_minimal --dataset ai4 --ids data/ai4_training_v1/test_ids.csv --sources ai4_sources.json --output prepared/ai4
```

Use `--dataset dynamic` or `--dataset fbp` and the appropriate crop manifest for other cohorts. For training/validation arrays, use the corresponding CSV and `--split train` or `--split val`. The script verifies crop dimensions, binary conversion, validity, and each row's mixed-cell count, and writes ordered RGB/mask arrays with a copied identifier CSV. It does not reselect samples.

`audit/reviewer_experiments_20261128/protocol.json` records hashes of the original principal-domain arrays and checkpoints. `results/reference_clean` provides the original per-crop numerical results for checking recovered spatial scores and likelihoods. The round-two JSON also preserves the source-record hashes and per-seed numerators used in the conditional statistics.
