# AgriPSMNet

Official repository for **AgriPSMNet: Recovering Agricultural Spatial Configurations with Count-Constrained Expert Mixtures**.

**Authors:** Chenliang Wang, Jianpeng Dai, Pengfei Lu, Liu Yuke, Xuefeng Liao, and Wenjiao Shi.

## Overview

AgriPSMNet reconstructs fine-resolution agricultural spatial configurations from coarse RGB imagery and agricultural fractions. It combines native and symmetry-averaged spatial experts with a context-conditioned Gibbs expert through learned mixture weights. Exact-count constraints preserve the supplied agricultural amount within each coarse cell.

The manuscript evaluates agricultural land-cover reconstruction on DynamicEarthNet, registered agricultural parcel reconstruction on AI4Boundaries, and geographic transfer on Five-Billion-Pixels.

## Reproducibility materials

The R2 package includes AgriPSMNet source code, spatial and contextual weights for two domains and three seeds, fixed data partitions, a synthetic example, evaluation scripts, and archived statistics. Download the package and follow the enclosed README to run the CPU quick start and reproduce the frozen-model evaluation. [Release notes](https://github.com/seifer08ms/AgriPSMNet/releases/tag/r2-reproducibility) · [Download ZIP](https://github.com/seifer08ms/AgriPSMNet/releases/download/r2-reproducibility/AgriPSMNet_R2_Reproducibility.zip)

## Data

DynamicEarthNet, AI4Boundaries, and Five-Billion-Pixels are third-party datasets. Access and use remain subject to their respective licenses and terms. The package provides instructions for obtaining and preparing the original data.

## Citation

Publication details and a BibTeX entry will be added when available.
