# Sparse DTI: Learning Diffusion Tensors from Few Gradient Directions

ECS 271 course project. Diffusion tensor imaging (DTI) normally uses dozens of gradient directions per scan. This project asks how well a diffusion tensor, and the FA, MD and principal-direction maps derived from it, can be recovered from only **6, 9 or 12 directions**. It compares neural estimators against classical least-squares fitting.

The full write-up is in [`ECS_271___Project_Report.pdf`](ECS_271___Project_Report.pdf).

![Accuracy vs. number of directions](results/full-20261204T044555Z-srdjldvt/accuracy_vs_ndirs.png)

## Overview

- **Data:** diffusion MRI from [OpenNeuro ds003900](https://openneuro.org/datasets/ds003900) (64 directions per subject). The reference tensors come from a fit using all directions.
- **Splits:** 10 training, 2 validation (`sub-1001`, `sub-1007`) and 2 held-out test subjects (`sub-1003`, `sub-1004`). See [`data/splits.json`](data/splits.json).
- **Sparse subsets:** *fixed* subsets use well-conditioned, farthest-point (antipodal) direction sets. *Random* subsets are drawn at random and rejected if the DTI design matrix is ill-conditioned. See [`subsets.py`](subsets.py) and [`data/subsets.json`](data/subsets.json).
- **Baselines:** ordinary least squares (LS) and weighted least squares (WLS) tensor fits.
- **Learned models** (in [`models.py`](models.py)):
  - `VoxelMLP` is a per-voxel MLP.
  - `UNet3D` is a 3D U-Net working on cropped patches.

  Both take up to 12 direction "slots", each holding the log attenuation and sign-invariant gradient features. Each also receives the LS tensor as an extra input. Both predict a Cholesky-parameterised, positive-definite tensor plus a per-component variance, trained with a β-NLL loss (β = 0.5). Rician noise and x-axis flip augmentation are applied. Each model is trained on fixed subsets (`*_fixed`) and on random subsets (`*_random`), over 3 seeds.
- **Evaluation:** FA and MD error, principal-eigenvector angular error, uncertainty calibration (ECE and 90% coverage) and stress tests (a corrupted volume, S0 scaling and similar).

## Key results (held-out subjects, fixed direction subsets)

| Directions | Method | FA MAE ↓ | MD nMAE (%) ↓ | Mean angular error (°) ↓ |
|---|---|---|---|---|
| 6  | LS / WLS  | 0.097 | 9.79 | 18.0 |
| 6  | CNN (fixed) | 0.056 | 3.01 | 15.0 |
| 6  | MLP (fixed) | **0.055** | **2.58** | **14.5** |
| 9  | WLS       | **0.033** | 7.81 | **8.4** |
| 9  | CNN (fixed) | 0.039 | **1.86** | 8.6 |
| 9  | MLP (fixed) | 0.039 | **1.86** | 8.6 |
| 12 | WLS       | **0.027** | 7.55 | **6.8** |
| 12 | CNN (fixed) | 0.034 | **1.56** | 7.0 |
| 12 | MLP (fixed) | 0.035 | 1.64 | 7.1 |

Learned-model numbers are means over 3 seeds. Takeaways:

- At **6 directions**, the learned models clearly beat least squares on every metric.
- The learned models cut **MD error by roughly 4×** at all direction counts.
- At 9–12 directions, **WLS stays competitive or better on FA and orientation**.
- `cnn_fixed` gives the best-calibrated uncertainty, with FA 90% coverage around 0.91–0.94. The MLP ensembles are overconfident and the `cnn_random` models are underconfident.

Full tables are in [`results/full-20261204T044555Z-srdjldvt/`](results/full-20261204T044555Z-srdjldvt/):

| File | Contents |
|---|---|
| `accuracy_summary.csv` / `accuracy_runs.csv` | FA/MD/angle accuracy per method and direction count |
| `calibration_summary.csv` / `calibration_runs.csv`, `calibration_reliability.png` | Uncertainty calibration |
| `stress_summary.csv` / `stress_runs.csv` | Robustness to corrupted volumes, S0 scaling, etc. |
| `example_slice_sub-1003_n6.png` | 6-direction FA estimates and absolute errors for `sub-1003` |
| `p2_coverage.csv` | Which trained runs and cases were evaluated |

## Repository layout

```
dti_data_pipeline.ipynb        P1: download, preprocess and QC the cohort, then build direction subsets
dti_p2_workstation_gpu.ipynb   P2: train the MLP / 3D U-Net models and export predictions (GPU)
p3_evaluation_connected.ipynb  P3: evaluate the baselines and trained models, then produce tables and figures
models.py                      Model definitions, data sampling, losses and the training loop
p2_bridge.py                   Loads P2 predictions or checkpoints for P3, with FA/MD uncertainty propagation
subsets.py                     Well-conditioned / farthest-point direction subset selection
tensor_utils.py                Tensor ↔ matrix conversion, FA/MD/eigenvector maps, angular error
data/                          Cohort QC, train/val/test splits and the chosen direction subsets
results/                       Saved evaluation run (CSVs + figures)
```

## Reproducing

1. Set `DTI_PROJECT` to the absolute path of this directory **before** starting Jupyter.
2. Run the notebooks in order:
   1. **`dti_data_pipeline.ipynb`** prepares the data. Set `RUN_BATCH=True` to process the whole cohort. It needs the AWS CLI (for the public OpenNeuro S3 bucket), DIPY, nibabel, NumPy and Matplotlib.
   2. **`dti_p2_workstation_gpu.ipynb`** trains the models and exports predictions. It needs a CUDA-enabled PyTorch build; the project used `torch 2.11.0+cu128`.
   3. **`p3_evaluation_connected.ipynb`** evaluates the baselines and the trained models. It also needs SciPy and pandas.

The saved CSVs and PNGs in `results/` can be opened directly, without rerunning anything.
