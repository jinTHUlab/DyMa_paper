# Dynamic Manifold Learning

This archive contains the code for the simulation studies and the resting-state MEG application. Run the commands below from the extracted project root. The DyMa implementation is included in `mypkg/dyma/`.

## Setup

Use Python 3.12 in a fresh environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Simulation studies

Generate Table 1 directly from the replication-level simulation summaries.

```bash
python -m python_scripts.table1
```

The script reads `results/simulation_reference.csv` and writes `results/table1.csv`. Each entry is a mean (sample standard deviation) over 100 replications. The displayed values use the three-decimal Monte Carlo summaries rounded to two decimal places. ARI measures clustering agreement. AUC uses pooled out-of-fold predictions.

| Paper item | Command | Output |
| --- | --- | --- |
| Figure 2 · Spiral I, Spiral II and Swiss roll | `python -m python_scripts.simulation_figures --figure 2` | `figs/figure2_*.pdf` |
| Figure S1 · MNIST templates and panels | `python -m python_scripts.simulation_figures --figure S1` | `figs/figureS1_*.pdf` |
| Table 1 · all five settings | `python -m python_scripts.table1` | `results/table1.csv` |

To regenerate the simulation results from the settings in Supplement G, run the following commands.

```bash
python -m python_scripts.simulate
python -m python_scripts.table1 --input results/simulation.csv
```

The full study fits five methods for each of 100 replications in each setting. Replication indices start at zero and use seed 42 plus the index. The program resumes from completed rows in `results/simulation.csv`. Use `--setting "Spiral I" --reps 1` for a single replication or `--quick --setting "Spiral I"` for a smaller example in `results/quick.csv`. MNIST runs download the training images and labels on first use.

The simulation parameters are in `cfgs/simulations.yml`. The orthonormal cubic B-splines in `cfgs/cubic_basis.csv` were evaluated on equally spaced grids on [0, 1]. The optional command `Rscript python_scripts/basis.R` regenerates this mathematical table with the R package `orthogonalsplinebasis` 0.1.7.

## Resting-state MEG application

Download the data from [Kudo et al. (2024) on OSF](https://osf.io/pd4h9/).

After source reconstruction and regional PSD estimation as described in Supplement H.1, save the following aligned arrays in `data/meg_psd.npz` using NumPy. The analysis begins with linear-scale power on the original frequency grid.

| Array | Shape | Contents |
| --- | --- | --- |
| `psd` | (n, 68, T) | Positive regional power spectra in Desikan–Killiany order |
| `freqs` | (T,) | Increasing frequencies in Hz |
| `age` | (n,) | Age in years |
| `group` | (n,) | Unicode strings `AD` or `CN` |
| `regions` | (68,) | Unicode atlas labels in PSD channel order, such as `lh.bankssts` and `rh.bankssts` |

```bash
python -m python_scripts.real_data --input data/meg_psd.npz
```

For the cortical map in Figure 4, add `--surface "$SUBJECTS_DIR/fsaverage5"` to the command. The map uses the FreeSurfer inflated surfaces and `aparc` annotations. Use `--skip-classification` to omit Figure 3C.

| Paper item | Analysis | Output |
| --- | --- | --- |
| Supplement H.1 | Group ages and Welch's test | `results/meg/age.csv`, `results/meg/welch.csv` |
| Figure 3A–C | Age-adjusted PSD, clustering and ROC curves | `figs/meg/figure3*.pdf`, `results/meg/clustering.csv`, `results/meg/classification.csv` |
| Figure 3B–C | Selected DyMa regularization parameters and component ranks | `results/meg/tuning.csv` |
| Figure 4 | First DyMa-N component, AD minus CN contrast, frequency-band ablation and functional CCA | `figs/meg/figure4_*.pdf`, `results/meg/C1_band.csv`, `results/meg/band_ablation.csv`, `results/meg/functional_*.csv` |
| Figure S2 | Global permutation tests and component-wise clustering | `figs/meg/figureS2_*.pdf`, `results/meg/components.csv` |

The code converts power to decibels and excludes subjects with mean power below 0 dB across all regions and original frequencies. It adjusts for age, retains 2–30 Hz, applies median and MAD standardization within each regional curve and performs local-linear smoothing. The age adjustment is estimated separately in each training fold. Classification also includes age as a predictor.

For each candidate λ in the MEG analysis, DyMa-U excludes any component whose fitted curve is common to all training subjects, even if the curve varies with frequency. For a component with coefficient matrix B (one row per subject), the code subtracts the column means and divides the Frobenius norm of the centered matrix by that of B. A ratio at most 10⁻⁷ identifies a shared curve. The first six retained components determine trustworthiness. The first retained component supplies the seven coefficients for clustering and classification. Extrapolation uses its corresponding eigenvalue.

`tuning.csv` records the selected λ for clustering and for each outer classification fold. The rank of the first retained component is one-based in the original spectrum, counting the constant component as rank 1.

## Methods

DyMa-U solves the ordinary eigenvalue problem. DyMa-N uses the integrated degree matrix in the generalized eigenvalue problem. Both use seven orthonormalized cubic B-splines and a fractional smoothness penalty with α = 0.1. The seven coefficients of the first of six nontrivial functional components give each subject's representation.

Clustering standardizes the features and runs K-means with two clusters and 10 initializations. DyMa selects the regularization parameter by maximizing 10-neighbor trustworthiness. Classification uses 10 outer folds and selects the DyMa parameter by mean validation AUC across 10 inner folds. The comparison methods are mFPCA, LE and UMAP. Each method maps held-out observations using its training fit. The cross-validation splits and clustering use seed 42.
