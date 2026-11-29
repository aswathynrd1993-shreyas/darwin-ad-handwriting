# DARWIN Alzheimer's handwriting – leakage-safe nested cross-validation

Code and results for the paper: "Explainable machine learning on handwriting dynamics
for classifying Alzheimer's disease: a leakage-safe nested cross-validation study on
the DARWIN dataset" (Biomedical Signal Processing and Control, manuscript BSPC-D-26-11942).

**Revision 2 (release v2.0): see [README_R2.md](README_R2.md) for step-by-step
instructions, random seeds and all Revision 2 analyses.**

## Data
Download `data.csv` from the UCI repository: https://archive.ics.uci.edu/dataset/732/darwin
(DOI 10.24432/C55D0K). The data file is not included here.
SHA-256 of the file used:
`5497e2daaa8a0c5a975d5f647c1181b8a26447acd296f02765f52aead8224d82`

## Requirements
Python 3.13 with the exact package versions in `requirements.txt`:
`pip install -r requirements.txt`

## Repository contents
| Item | Description |
|---|---|
| `darwin_nested_cv.py` | Revision 1 analysis script (unchanged) |
| `darwin_nested_cv_r2.py` | Revision 2 analysis; reproduces all Revision 1 results exactly and adds the new exports |
| `analyze_r2.py`, `r2_additional_analyses.py` | Holm-adjusted tests, per-repeat calibration, operating points, stability and feature-family analyses |
| `taskwise_matched_tuning.py` | Single-task models with the same tuning as the multi-task models |
| `mde_power.py` | Minimum detectable differences (80% power) of the model comparisons |
| `make_figures_r2.py`, `extra_figs_r2.py` | Figures 1–6 at 600 dpi (PNG) and as vector PDF |
| `results/` | All Revision 2 outputs: fold assignments, per-fold features and hyperparameters, fold-level metrics, repeat-specific out-of-fold probabilities, pairwise tests, grouped importance, K-FFS selector log, figures |
| `results_revision1/` | Revision 1 `results.json`, used for the reproduction check |
| `extra_figs.py`, root-level `.csv`/`.png` files, `Code_and_Supplementary_Results.zip` | Revision 1 files, kept for reference |

## Quick start
    python darwin_nested_cv_r2.py data.csv results      # about 41 min on 2 CPU cores
    python analyze_r2.py results data.csv               # writes results/r2_analysis.json
    python taskwise_matched_tuning.py data.csv results  # just under 50 min
    python mde_power.py results
    python make_figures_r2.py results
    python extra_figs_r2.py data.csv results

All random steps use fixed seeds (base seed 42), so every run reproduces the reported
numbers exactly. Details are in README_R2.md.
