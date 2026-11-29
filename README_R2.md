# Revision 2 analyses (BSPC-D-26-11942)

Data: DARWIN `data.csv` from https://archive.ics.uci.edu/dataset/732/darwin
SHA-256 of the file used: 5497e2daaa8a0c5a975d5f647c1181b8a26447acd296f02765f52aead8224d82
Python 3.13; exact package versions in requirements.txt. All random steps use fixed seeds (listed below).
Place `data.csv` in this folder; all commands below are run from this folder.

## Steps
1. `pip install -r requirements.txt`
2. `python darwin_nested_cv_r2.py data.csv results`  (about 41 min on 2 CPU cores)
   - Identical to `darwin_nested_cv.py` (Revision 1) for all previously reported numbers, which it reproduces exactly; additionally writes:
     `oof_probabilities_by_repeat.csv` (repeat-specific out-of-fold probabilities with outer fold, 870 rows),
     `fold_assignments.csv`, `perm_importance_5_*.npy`, `perm_importance_30_*.npy` (Monte Carlo check),
     `selected_*.npy`, `grouped_importance_*.csv` (family-level grouped permutation importance),
     `kffs_fit_log.jsonl` (one line per K-FFS fit, outer and inner), `selector_fallback_log.json` (summary), `feature_names.txt`.
   All files are written directly into `results/` (the `.npy` arrays are read from there by `analyze_r2.py`).
3. `python analyze_r2.py results data.csv` -> `results/r2_analysis.json`
   (Holm-adjusted pairwise tests, per-repeat calibration, operating points with exact and
   threshold-re-selecting bootstrap intervals, stability decomposition, top-10 rule, family stability).
   Copy the Revision 1 `results.json` into `results_revision1/` first for the reproduction check.
4. `python taskwise_matched_tuning.py data.csv results` -> `results/taskwise_matched_tuning.csv` (just under 50 min)

## K-FFS fallback
If no feature reaches the frequency threshold Th, the n_top most frequently top-ranked features are kept.
It was never triggered in any of the 4575 selector fits (4500 inside the inner grid searches and 75
outer-training refits; 410 distinct combinations of training data and n_top); at least 7 features met the
threshold in every fit. Every fit is written to `results/kffs_fit_log.jsonl` (the path is passed to the
GridSearchCV worker processes through the `DARWIN_KFFS_LOG` environment variable), and
`results/selector_fallback_log.json` summarises it. The first v2.0 log captured only the 75 outer refits,
because inner-loop fits ran in worker processes; the logging fix changes no result, and the re-run with it
reproduced every published number exactly.

## Random seeds and determinism
All random steps use fixed seeds, so every run gives identical results:
outer folds 42; inner folds 42 + outer-fold index; K-FFS internal folds 42; random forest and
gradient boosting 42; permutation importance 42 + outer-fold index (30-permutation check:
10042 + index; grouped importance: 20042 + index); bootstrap resampling 42.
The inner grid search runs in parallel (n_jobs=2), but each candidate is evaluated independently
with its own seeds, so parallel execution does not change the results. Re-running
darwin_nested_cv.py reproduces every Revision 1 number exactly.

## Figures
5. `python make_figures_r2.py results` regenerates the result figures from the saved result files
   (no re-run of the analysis needed), as 600-dpi PNG and vector PDF for journal submission:
   Fig. 3 `fig_roc_calibration`, Fig. 4 `fig_permutation_importance`,
   Fig. 5 `fig_grouped_importance`, Fig. 6 `fig_taskwise_auc`.
   (Step 2 also writes Figs. 3, 4 and 6 at 300 dpi; step 5 overwrites them with the print versions.)
6. `python extra_figs_r2.py data.csv results` regenerates Fig. 1 (`fig_corr_heatmap`, correlation heatmap)
   and Fig. 2 (`fig_pipeline_r2`, pipeline diagram), also as 600-dpi PNG and PDF.

## Helper module
`r2_additional_analyses.py` is imported by `darwin_nested_cv_r2.py` and `analyze_r2.py` and is not run on its own.

## Power of model comparisons
`python mde_power.py results` computes the minimum detectable differences (80% power, two-sided alpha 0.05, corrected resampled t-test,
before multiplicity correction): accuracy 4.1–7.4 percentage points, AUC 0.018–0.043,
depending on the model pair.

## AI-assisted code (disclosure, see manuscript Section 3.9)
The following Revision 2 code was drafted with the assistance of Claude (Anthropic) and reviewed by the authors:
the Revision 2 extensions in darwin_nested_cv_r2.py (30-permutation Monte Carlo check, grouped permutation
importance, additional exports, fallback log), r2_additional_analyses.py, analyze_r2.py,
taskwise_matched_tuning.py, mde_power.py, extra_figs_r2.py and make_figures_r2.py. The extended pipeline reproduces all
Revision 1 results exactly; Holm-adjusted p-values were checked by hand calculation.
The original Revision 1 script darwin_nested_cv.py is unchanged.
