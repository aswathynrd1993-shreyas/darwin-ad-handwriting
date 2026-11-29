"""Regenerate the result figures (Figs. 3-6) from the saved result files, at print resolution.

Usage: python make_figures_r2.py results

Reads only files written by darwin_nested_cv_r2.py, so the 41-minute analysis does not have to be re-run.
Each figure is written as a 600-dpi PNG and as a vector PDF (for journal submission):
  fig_roc_calibration      Fig. 3  (repeat-averaged pooled ROC curves and calibration curves)
  fig_permutation_importance  Fig. 4  (top-15 mean permutation importance per model)
  fig_grouped_importance   Fig. 5  (family-level grouped permutation importance)
  fig_taskwise_auc         Fig. 6  (mean ROC-AUC of single-task models)
Plot code is the same as in darwin_nested_cv_r2.py; only the output resolution and formats differ.
"""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.calibration import calibration_curve

res = sys.argv[1] if len(sys.argv) > 1 else "results"
DPI = 600
names = ["LR", "RF", "GB", "ENS"]
pipes = ["LR", "RF", "GB"]


def save(stem):
    plt.tight_layout()
    plt.savefig(f"{res}/{stem}.png", dpi=DPI)
    plt.savefig(f"{res}/{stem}.pdf")
    plt.close()


# Fig. 3 - ROC and calibration of the repeat-averaged out-of-fold probabilities
oof = pd.read_csv(f"{res}/oof_probabilities_mean_over_repeats.csv")
y = oof["y"].values
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
for name in names:
    p = oof[name].values
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y, p):.3f})")
    fr, mp = calibration_curve(y, p, n_bins=8, strategy="quantile")
    ax[1].plot(mp, fr, "o-", label=name)
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
ax[0].set_title("(a) ROC, pooled out-of-fold"); ax[0].legend(fontsize=8)
ax[1].plot([0, 1], [0, 1], "k--", lw=.8); ax[1].set_xlabel("Mean predicted probability"); ax[1].set_ylabel("Observed AD fraction")
ax[1].set_title("(b) Calibration"); ax[1].legend(fontsize=8)
save("fig_roc_calibration")

# Fig. 4 - permutation importance, 15 largest mean values per model
freq_tab = pd.read_csv(f"{res}/feature_selection_and_importance.csv", index_col=0)
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
for a, name in zip(ax, pipes):
    s = freq_tab[f"{name}_perm_importance_mean"].sort_values(ascending=False).head(15)[::-1]
    e = freq_tab.loc[s.index, f"{name}_perm_importance_sd"]
    a.barh(s.index, s.values, xerr=e.values, color="tab:blue", alpha=.8)
    a.set_title(f"{name}: permutation importance (ΔAUC)", fontsize=10); a.tick_params(axis="y", labelsize=7)
save("fig_permutation_importance")

# Fig. 5 - grouped (family-level) permutation importance across the 25 outer folds
fam = ["timing", "kinematic", "pressure", "tremor_gmrt", "spatial", "pen_lifts"]
lab = ["Timing", "Kinematics", "Pressure", "Tremor (GMRT)", "Spatial extent", "Pen lifts"]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for a, name in zip(ax, pipes):
    G = pd.read_csv(f"{res}/grouped_importance_{name}.csv", index_col=0)
    a.boxplot([G[f].values for f in fam][::-1], orientation="horizontal", tick_labels=lab[::-1], flierprops=dict(markersize=3))
    a.axvline(0, color="k", ls="--", lw=.8)
    a.set_title(f"{name}: grouped permutation importance", fontsize=10)
    a.set_xlabel("Decrease in test ROC-AUC")
save("fig_grouped_importance")

# Fig. 6 - single-task mean ROC-AUC
tasks = pd.read_csv(f"{res}/taskwise_results.csv")
piv = tasks.pivot(index="task", columns="model", values="auc_mean")[names]
fig, ax = plt.subplots(figsize=(10, 3.8))
w = .2
for i, c in enumerate(piv.columns):
    ax.bar(piv.index + (i - 1.5) * w, piv[c], w, label=c)
ax.set_xticks(range(1, 26)); ax.set_xlabel("Task"); ax.set_ylabel("Mean AUC (25 folds)"); ax.set_ylim(.5, 1)
ax.legend(ncol=4, fontsize=8)
save("fig_taskwise_auc")
print("Figures written to", res, f"({DPI} dpi PNG + PDF)")
