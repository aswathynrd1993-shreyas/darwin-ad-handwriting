"""
r2_additional_analyses.py
Helper functions for the Revision 2 analyses of manuscript BSPC-D-26-11942
(Reviewer 1, Revision 1 comments).

This module is imported by darwin_nested_cv_r2.py (feature families: FAMILY_RULES,
FAMILY_NAMES, feature_family) and by analyze_r2.py (Holm adjustment, corrected resampled
t-test, McNemar test, calibration intercept/slope, operating points with exact and bootstrap
intervals, stability decomposition, top-10 rule, family selection stability).
Run analyze_r2.py to produce results/r2_analysis.json; this file is not meant to be run on its own.

Note: grouped_permutation_importance() below is a reference implementation and is not used
for the reported results. The reported grouped importance is computed inside
darwin_nested_cv_r2.py with 30 joint permutations per family and seed 20042 + outer-fold index.

Requires numpy, pandas, scipy and scikit-learn.
"""
from __future__ import annotations

import hashlib
import re
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

MODELS = ["LR", "RF", "GB", "ENS"]
SEED = 42

# ---------------------------------------------------------------------------------------
# Comment 3 - reproducible multiplicity correction and corrected resampled t-test
# ---------------------------------------------------------------------------------------

def holm(pvals):
    """Holm step-down adjusted p-values (monotone, capped at 1). Order of input preserved."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def nadeau_bengio_ttest(diffs, n_train, n_test):
    """Corrected resampled t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004 form).

    t = mean(d) / sqrt( (1/J + n_test/n_train) * var(d) ),  df = J - 1,
    where d are the J paired outer-fold differences (J = 25 here) and var uses ddof=1.
    This is an approximate correction for the dependence induced by overlapping training sets.
    """
    d = np.asarray(diffs, float)
    J = d.size
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1.0 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return d.mean(), t, p


def mcnemar_exact(y, pred_a, pred_b):
    a_only = int(np.sum((pred_a == y) & (pred_b != y)))
    b_only = int(np.sum((pred_b == y) & (pred_a != y)))
    n = a_only + b_only
    p = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(a_only, b_only), n, 0.5))
    return a_only, b_only, p


def pairwise_table(fold_metrics: pd.DataFrame, oof_avg: pd.DataFrame, n_train=139.2, n_test=34.8):
    """Table 4 with unadjusted AND Holm-adjusted p-values.

    Families (pre-specified): (i) fold-level accuracy t-tests (6), (ii) fold-level AUC t-tests (6),
    (iii) McNemar tests on repeat-averaged pooled predictions (6). Holm is applied within each family.
    A sensitivity analysis with one combined family of the 12 t-tests is also returned.
    """
    rows = []
    y = oof_avg["y"].to_numpy()
    for a, b in combinations(MODELS, 2):
        fa = fold_metrics[fold_metrics.model == a].sort_values("outer_fold")
        fb = fold_metrics[fold_metrics.model == b].sort_values("outer_fold")
        dA, _, pA = nadeau_bengio_ttest(fa.auc.to_numpy() - fb.auc.to_numpy(), n_train, n_test)
        dC, _, pC = nadeau_bengio_ttest(100 * (fa.accuracy.to_numpy() - fb.accuracy.to_numpy()), n_train, n_test)
        ao, bo, pM = mcnemar_exact(y, (oof_avg[f"p_{a}"] >= 0.5).astype(int).to_numpy(),
                                   (oof_avg[f"p_{b}"] >= 0.5).astype(int).to_numpy())
        rows.append(dict(A=a, B=b, dAUC=dA, p_auc=pA, dAcc_pp=dC, p_acc=pC,
                         mcnemar_A_only=ao, mcnemar_B_only=bo, p_mcnemar=pM))
    t = pd.DataFrame(rows)
    t["p_auc_holm"] = holm(t.p_auc)
    t["p_acc_holm"] = holm(t.p_acc)
    t["p_mcnemar_holm"] = holm(t.p_mcnemar)
    combined = holm(np.concatenate([t.p_acc, t.p_auc]))
    t["p_acc_holm_combined12"] = combined[:6]
    t["p_auc_holm_combined12"] = combined[6:]
    return t


# ---------------------------------------------------------------------------------------
# Comments 1, 2 - per-repeat results and calibration by repeat
# ---------------------------------------------------------------------------------------

def calibration_intercept_slope(y, p, eps=1e-6):
    """Slope: logistic regression of y on logit(p). Intercept: calibration-in-the-large
    (slope fixed at 1, i.e. logit(p) used as an offset), fitted by Newton iterations."""
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    lp = np.log(p / (1 - p))
    slope_model = LogisticRegression(C=1e10, max_iter=10000).fit(lp.reshape(-1, 1), y)
    slope = float(slope_model.coef_[0, 0])
    a = 0.0
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(a + lp)))
        step = np.sum(y - mu) / np.sum(mu * (1 - mu))
        a += step
        if abs(step) < 1e-10:
            break
    return a, slope


def per_repeat_summary(oof: pd.DataFrame) -> pd.DataFrame:
    """Pooled metrics and calibration computed separately for each of the 5 repeats
    (each repeat = one complete 5-fold partition, one prediction per participant)."""
    rows = []
    for r, d in oof.groupby("repeat"):
        y = d.y.to_numpy()
        for m in MODELS:
            p = d[f"p_{m}"].to_numpy()
            pred = (p >= 0.5).astype(int)
            a, s = calibration_intercept_slope(y, p)
            rows.append(dict(repeat=r, model=m, accuracy=100 * np.mean(pred == y),
                             auc=roc_auc_score(y, p), brier=np.mean((p - y) ** 2),
                             cal_intercept=a, cal_slope=s))
    out = pd.DataFrame(rows)
    return out


# ---------------------------------------------------------------------------------------
# Comment 4 - descriptive fixed-specificity / fixed-sensitivity operating points
# ---------------------------------------------------------------------------------------

def operating_point(y, p, target=0.90, fix="specificity"):
    """Discrete ROC step rule: among observed thresholds, take the one with the highest
    sensitivity subject to specificity >= target (or the highest specificity subject to
    sensitivity >= target). Returns the achieved operating point and its counts."""
    y = np.asarray(y)
    fpr, tpr, thr = roc_curve(y, p)
    spec = 1 - fpr
    if fix == "specificity":
        ok = np.where(spec >= target)[0]
        i = ok[np.argmax(tpr[ok])]
    else:
        ok = np.where(tpr >= target)[0]
        i = ok[np.argmax(spec[ok])]
    P, N = int(y.sum()), int((1 - y).sum())
    return dict(threshold=float(thr[i]), sensitivity=float(tpr[i]), specificity=float(spec[i]),
                TP=int(round(tpr[i] * P)), TN=int(round(spec[i] * N)), P=P, N=N)


def clopper_pearson(k, n, alpha=0.05):
    lo = stats.beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def operating_point_bootstrap(y, p, target=0.90, fix="specificity", B=2000, seed=SEED):
    """Bootstrap CI in which the threshold is RE-SELECTED in every resample, so the interval
    also reflects threshold-selection variability (still conditional on the given predictions)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p)
    vals = []
    key = "sensitivity" if fix == "specificity" else "specificity"
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(operating_point(y[idx], p[idx], target, fix)[key])
    return np.percentile(vals, [2.5, 97.5])


# ---------------------------------------------------------------------------------------
# Comment 5 - a-priori feature families, family-level stability and grouped permutation
# ---------------------------------------------------------------------------------------

FAMILY_RULES = [  # defined before looking at importance results
    ("timing",      r"^(total_time|air_time|paper_time)\d+$"),
    ("kinematic",   r"^mean_(speed|acc|jerk)_(in_air|on_paper)\d+$"),
    ("pressure",    r"^pressure_(mean|var)\d+$"),
    ("tremor_gmrt", r"^(gmrt_in_air|gmrt_on_paper|mean_gmrt)\d+$"),
    ("spatial",     r"^(max_x_extension|max_y_extension|disp_index)\d+$"),
    ("pen_lifts",   r"^num_of_pendown\d+$"),
]


FAMILY_NAMES = [f for f, _ in FAMILY_RULES]


def feature_family(name: str) -> str:
    for fam, rx in FAMILY_RULES:
        if re.match(rx, name):
            return fam
    raise ValueError(f"unmapped feature {name}")


def family_selection_stability(selected: np.ndarray, names):
    """Per fold: share of each family among selected features; per family: mean +/- SD across
    folds and the fraction of folds in which the family contributes >= 1 selected feature."""
    fams = np.array([feature_family(n) for n in names])
    rows = []
    for fam in np.unique(fams):
        cols = fams == fam
        n_sel = selected[:, cols].sum(1)
        share = n_sel / np.maximum(selected.sum(1), 1)
        rows.append(dict(family=fam, n_features=int(cols.sum()),
                         mean_selected=n_sel.mean(), sd_selected=n_sel.std(ddof=1),
                         mean_share=share.mean(), sd_share=share.std(ddof=1),
                         folds_with_any=float(np.mean(n_sel > 0))))
    return pd.DataFrame(rows)


def grouped_permutation_importance(pipeline, X_test: pd.DataFrame, y_test, n_repeats=50, seed=0):
    """Permute all columns of a family JOINTLY (same row permutation) in the outer test fold and
    record the decrease in ROC-AUC. Correlated substitutes inside a family can no longer mask
    each other. Call once per outer fold with that fold's fitted pipeline; seed = 42 + fold."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
    fams = pd.Series([feature_family(c) for c in X_test.columns], index=X_test.columns)
    out = {}
    for fam in fams.unique():
        cols = fams.index[fams == fam]
        drops = []
        for _ in range(n_repeats):
            Xp = X_test.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].to_numpy()[perm]
            drops.append(base - roc_auc_score(y_test, pipeline.predict_proba(Xp)[:, 1]))
        out[fam] = float(np.mean(drops))
    return out  # dict family -> mean AUC decrease in this fold


def family_rank_stability(group_imp: pd.DataFrame):
    """group_imp: rows = outer folds, columns = families. Returns mean pairwise Spearman
    between folds and, per family, the fraction of folds in which it ranks first."""
    rhos = [stats.spearmanr(group_imp.iloc[i], group_imp.iloc[j]).correlation
            for i, j in combinations(range(len(group_imp)), 2)]
    first = group_imp.idxmax(axis=1).value_counts(normalize=True)
    return float(np.nanmean(rhos)), first


# ---------------------------------------------------------------------------------------
# Comment 6 - separate selection changes from ranking changes; ties; top-10 rule; MC error
# ---------------------------------------------------------------------------------------

def mean_pairwise_spearman(M: np.ndarray):
    rhos = [stats.spearmanr(M[i], M[j]).correlation for i, j in combinations(range(M.shape[0]), 2)]
    return float(np.nanmean(rhos))


def stability_decomposition(importance: np.ndarray, selected: np.ndarray, common_frac=0.8):
    """(a) all 450 dims (unselected = 0; mixes selection and ranking, many ties - as before);
    (b) only 'commonly selected' features (retained in >= common_frac of folds), restricted to
        folds where ALL of them were selected -> pure ranking stability, no structural zeros;
    (c) Spearman computed per fold pair on the intersection of the two selected sets."""
    a = mean_pairwise_spearman(importance)
    freq = selected.mean(0)
    common = np.where(freq >= common_frac)[0]
    folds_all = np.where(selected[:, common].all(1))[0]
    b = mean_pairwise_spearman(importance[np.ix_(folds_all, common)]) if len(common) > 2 and len(folds_all) > 1 else np.nan
    rhos = []
    for i, j in combinations(range(importance.shape[0]), 2):
        inter = np.where(selected[i] & selected[j])[0]
        if len(inter) > 2:
            rhos.append(stats.spearmanr(importance[i, inter], importance[j, inter]).correlation)
    c = float(np.nanmean(rhos))
    return dict(rho_all450=a, n_common=len(common), n_folds_common=len(folds_all),
                rho_common=b, rho_intersection=c)


def top10_frequency(importance: np.ndarray, names, k=10):
    """Rule: within a fold, only features with strictly positive importance are eligible;
    features are ranked by importance; a feature counts as top-k if fewer than k eligible
    features have strictly larger importance (so ties at position k are all counted, and
    zero / negative importances never enter). Returns the fraction of folds per feature."""
    hits = np.zeros(importance.shape[1])
    for row in importance:
        pos = row > 0
        for j in np.where(pos)[0]:
            if np.sum(row[pos] > row[j]) < k:
                hits[j] += 1
    return pd.Series(hits / importance.shape[0], index=names).sort_values(ascending=False)


def monte_carlo_agreement(imp_5: np.ndarray, imp_30: np.ndarray):
    """Agreement of permutation importance computed with 5 vs 30 permutations in the same
    folds: mean within-fold Spearman over selected features and the max absolute difference."""
    rhos = [stats.spearmanr(imp_5[f], imp_30[f]).correlation for f in range(imp_5.shape[0])]
    return float(np.nanmean(rhos)), float(np.max(np.abs(imp_5 - imp_30)))


# ---------------------------------------------------------------------------------------
# Comment 8 - reproducibility metadata
# ---------------------------------------------------------------------------------------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_versions():
    import platform, sklearn, scipy, numpy, pandas, matplotlib
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "numpy": numpy.__version__, "scipy": scipy.__version__,
            "pandas": pandas.__version__, "matplotlib": matplotlib.__version__}


# ---------------------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.exit("r2_additional_analyses.py is a helper module. Run: python analyze_r2.py results data.csv")
