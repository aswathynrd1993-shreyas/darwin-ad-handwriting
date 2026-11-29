"""Post-processing for Revision 2 (Reviewer 1, comments 1-8). Usage: python analyze_r2.py results data.csv"""
import sys, json, hashlib
from itertools import combinations
import numpy as np, pandas as pd
from scipy import stats
import r2_additional_analyses as R

res, data = sys.argv[1], sys.argv[2]
M = ["LR", "RF", "GB", "ENS"]
out = {}
fm = pd.read_csv(f"{res}/fold_level_metrics.csv")
fm["outer_fold"] = (fm.repeat - 1) * 5 + fm.fold - 1
oof = pd.read_csv(f"{res}/oof_probabilities_by_repeat.csv")
avg = oof.groupby("ID", sort=False).agg({"y": "first", **{f"p_{m}": "mean" for m in M}}).reset_index()
J = json.load(open(f"{res}/results.json"))

# 0. reproduction check against the published Revision 1 results
pub = json.load(open("results_revision1/results.json"))
out["reproduction"] = {m: dict(
    fold_acc_new=J["summary"][m]["fold_mean"]["accuracy"], fold_acc_pub=pub["summary"][m]["fold_mean"]["accuracy"],
    fold_auc_new=J["summary"][m]["fold_mean"]["auc"], fold_auc_pub=pub["summary"][m]["fold_mean"]["auc"],
    pooled_TP_new=J["summary"][m]["pooled_oof"]["TP"], pooled_TP_pub=pub["summary"][m]["pooled_oof"]["TP"])
    for m in M}

# 1-2. fold-level, per-repeat pooled metrics and calibration by repeat
pr = R.per_repeat_summary(oof.assign(repeat=oof.repeat))
out["per_repeat"] = pr.round(4).to_dict("records")
out["per_repeat_range"] = {m: {k: [float(pr[pr.model == m][k].min()), float(pr[pr.model == m][k].max())]
                               for k in ["accuracy", "auc", "brier", "cal_intercept", "cal_slope"]} for m in M}
out["repeat_averaged_calibration"] = {m: dict(zip(["intercept", "slope"],
                                     R.calibration_intercept_slope(avg.y, avg[f"p_{m}"]))) for m in M}

# 3. Table 4 with Holm adjustment
pt = R.pairwise_table(fm, avg, n_train=174 - 174 / 5, n_test=174 / 5)
out["pairwise"] = pt.round(4).to_dict("records")

# 4. operating points
ops = {}
for m in M:
    for fix in ("specificity", "sensitivity"):
        op = R.operating_point(avg.y, avg[f"p_{m}"], 0.90, fix)
        key = "sensitivity" if fix == "specificity" else "specificity"
        k, n = (op["TP"], op["P"]) if key == "sensitivity" else (op["TN"], op["N"])
        cp = R.clopper_pearson(k, n)
        bs = R.operating_point_bootstrap(avg.y.to_numpy(), avg[f"p_{m}"].to_numpy(), 0.90, fix)
        ops[f"{m}_{key}_at_{fix}90"] = dict(**op, value=k / n, k=k, n=n, cp95=[float(cp[0]), float(cp[1])],
                                           boot95_reselected=[float(bs[0]), float(bs[1])])
out["operating_points"] = ops

# 5-6. explanation stability
names = open(f"{res}/feature_names.txt").read().split()
fams = np.array([R.feature_family(x) for x in names])
expl = {}
for m in ["LR", "RF", "GB"]:
    I5 = np.load(f"{res}/perm_importance_5_{m}.npy"); I30 = np.load(f"{res}/perm_importance_30_{m}.npy")
    S = np.load(f"{res}/selected_{m}.npy")
    e = dict(stability_5perm=R.stability_decomposition(I5, S), stability_30perm=R.stability_decomposition(I30, S))
    t10 = R.top10_frequency(I5, names); t10_30 = R.top10_frequency(I30, names)
    e["top10_new_rule_5perm"] = t10.head(8).round(3).to_dict()
    e["top10_new_rule_30perm"] = t10_30.head(8).round(3).to_dict()
    # Monte Carlo agreement within fold, over selected features only
    rho = [stats.spearmanr(I5[f, S[f]], I30[f, S[f]]).statistic for f in range(len(S))]
    e["mc_within_fold_spearman_mean"] = float(np.nanmean(rho)); e["mc_within_fold_spearman_min"] = float(np.nanmin(rho))
    e["mc_max_abs_diff"] = float(np.max(np.abs(I5 - I30)))
    e["mc_sd_mean_importance_5"] = float(I5[S].std());
    # top-5 by mean importance with 30 permutations
    mean30 = pd.Series(I30.mean(0), index=names).sort_values(ascending=False)
    e["top5_mean_30perm"] = mean30.head(5).round(4).to_dict()
    mean5 = pd.Series(I5.mean(0), index=names).sort_values(ascending=False)
    e["top5_mean_5perm"] = mean5.head(5).round(4).to_dict()
    # family share among the top-15 by mean importance (as in Fig. 4)
    e["top15_family_counts_5perm"] = pd.Series(fams[[names.index(x) for x in mean5.head(15).index]]).value_counts().to_dict()
    # family selection stability
    fsel = R.family_selection_stability(S, names)
    e["family_selection"] = fsel.round(4).to_dict("records")
    # grouped importance
    G = pd.read_csv(f"{res}/grouped_importance_{m}.csv", index_col=0)
    e["grouped_mean"] = G.mean().round(4).to_dict(); e["grouped_sd"] = G.std(ddof=1).round(4).to_dict()
    rho_g, first = R.family_rank_stability(G)
    e["grouped_rank_spearman"] = rho_g; e["grouped_first_frac"] = first.round(3).to_dict()
    e["grouped_positive_frac"] = (G > 0).mean().round(3).to_dict()
    expl[m] = e
out["explanations"] = expl
out["fallback"] = json.load(open(f"{res}/selector_fallback_log.json"))

# 8. reproducibility metadata
out["sha256_data"] = hashlib.sha256(open(data, "rb").read()).hexdigest()
out["env"] = R.environment_versions()
out["runtime_s"] = J["runtime_s"]

json.dump(out, open(f"{res}/r2_analysis.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)[:20000])
