"""Minimum detectable difference (80% power, alpha 0.05) of the Nadeau-Bengio corrected t-test
for each model pair. Usage: python mde_power.py results"""
import sys, itertools, numpy as np, pandas as pd
from scipy import stats
fm = pd.read_csv(f"{sys.argv[1]}/fold_level_metrics.csv").sort_values(["model", "repeat", "fold"])
J, n_test, n_train = 25, 174 / 5, 174 - 174 / 5
k = (stats.t.ppf(0.975, J - 1) + stats.t.ppf(0.80, J - 1)) * np.sqrt(1 / J + n_test / n_train)
for a, b in itertools.combinations(["LR", "RF", "GB", "ENS"], 2):
    for m, sc in (("accuracy", 100), ("auc", 1)):
        d = (fm[fm.model == a][m].to_numpy() - fm[fm.model == b][m].to_numpy()) * sc
        print(f"{a} vs {b} {m}: MDE80 = {k * d.std(ddof=1):.3f}")
