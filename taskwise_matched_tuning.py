"""R2 (Reviewer 1, comment 7): single-task models with the SAME inner-CV tuning as the multi-task
models (same classifier grids, same outer folds, inner stratified 5-fold grid search on ROC-AUC).
With only 18 features per task, K-FFS is kept in the pipeline with n_top = 18 (all features retained),
so the classifier hyperparameter grids are identical to the multi-task analysis. Usage: python taskwise_matched_tuning.py data.csv results"""
import sys, re, time, json
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, accuracy_score
import darwin_nested_cv_r2 as M

SEED = M.SEED
d = pd.read_csv(sys.argv[1]); out = sys.argv[2]
feats = [c for c in d.columns if c not in ("ID", "class")]
X = d[feats].to_numpy(float); y = (d["class"] == "P").astype(int).to_numpy()
pipes, grids = M.make_pipes()
for g in grids.values():
    g["kffs__n_top"] = [18]  # all 18 task features retained; classifier grids identical to multi-task
splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(X, y))
rows, t0 = [], time.time()
for t in range(1, 26):
    cols = [i for i, c in enumerate(feats) if re.search(rf"\D{t}$", c)]
    Xt = X[:, cols]
    res = {k: [] for k in list(pipes) + ["ENS"]}
    for f, (tr, te) in enumerate(splits):
        inner = StratifiedKFold(5, shuffle=True, random_state=SEED + f)
        ps = {}
        for k, p in pipes.items():
            gs = GridSearchCV(p, grids[k], scoring="roc_auc", cv=inner, n_jobs=2).fit(Xt[tr], y[tr])
            ps[k] = gs.predict_proba(Xt[te])[:, 1]
        ps["ENS"] = np.mean(list(ps.values()), axis=0)
        for k, p in ps.items():
            res[k].append((accuracy_score(y[te], p >= .5), roc_auc_score(y[te], p)))
    for k, v in res.items():
        v = np.array(v)
        rows.append(dict(task=t, model=k, acc_mean=v[:, 0].mean(), acc_sd=v[:, 0].std(ddof=1),
                         auc_mean=v[:, 1].mean(), auc_sd=v[:, 1].std(ddof=1),
                         auc_folds=json.dumps(v[:, 1].round(5).tolist())))
    print(f"task {t} done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/taskwise_matched_tuning.csv", index=False)
print("done", time.time() - t0)
