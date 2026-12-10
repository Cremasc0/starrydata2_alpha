"""Like-for-like baselines on the exact rows/folds used by the Phase-3B Track B
search (2,124 rows with a measured 300 K anchor, same frozen GroupKFold)."""
import os
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["JULIA_NUM_THREADS"] = "6"

import json, sys
import numpy as np
sys.path.insert(0, ".")
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
from src.features_alpha import load_dev
from src.run_pysr_alpha import build_v2_features, COLS_A, COLS_B

SEED = 42
LGB = dict(n_estimators=120, learning_rate=0.04, num_leaves=15, min_child_samples=15,
           n_jobs=6, random_state=SEED, verbose=-1, deterministic=True,
           force_col_wise=True)


def met(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


def run(X, y, folds, cols):
    Xd = X[cols].to_numpy(float)
    n = len(y)
    oof = {k: np.full(n, np.nan) for k in ["const1", "mean", "ridge", "lgb"]}
    for f in folds:
        tr, te = np.array(f["train_idx"]), np.array(f["test_idx"])
        oof["const1"][te] = 1.0
        oof["mean"][te] = y[tr].mean()
        r = Pipeline([("i", SimpleImputer(strategy="median")),
                      ("s", StandardScaler()),
                      ("m", Ridge(alpha=1.0, random_state=SEED))])
        r.fit(Xd[tr], y[tr])
        oof["ridge"][te] = r.predict(Xd[te])
        g = lgb.LGBMRegressor(**LGB)
        g.fit(Xd[tr], y[tr])
        oof["lgb"][te] = g.predict(Xd[te])
    out = {k: met(y, v) for k, v in oof.items()}
    base = out["mean"]["MAE"]
    for v in out.values():
        v["gain_pct"] = float(100 * (base - v["MAE"]) / base)
    return out


df, Xb, y, groups = load_dev("data/dev_starrydata_alpha.parquet")
V = build_v2_features(Xb)
splits = json.loads(open("data/splits.json").read())
folds = splits["folds"]
have = V["log10_k300"].notna().to_numpy()
sub = np.where(have)[0]
f2s = np.full(len(V), -1, int)
f2s[sub] = np.arange(len(sub))
foldsB = [{"fold": f["fold"],
           "train_idx": f2s[np.asarray(f["train_idx"])].tolist(),
           "test_idx": f2s[np.asarray(f["test_idx"])].tolist()} for f in folds]
foldsB = [{"fold": f["fold"],
           "train_idx": [i for i in f["train_idx"] if i >= 0],
           "test_idx": [i for i in f["test_idx"] if i >= 0]} for f in foldsB]

res = {}
res["A_all_rows"] = run(V, y, folds, COLS_A)
res["B_subset"] = run(V.iloc[sub], y[sub], foldsB, COLS_B)

for k, v in res.items():
    print(f"--- {k} ---")
    for m in ["const1", "mean", "ridge", "lgb"]:
        print(f"  {m:7s} MAE={v[m]['MAE']:.4f} RMSE={v[m]['RMSE']:.4f} "
              f"R2={v[m]['R2']:+.4f} gain={v[m]['gain_pct']:+.2f}%")

json.dump(res, open("results/baselines_v2.json", "w"), indent=2)
