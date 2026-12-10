"""Phase 2: physics features + 5-second kill-switch gate.

Runs, on the frozen 5-fold GroupKFold splits of data/dev_starrydata_alpha.parquet:
  1. constant alpha = 1.0 (Umklapp)
  2. training-fold mean alpha
  3. Ridge (impute + scale fitted inside each training fold)
  4. shallow LightGBM
  5. y-randomisation leakage audit (same LightGBM pipeline, shuffled train labels)

Writes results/gate_check.json and results/gate_decision.json.
"""
import os

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["JULIA_NUM_THREADS"] = "6"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_alpha import TRACK_A, TRACK_B_EXTRA, load_dev  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 42

LGB_PARAMS = dict(n_estimators=120, learning_rate=0.04, num_leaves=15,
                  min_child_samples=15, n_jobs=6, random_state=SEED,
                  verbose=-1, deterministic=True, force_col_wise=True)


def metrics(y, p):
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)),
    }


def ridge_factory():
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("m", Ridge(alpha=1.0, random_state=SEED)),
    ])


def run_track(df, X, y, groups, folds, cols, tag, seed=SEED):
    Xt = X[cols].to_numpy(dtype=float)
    oof = {k: np.full(len(y), np.nan) for k in
           ["const1", "train_mean", "ridge", "lgb", "yrand"]}
    per_fold = []
    t0 = time.time()
    rng = np.random.default_rng(seed)
    for f in folds:
        tr, te = np.array(f["train_idx"]), np.array(f["test_idx"])
        ytr, yte = y[tr], y[te]

        oof["const1"][te] = 1.0
        oof["train_mean"][te] = ytr.mean()

        r = ridge_factory()
        r.fit(Xt[tr], ytr)
        oof["ridge"][te] = r.predict(Xt[te])

        m = lgb.LGBMRegressor(**LGB_PARAMS)
        m.fit(Xt[tr], ytr)
        oof["lgb"][te] = m.predict(Xt[te])

        yperm = rng.permutation(ytr)
        mp = lgb.LGBMRegressor(**LGB_PARAMS)
        mp.fit(Xt[tr], yperm)
        oof["yrand"][te] = mp.predict(Xt[te])

        per_fold.append({
            "fold": f["fold"], "n_test": int(len(te)),
            **{f"{k}_MAE": float(mean_absolute_error(yte, v[te]))
               for k, v in oof.items()},
        })

    res = {}
    for k, v in oof.items():
        res[k] = metrics(y, v)
    mae_tm = res["train_mean"]["MAE"]
    for k in ["ridge", "lgb", "yrand"]:
        res[k]["gain_pct_vs_train_mean"] = float(
            100.0 * (mae_tm - res[k]["MAE"]) / mae_tm)
    res["const1"]["gain_pct_vs_train_mean"] = float(
        100.0 * (mae_tm - res["const1"]["MAE"]) / mae_tm)
    res["_meta"] = {"track": tag, "features": cols, "n_rows": int(len(y)),
                    "per_fold": per_fold, "runtime_s": round(time.time() - t0, 2)}
    np.save(RESULTS / f"oof_{tag}.npy", oof["lgb"])
    return res


df, X, y, groups = load_dev(ROOT / "data" / "dev_starrydata_alpha.parquet")
splits = json.loads((ROOT / "data" / "splits.json").read_text())
folds = splits["folds"]

prep = json.loads((ROOT / "logs" / "prepare_report.json").read_text())

out = {
    "n_rows_dev": int(len(df)),
    "n_unique_compositions": int(prep["funnel"]["unique_canonical_compositions"]),
    "n_families_dev": int(pd.Series(groups).nunique()),
    "alpha_stats": {"mean": float(y.mean()), "std": float(y.std()),
                    "min": float(y.min()), "max": float(y.max())},
    "feature_nan_fraction": {c: float(X[c].isna().mean()) for c in X.columns},
    "track_A": run_track(df, X, y, groups, folds, TRACK_A, "A"),
    "track_B": run_track(df, X, y, groups, folds, TRACK_A + TRACK_B_EXTRA, "B"),
}

# ---------------------------------------------------------------- kill switch
A = out["track_A"]
B = out["track_B"]
mae_tm_A, mae_tm_B = A["train_mean"]["MAE"], B["train_mean"]["MAE"]
gain_A = float(100.0 * (mae_tm_A - A["lgb"]["MAE"]) / mae_tm_A)
gain_B = float(100.0 * (mae_tm_B - B["lgb"]["MAE"]) / mae_tm_B)
yrand_r2 = max(A["yrand"]["R2"], B["yrand"]["R2"])

checks = {
    "n_unique_compositions": out["n_unique_compositions"],
    "n_families": out["n_families_dev"],
    "data_count_pass": bool(out["n_unique_compositions"] >= 250
                            and out["n_families_dev"] >= 8),
    "y_randomization_R2": yrand_r2,
    "leakage_pass": bool(yrand_r2 <= 0.05),
    "lgb_gain_pct_track_A": gain_A,
    "lgb_gain_pct_track_B": gain_B,
    "signal_pass": bool(gain_A >= 15.0 or gain_B >= 15.0),
}
if not checks["data_count_pass"]:
    status = "KILL_SWITCH_LOW_COUNT"
elif not checks["leakage_pass"]:
    status = "KILL_SWITCH_LEAKAGE"
elif not checks["signal_pass"]:
    status = "KILL_SWITCH_WEAK_SIGNAL"
else:
    status = "GREEN_LIGHT_FOR_HOLDOUT"

tracks_to_run = []
if checks["signal_pass"]:
    if gain_A >= 15.0:
        tracks_to_run.append("A")
    if gain_B >= 15.0:
        tracks_to_run.append("B")
    tracks_to_run.sort(key=lambda t: 0 if t == "A" else 1)

decision = {"status": status, "checks": checks,
            "tracks_to_run": tracks_to_run,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}

(RESULTS / "gate_check.json").write_text(
    json.dumps(out, indent=2, default=float), encoding="utf-8")
(RESULTS / "gate_decision.json").write_text(
    json.dumps(decision, indent=2, default=float), encoding="utf-8")

print(json.dumps(decision, indent=2))
imap = {"const1": "Umklapp 1.0", "train_mean": "train-mean", "ridge": "Ridge",
        "lgb": "LightGBM", "yrand": "y-random"}
for trk in ["A", "B"]:
    r = out[f"track_{trk}"]
    print(f"--- Track {trk} (OOF pooled) ---")
    for k in ["const1", "train_mean", "ridge", "lgb", "yrand"]:
        g = r[k].get("gain_pct_vs_train_mean", float("nan"))
        print(f"  {imap[k]:11s} MAE={r[k]['MAE']:.4f} RMSE={r[k]['RMSE']:.4f} "
              f"R2={r[k]['R2']:+.4f} gain={g:+.2f}%")
