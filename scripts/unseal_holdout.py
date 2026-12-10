"""Unseal data/locked_holdout.parquet -- ONE-SHOT final evaluation.

DO NOT RUN THIS AUTOMATICALLY. The holdout was sealed in Phase 1 and has never
been used for training, tuning or model selection. Run it exactly once, after a
human has approved the frozen formula in ACTION_REQUIRED.md.

    python scripts/unseal_holdout.py

The formula, its constants and its feature list are read from
results/final_formulas_v2.json (Phase 3B); if that file is absent it falls back
to results/final_formulas.json (Phase 3A). Nothing is refitted here.

If the selected formula is Track B (uses the 300 K anchor), rows of the holdout
without a measured 300 K point are scored with the Track A fallback formula;
that composite is what the report calls "Track B + fallback".

Output is appended to results/holdout_report.json (timestamped).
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
import sympy as sp
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_alpha import build_features  # noqa: E402
from src.run_pysr_alpha import build_v2_features  # noqa: E402
from src.sr_utils import make_evaluator  # noqa: E402

DEV = ROOT / "data" / "dev_starrydata_alpha.parquet"
HOLD = ROOT / "data" / "locked_holdout.parquet"
RESULTS = ROOT / "results"
SEED = 42
LGB_PARAMS = dict(n_estimators=120, learning_rate=0.04, num_leaves=15,
                  min_child_samples=15, n_jobs=6, random_state=SEED,
                  verbose=-1, deterministic=True, force_col_wise=True)


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


def load_bundle():
    v2 = RESULTS / "final_formulas_v2.json"
    if v2.exists():
        d = json.loads(v2.read_text())
        return {"version": "3B", "selected": d["selected"],
                "fallback": d.get("fallback"), "features": "v2"}
    v1 = RESULTS / "final_formulas.json"
    d = json.loads(v1.read_text())
    return {"version": "3A", "selected": d["selected"],
            "fallback": None, "features": "v1"}


def predict(entry, V):
    """Evaluate a frozen formula (constants already substituted) on a feature frame."""
    cols = entry["features"]
    X = V[cols].to_numpy(float)
    sx = sp.sympify(entry["sympy"])
    vs = sorted([s for s in sx.free_symbols if s.name.startswith("x")],
                key=lambda s: int(s.name[1:]))
    with np.errstate(all="ignore"):
        p = make_evaluator(sx, vs)(X, [])
    return np.asarray(p, dtype=float)


def main():
    if not HOLD.exists():
        sys.exit(f"missing {HOLD}")
    b = load_bundle()
    sel, fb = b["selected"], b["fallback"]

    dev = pd.read_parquet(DEV)
    hold = pd.read_parquet(HOLD)
    Xd, Xh = build_features(dev), build_features(hold)
    ydev, yhold = dev["alpha"].to_numpy(float), hold["alpha"].to_numpy(float)

    if b["features"] == "v2":
        Vd, Vh = build_v2_features(Xd), build_v2_features(Xh)
    else:
        Vd, Vh = Xd, Xh

    pred = predict(sel, Vh)
    used_fallback = np.zeros(len(yhold), dtype=bool)
    if fb is not None:
        need = ~np.isfinite(pred)
        if not need.any() and sel["track"] == "B":
            need = Vh["log10_k300"].isna().to_numpy()
        if need.any():
            pred = np.where(need, predict(fb, Vh), pred)
            used_fallback = need
    pred = np.nan_to_num(pred, nan=float(np.median(ydev)), posinf=1e6, neginf=-1e6)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "bundle_version": b["version"],
        "track": sel["track"],
        "formula": sel["sympy"],
        "fitted_constants": sel["theta"],
        "features_used": sel["features"],
        "n_free_constants": sel["n_free_constants"],
        "fallback_formula": fb["sympy"] if fb else None,
        "n_dev": int(len(dev)), "n_holdout": int(len(hold)),
        "n_rows_scored_by_fallback": int(used_fallback.sum()),
        "holdout_families": sorted(hold["alloy_family"].unique().tolist()),
        "scores": {"symbolic": metrics(yhold, pred)},
    }
    out["scores"]["const_alpha_1"] = metrics(yhold, np.ones_like(yhold))
    out["scores"]["dev_train_mean"] = metrics(yhold, np.full_like(yhold, ydev.mean()))

    cols = sel["features"]
    ridge = Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler()),
                      ("m", Ridge(alpha=1.0, random_state=SEED))])
    ridge.fit(Vd[cols].to_numpy(float), ydev)
    out["scores"]["ridge"] = metrics(yhold, ridge.predict(Vh[cols].to_numpy(float)))

    gbm = lgb.LGBMRegressor(**LGB_PARAMS)
    gbm.fit(Vd[cols].to_numpy(float), ydev)
    out["scores"]["lightgbm"] = metrics(yhold, gbm.predict(Vh[cols].to_numpy(float)))

    base = out["scores"]["dev_train_mean"]["MAE"]
    for v in out["scores"].values():
        v["gain_pct_vs_train_mean"] = float(100 * (base - v["MAE"]) / base)

    per_fam = {}
    for fam in hold["alloy_family"].unique():
        m = (hold["alloy_family"] == fam).to_numpy()
        if m.sum() >= 3:
            per_fam[str(fam)] = {**metrics(yhold[m], pred[m]), "n": int(m.sum())}
    out["per_family_symbolic"] = per_fam

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "holdout_report.json"
    hist = []
    if path.exists():
        try:
            old = json.loads(path.read_text())
            hist = old if isinstance(old, list) else [old]
        except Exception:
            hist = []
    hist.append(out)
    path.write_text(json.dumps(hist, indent=2), encoding="utf-8")

    print(json.dumps(out["scores"], indent=2))
    print("\nformula:", sel["sympy"])
    if fb:
        print("fallback:", fb["sympy"])
    print("written to", path)


if __name__ == "__main__":
    main()
