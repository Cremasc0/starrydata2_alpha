"""Freeze the Phase-3B formulas: refit constants once on the full dev set (or
the 300 K-anchor subset for Track B), express them in O(1) physical units and
store everything the holdout script needs.

Writes results/final_formulas_v2.json. Reads only data/dev_starrydata_alpha.parquet.
"""
import os

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["JULIA_NUM_THREADS"] = "6"

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_alpha import load_dev  # noqa: E402
from src.run_pysr_alpha import build_v2_features, COLS_A, COLS_B, FEATURE_DEFS  # noqa: E402
from src.sr_utils import parametrize, make_evaluator, refit_constants  # noqa: E402

RESULTS = ROOT / "results"
SEED = 42


def var_symbols(expr):
    vs = [s for s in expr.free_symbols if re.fullmatch(r"x\d+", s.name)]
    return sorted(vs, key=lambda s: int(s.name[1:]))


def make_entry(track, cand, V, y, cols, rows=None):
    feats = list(cand["features_used"])
    idx = [cols.index(f) for f in feats]
    Xall = V[cols].to_numpy(float)
    yv = y
    if rows is not None:
        Xall, yv = Xall[rows], y[rows]
    Xs = Xall[:, idx]

    sx = sp.sympify(cand["sympy"])
    vs = var_symbols(sx)
    pexpr, params, x0 = parametrize(sx)
    fold_thetas = [f.get("theta", []) for f in cand.get("per_fold", [])]
    theta = refit_constants(pexpr, vs, Xs, yv, x0=x0, n_starts=40, seed=SEED,
                            extra_starts=fold_thetas)
    ev = make_evaluator(pexpr, vs)
    with np.errstate(all="ignore"):
        pred = ev(Xs, theta)
    pred = np.nan_to_num(pred, nan=float(np.median(yv)),
                         posinf=float(np.median(yv)),
                         neginf=float(np.median(yv)))
    ss_res = float(((yv - pred) ** 2).sum())
    ss_tot = float(((yv - yv.mean()) ** 2).sum())

    subs = {p: sp.Float(float(v)) for p, v in zip(params, np.atleast_1d(theta))}
    expr_scaled = sp.simplify(pexpr.subs(subs))
    co = sp.count_ops(expr_scaled)
    n_ops = int(sum(co.values())) if isinstance(co, dict) else int(co)

    return {
        "track": track,
        "features": feats,
        "feature_formulas": {f: FEATURE_DEFS.get(f, "") for f in feats},
        "sympy": str(expr_scaled),
        "theta": [float(v) for v in np.atleast_1d(theta)],
        "n_free_constants": int(len(params)),
        "pysr_complexity": int(cand["complexity"]),
        "n_ops_pretty": n_ops,
        "dev_in_sample": {"MAE": float(np.abs(yv - pred).mean()),
                          "R2": float(1 - ss_res / ss_tot),
                          "n": int(len(yv)),
                          "pred_min": float(pred.min()),
                          "pred_max": float(pred.max())},
        "oof": cand["oof"],
        "per_fold": cand["per_fold"],
        "stability": cand["stability"],
        "sanity": cand["sanity"],
    }


def main():
    res = json.loads((RESULTS / "pysr_results_v2.json").read_text())
    df, Xbase, y, groups = load_dev(ROOT / "data" / "dev_starrydata_alpha.parquet")
    V = build_v2_features(Xbase)
    have = V["log10_k300"].notna().to_numpy()
    sub = np.where(have)[0]

    out = {"phase": "3B", "tracks": {}, "verdict": res.get("verdict")}
    for track, entry in res["tracks"].items():
        cols = COLS_A if track == "A" else COLS_B
        rows = None if track == "A" else sub
        picked = []
        seen = set()
        for key in ["best", "best_le12"]:
            c = entry.get(key)
            if not c or c["sympy"] in seen:
                continue
            seen.add(c["sympy"])
            picked.append(c)
        for c in entry.get("candidates", [])[:3]:
            if c["sympy"] not in seen:
                seen.add(c["sympy"])
                picked.append(c)
        out["tracks"][track] = [make_entry(track, c, V, y, cols, rows)
                                for c in picked[:3]]

    # ---- select the deliverable.
    # Prefer the best <=12-operator form when it is within 2 % of the best
    # out-of-group MAE overall; otherwise take the outright best (<=14 ops).
    all_entries = [e for entries in out["tracks"].values() for e in entries]
    le12 = [e for e in all_entries if e["pysr_complexity"] <= 12]
    best_any = min(all_entries, key=lambda e: e["oof"]["MAE"])
    best_le12 = min(le12, key=lambda e: e["oof"]["MAE"]) if le12 else None
    if best_le12 and best_le12["oof"]["MAE"] <= best_any["oof"]["MAE"] * 1.02:
        best = best_le12
        out["selection_rule"] = ("best <=12-op form, which is within 2% of the "
                                 "best <=14-op MAE")
    else:
        best = best_any
        out["selection_rule"] = "outright best <=14-op MAE"
    out["best_le12"] = best_le12
    out["best_le14"] = best_any
    out["selected"] = best

    # ---- Track B bundle gets a Track A fallback for missing 300 K anchors
    if best and best["track"] == "B":
        a = out["tracks"].get("A") or []
        out["fallback"] = a[0] if a else None
    else:
        out["fallback"] = None

    (RESULTS / "final_formulas_v2.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    for track, entries in out["tracks"].items():
        print(f"--- track {track} ---")
        for e in entries:
            print(f"  cx={e['pysr_complexity']:2d} nconst={e['n_free_constants']} "
                  f"OOF MAE={e['oof']['MAE']:.4f} gain={e['oof']['gain_pct_vs_train_mean']:+.2f}% "
                  f"| {e['sympy']}")
            print(f"     in-sample R2={e['dev_in_sample']['R2']:.4f} "
                  f"pred [{e['dev_in_sample']['pred_min']:.3f}, "
                  f"{e['dev_in_sample']['pred_max']:.3f}]")
    print("\nSELECTED:", best["track"], best["sympy"])
    print("verdict:", json.dumps(res.get("verdict")))


if __name__ == "__main__":
    main()
