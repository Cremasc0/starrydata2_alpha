"""Freeze the discovered formulas: refit their constants once on the full dev
set, express them in physical units, and store everything needed for the
one-shot holdout evaluation.

Writes results/final_formulas.json. Reads only the dev set.
"""
import os

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["JULIA_NUM_THREADS"] = "6"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_alpha import TRACK_A, TRACK_B_EXTRA, build_features  # noqa: E402
from src.sr_utils import parametrize, make_evaluator, refit_constants  # noqa: E402

RESULTS = ROOT / "results"
TRACKS = {"A": list(TRACK_A), "B": list(TRACK_A) + list(TRACK_B_EXTRA)}


def build_entry(track, cand, Xdev, ydev):
    cols = TRACKS[track]
    Xt = Xdev[cols]
    med = Xt.median()
    Ximp = Xt.fillna(med)
    std = Ximp.std().replace(0, 1.0)

    sx = sp.sympify(cand["sympy"])
    vs = [s for s in sx.free_symbols if s.name.startswith("x")]
    vs = sorted(vs, key=lambda s: int(s.name[1:]))
    idx = [int(s.name[1:]) for s in vs]

    pexpr, params, x0 = parametrize(sx)
    Xfit = (Ximp.values / std.values)[:, idx]
    theta = refit_constants(pexpr, vs, Xfit, ydev, x0=x0)
    ev = make_evaluator(pexpr, vs)
    pred = ev(Xfit, theta)
    pred = np.nan_to_num(pred, nan=float(ydev.mean()))
    ss_res = float(((ydev - pred) ** 2).sum())
    ss_tot = float(((ydev - ydev.mean()) ** 2).sum())

    # symbolic form with the fitted constants substituted
    subs = {p: sp.Float(float(v)) for p, v in zip(params, np.atleast_1d(theta))}
    expr_scaled = sp.simplify(pexpr.subs(subs))

    # operational form in physical units: x_i -> feature_i / std_i
    raw_subs = {sp.Symbol(f"x{i}"): sp.Symbol(cols[i]) / thestd
                for i, thestd in zip(idx, std.values[[i for i in idx]])}
    expr_raw = sp.simplify(expr_scaled.subs(raw_subs))

    co = sp.count_ops(expr_scaled)
    ops = int(sum(co.values())) if isinstance(co, dict) else int(co)
    return {
        "track": track,
        "features": [cols[i] for i in idx],
        "column_index": idx,
        "sympy_scaled": str(expr_scaled),
        "theta": [float(v) for v in np.atleast_1d(theta)],
        "n_free_constants": int(len(params)),
        "scaling_std": {c: float(std[c]) for c in cols},
        "impute_median": {c: float(med[c]) for c in cols if np.isfinite(med[c])},
        "equation_pretty": str(expr_scaled),
        "equation_raw": str(expr_raw),
        "pysr_complexity": int(cand["complexity"]),
        "n_ops": int(ops),
        "dev_in_sample": {"MAE": float(np.abs(ydev - pred).mean()),
                          "R2": float(1 - ss_res / ss_tot)},
        "oof": cand["oof"],
        "per_fold": cand["per_fold"],
        "stability": cand["stability"],
        "sanity": cand["sanity"],
    }


def main():
    sr = json.loads((RESULTS / "pysr_results.json").read_text())
    dev = pd.read_parquet(ROOT / "data" / "dev_starrydata_alpha.parquet")
    Xdev = build_features(dev)
    ydev = dev["alpha"].to_numpy(float)

    out = {"tracks": {}}
    for track, data in sr["tracks"].items():
        if not data.get("candidates"):
            continue
        entries = [build_entry(track, c, Xdev, ydev)
                   for c in data["candidates"][:3]]
        out["tracks"][track] = entries

    best = None
    for track, entries in out["tracks"].items():
        for e in entries:
            if best is None or e["oof"]["MAE"] < best["oof"]["MAE"]:
                best = e
    out["selected"] = best
    (RESULTS / "final_formulas.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    for track, entries in out["tracks"].items():
        print(f"--- track {track} ---")
        for e in entries:
            print(f"  ops={e['pysr_complexity']:2d} nconst={e['n_free_constants']} "
                  f"OOF MAE={e['oof']['MAE']:.4f} R2={e['oof']['R2']:+.3f} | "
                  f"{e['sympy_scaled']}")
    print("\nSELECTED:", best["track"], best["sympy_scaled"])
    print("theta:", best["theta"])
    print("raw form:", best["equation_raw"])


if __name__ == "__main__":
    main()
