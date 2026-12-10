"""Phase 3: bounded local PySR discovery for the lattice-thermal-conductivity
decay exponent alpha.

For each track that passed the Phase-2 kill switch:
  * one bounded PySR run on the dev set (hard caps from the mission brief)
  * the top-5 Pareto forms (complexity 3..12) are re-validated by refitting
    their free constants strictly inside every frozen GroupKFold training split
    and scoring out-of-group (zero cheating). Feature normalisation is also
    fold-local and uses exactly the same rule as discovery (division by the
    training-fold standard deviation), so the algebraic form keeps its meaning.
  * physical sanity sweep over the [1,99] percentile box of every feature.
  * fold-to-fold stability of the refitted constants.

Usage:
    python src/run_pysr_alpha.py            # search + cross-fold verification
    python src/run_pysr_alpha.py --cv-only  # re-verify saved Pareto fronts

Outputs results/pysr_results.json and results/pysr_pareto_<track>.csv.
The sealed holdout is never read.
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
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_alpha import TRACK_A, TRACK_B_EXTRA, load_dev  # noqa: E402
from src.sr_utils import (parametrize, make_evaluator, refit_constants,  # noqa: E402
                          physical_sanity, structural_key)

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 42
TIMEOUT_S = 1800
CV_ONLY = "--cv-only" in sys.argv

TRACKS = {"A": list(TRACK_A), "B": list(TRACK_A) + list(TRACK_B_EXTRA)}


def oof_metrics(y, p):
    m = np.isfinite(p)
    if m.sum() < 5:
        return {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan"),
                "n": int(m.sum())}
    yy, pp = y[m], p[m]
    ss_res = float(((yy - pp) ** 2).sum())
    ss_tot = float(((yy - yy.mean()) ** 2).sum())
    return {"MAE": float(np.abs(yy - pp).mean()),
            "RMSE": float(np.sqrt(ss_res / len(yy))),
            "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
            "n": int(m.sum())}


def var_symbols(expr):
    """Return (symbols used by the expression, their column indices), ordered."""
    vs = [s for s in expr.free_symbols if re.fullmatch(r"x\d+", s.name)]
    vs = sorted(vs, key=lambda s: int(s.name[1:]))
    return vs, [int(s.name[1:]) for s in vs]


def search(track, Xt, y):
    """One bounded PySR run. Returns (pareto list, runtime seconds, params used)."""
    from pysr import PySRRegressor

    Ximp = Xt.fillna(Xt.median())
    scaled = Ximp / (Ximp.std().replace(0, 1.0) + 1e-12)
    kw = dict(
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "square", "log"],
        maxsize=12,
        niterations=80,
        populations=18,
        population_size=33,
        parallelism="multithreading",
        procs=0,
        timeout_in_seconds=TIMEOUT_S,
        random_state=SEED,
        deterministic=True,
        model_selection="best",
        verbosity=0,
        progress=False,
        temp_equation_file=False,
        delete_tempfiles=True,
    )
    t0 = time.time()
    try:
        model = PySRRegressor(**kw)
        model.fit(scaled.values, y)
    except Exception as e:
        print("[pysr] deterministic=True rejected (requires serial search):",
              type(e).__name__, str(e)[:160])
        kw.pop("deterministic")
        model = PySRRegressor(**kw)
        model.fit(scaled.values, y)
    runtime = time.time() - t0

    eqs = model.equations_.copy()
    pareto = []
    for i in range(len(eqs)):
        row = eqs.iloc[i]
        try:
            sx = model.sympy(i)
            sxs = str(sx)
        except Exception:
            sxs = str(row.get("sympy_format", row.get("equation")))
        pareto.append({
            "complexity": int(row["complexity"]),
            "loss": float(row["loss"]),
            "score": float(row.get("score", np.nan)),
            "equation": str(row.get("equation", sxs)),
            "sympy": sxs,
        })
    pd.DataFrame(pareto).to_csv(RESULTS / f"pysr_pareto_{track}.csv", index=False)
    return pareto, runtime


def cross_fold(track, pareto, Xt, y, folds, gate):
    """Refit the constants of each Pareto form inside every training fold."""
    out = []
    cand = [p for p in pareto if 3 <= p["complexity"] <= 12]
    cand.sort(key=lambda p: p["loss"])
    cand = cand[:5]
    mae_tm = gate[f"track_{track}"]["train_mean"]["MAE"]

    for c in cand:
        sx = sp.sympify(c["sympy"])
        vsyms, idx = var_symbols(sx)
        if len(vsyms) == 0 or max(idx) >= Xt.shape[1]:
            continue
        pexpr, params, disc_x0 = parametrize(sx)
        yhat = np.full(len(y), np.nan)
        per_fold, thetas = [], []
        for f in folds:
            tr, te = np.array(f["train_idx"]), np.array(f["test_idx"])
            # fold-local statistics only: median imputation + division by the
            # training-fold standard deviation (identical rule to discovery)
            raw_tr = Xt.iloc[tr]
            med_tr = raw_tr.median()
            imp_tr = raw_tr.fillna(med_tr)
            sc_tr = imp_tr.std().replace(0, 1.0).values
            Xtr = (imp_tr.values / sc_tr)[:, idx]
            Xte = (Xt.iloc[te].fillna(med_tr).values / sc_tr)[:, idx]
            try:
                pred, th = evaluate_candidate(str(sx), vsyms, Xtr, y[tr], Xte, disc_x0)
            except Exception as e:
                print("[cv] candidate failed:", c["sympy"], type(e).__name__, e)
                pred, th = np.full(len(te), np.nan), np.array([])
            yhat[te] = pred
            thetas.append([float(v) for v in np.atleast_1d(th)])
            per_fold.append({"fold": f["fold"],
                             **oof_metrics(y[te], pred),
                             "theta": [round(v, 6) for v in
                                       np.atleast_1d(th).tolist()]})
        oof = oof_metrics(y, yhat)
        oof["gain_pct_vs_train_mean"] = float(100 * (mae_tm - oof["MAE"]) / mae_tm)

        Xsanity = Xt.fillna(Xt.median()).values[:, idx]
        sanity = physical_sanity(pexpr, vsyms, Xsanity, theta=disc_x0, seed=SEED)
        if thetas and len(thetas[0]) > 0:
            T = np.array([t for t in thetas if len(t) == len(thetas[0])])
            if len(T) > 1:
                drift = float(np.max(T.std(axis=0) / (np.abs(T.mean(axis=0)) + 1e-12)))
            else:
                drift = float("nan")
        else:
            drift = float("nan")
        pos_folds = int(sum(1 for p in per_fold
                            if np.isfinite(p["R2"]) and p["R2"] > 0))
        out.append({
            "complexity": c["complexity"],
            "equation": c["equation"],
            "sympy": c["sympy"],
            "structural_key": structural_key(sx),
            "features_used": [TRACKS[track][i] for i in idx],
            "n_free_constants": int(len(params)),
            "discovery_loss_in_sample": c["loss"],
            "discovery_R2_in_sample": float(1 - c["loss"] / float(np.var(y))),
            "oof": oof,
            "per_fold": per_fold,
            "sanity": sanity,
            "stability": {"max_relative_constant_drift": drift,
                          "folds_with_positive_R2": pos_folds,
                          "n_folds": len(per_fold)},
        })
    out.sort(key=lambda r: r["oof"]["MAE"])
    return out


def evaluate_candidate(sympy_str, variable_syms, Xtr, ytr, Xte, x0):
    """Refit constants on the training fold, predict the test fold."""
    pexpr, params, _ = parametrize(sp.sympify(sympy_str))
    th = refit_constants(pexpr, variable_syms, Xtr, ytr,
                         x0=x0 if len(x0) == len(params) else np.ones(len(params)))
    ev = make_evaluator(pexpr, variable_syms)
    return ev(Xte, th), th


def main():
    df, X, y, groups = load_dev(ROOT / "data" / "dev_starrydata_alpha.parquet")
    splits = json.loads((ROOT / "data" / "splits.json").read_text())
    folds = splits["folds"]
    gate = json.loads((RESULTS / "gate_check.json").read_text())
    decision = json.loads((RESULTS / "gate_decision.json").read_text())
    tracks = decision.get("tracks_to_run") or []
    prev = {}
    if CV_ONLY and (RESULTS / "pysr_results.json").exists():
        prev = json.loads((RESULTS / "pysr_results.json").read_text())

    out = {"tracks": {}, "decision_status": decision["status"],
           "tracks_requested": tracks, "errors": {},
           "mode": "cv_only" if CV_ONLY else "search+cv"}
    for track in tracks:
        print(f"===== track {track} =====", flush=True)
        cols = TRACKS[track]
        Xt = X[cols]
        try:
            if CV_ONLY:
                pareto = (prev.get("tracks", {}).get(track, {}) or {}).get("pareto")
                if not pareto:
                    pth = RESULTS / f"pysr_pareto_{track}.csv"
                    pareto = pd.read_csv(pth).to_dict("records")
                runtime = (prev.get("tracks", {}).get(track, {}) or {}).get(
                    "runtime_s", float("nan"))
            else:
                pareto, runtime = search(track, Xt, y)
            cands = cross_fold(track, pareto, Xt, y, folds, gate)
            res = {"track": track, "features": cols, "n_rows": int(len(y)),
                   "runtime_s": runtime, "n_pareto_equations": len(pareto),
                   "pareto": pareto, "candidates": cands,
                   "best": cands[0] if cands else None}
            out["tracks"][track] = res
            if cands:
                b = cands[0]
                print(f"  best: {b['equation']}  OOF MAE={b['oof']['MAE']:.4f} "
                      f"R2={b['oof']['R2']:+.4f}", flush=True)
        except Exception as e:
            out["errors"][track] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        (RESULTS / "pysr_results.json").write_text(
            json.dumps(out, indent=2, default=float), encoding="utf-8")

    best = None
    for t, r in out["tracks"].items():
        if r.get("best") and (best is None
                              or r["best"]["oof"]["MAE"] < best[1]["oof"]["MAE"]):
            best = (t, r["best"])
    out["best_overall"] = {"track": best[0], **best[1]} if best else None
    (RESULTS / "pysr_results.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print("errors:", json.dumps(out.get("errors", {})))


if __name__ == "__main__":
    main()
