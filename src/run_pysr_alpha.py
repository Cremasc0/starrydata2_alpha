"""Phase 3B: full-budget PySR discovery for the lattice-thermal-conductivity
decay exponent alpha, on the frozen Phase-1 splits (dev only -- the holdout is
never touched).

What changed vs Phase 3A (`src/run_pysr_alpha_v1.py`):
  * O(1) dimensionless inputs instead of raw Kelvin / atomic-mass units, so the
    search spends operators on physics rather than on unit conversion
  * full compute budget: niterations=1200, populations=24, population_size=40,
    ncycles_per_iteration=550, maxsize=14, parsimony=0.002, 1200 s cap
  * `exp` added to the unary operators (protected against overflow)
  * Track B is searched on the subset that actually has a 300 K anchor, and the
    composite "fall back to Track A when 300 K is missing" predictor is scored
    out-of-group as well

Outputs
  results/pysr_results_v2.json
  results/pysr_pareto_v2_<track>.csv
  results/oof_v2_<track>.npy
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
from src.features_alpha import load_dev  # noqa: E402
from src.sr_utils import (parametrize, make_evaluator, refit_constants,  # noqa: E402
                          physical_sanity, structural_key)

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 42
TIMEOUT_S = 1200
CV_ONLY = "--cv-only" in sys.argv

# ---------------------------------------------------------------------------
# O(1) dimensionless feature design (deterministic constants -> no leakage)
# ---------------------------------------------------------------------------
COLS_A = ["Tm_kK", "M_100", "dr_10", "dchi", "VEC", "p_frac", "gamma_M", "S_mix"]
COLS_B = COLS_A + ["log10_k300"]

FEATURE_DEFS = {
    "Tm_kK": "T_melt_mix / 1000 K",
    "M_100": "mean_mass / 100 amu",
    "dr_10": "delta_r * 10",
    "dchi": "delta_chi (Pauling EN std)",
    "VEC": "mean valence-electron concentration",
    "p_frac": "fraction of valence electrons in p orbitals",
    "gamma_M": "Klemens mass-fluctuation disorder",
    "S_mix": "configurational mixing entropy / R",
    "log10_k300": "log10(kappa_L at 300 K [W/m/K])",
}


def build_v2_features(X):
    d = pd.DataFrame(index=X.index)
    d["Tm_kK"] = X["T_melt_mix"] / 1000.0
    d["M_100"] = X["mean_mass"] / 100.0
    d["dr_10"] = X["delta_r"] * 10.0
    d["dchi"] = X["delta_chi"]
    d["VEC"] = X["VEC"]
    d["p_frac"] = X["p_val_frac"]
    d["gamma_M"] = X["gamma_mass"]
    d["S_mix"] = X["S_mix_R"]
    d["log10_k300"] = X["log10_kappa_300K"]
    return d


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
    vs = [s for s in expr.free_symbols if re.fullmatch(r"x\d+", s.name)]
    vs = sorted(vs, key=lambda s: int(s.name[1:]))
    return vs, [int(s.name[1:]) for s in vs]


PARAMS = dict(
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["sqrt", "square", "log", "exp"],
    maxsize=14,
    niterations=1200,
    populations=24,
    population_size=40,
    ncycles_per_iteration=550,
    parsimony=0.002,
    parallelism="multithreading",
    procs=0,
    timeout_in_seconds=TIMEOUT_S,
    random_state=SEED,
    model_selection="best",
    verbosity=0,
    progress=False,
    temp_equation_file=False,
    delete_tempfiles=True,
)


def search(track, Xfit, y):
    """One bounded PySR run -> (pareto list, runtime seconds)."""
    from pysr import PySRRegressor

    t0 = time.time()
    model = PySRRegressor(**PARAMS)
    model.fit(Xfit, y)
    runtime = time.time() - t0

    eqs = model.equations_.copy()
    pareto = []
    for i in range(len(eqs)):
        row = eqs.iloc[i]
        try:
            sxs = str(model.sympy(i))
        except Exception:
            sxs = str(row.get("sympy_format", row.get("equation")))
        pareto.append({
            "complexity": int(row["complexity"]),
            "loss": float(row["loss"]),
            "score": float(row.get("score", np.nan)),
            "equation": str(row.get("equation", sxs)),
            "sympy": sxs,
        })
    pd.DataFrame(pareto).to_csv(RESULTS / f"pysr_pareto_v2_{track}.csv",
                                index=False)
    return pareto, runtime


def evaluate_form(sx_str, vsyms, idx, X, y, folds):
    """Refit constants inside every training fold, predict its held-out groups."""
    yhat = np.full(len(y), np.nan)
    per_fold, thetas = [], []
    pexpr, params, x0 = parametrize(sp.sympify(sx_str))
    ev = make_evaluator(pexpr, vsyms)
    for f in folds:
        tr, te = np.array(f["train_idx"]), np.array(f["test_idx"])
        if len(tr) < 10 or len(te) < 3:
            continue
        Xtr, Xte = X[tr][:, idx], X[te][:, idx]
        th = refit_constants(pexpr, vsyms, Xtr, y[tr], x0=x0,
                             n_starts=8, seed=SEED)
        with np.errstate(all="ignore"):
            pred = ev(Xte, th)
        yhat[te] = pred
        thetas.append([float(v) for v in np.atleast_1d(th)])
        per_fold.append({"fold": f["fold"], **oof_metrics(y[te], pred),
                         "theta": [round(v, 6) for v in np.atleast_1d(th).tolist()]})
    return yhat, per_fold, thetas


def strip_preds(node):
    """Remove in-memory prediction arrays before JSON serialisation."""
    if isinstance(node, dict):
        for k in list(node):
            if k == "_yhat":
                node.pop(k)
            else:
                strip_preds(node[k])
    elif isinstance(node, list):
        for v in node:
            strip_preds(v)


def cross_fold(track, pareto, X, y, folds, cols, train_mean_pred):
    """Score the top-5 Pareto forms (complexity 4..14) out of group."""
    cand = [p for p in pareto if 4 <= p["complexity"] <= 14]
    cand.sort(key=lambda p: p["loss"])
    cand = cand[:5]
    out = []
    for c in cand:
        sx = sp.sympify(c["sympy"])
        vsyms, idx = var_symbols(sx)
        if not vsyms or max(idx) >= len(cols):
            continue
        yhat, per_fold, thetas = evaluate_form(c["sympy"], vsyms, idx, X, y, folds)
        oof = oof_metrics(y, yhat)
        coverage = float(np.isfinite(yhat).sum() / len(y))
        oof["coverage"] = coverage
        base = oof_metrics(y, train_mean_pred)
        oof["gain_pct_vs_train_mean"] = float(
            100 * (base["MAE"] - oof["MAE"]) / base["MAE"]) if np.isfinite(
            oof["MAE"]) else float("nan")

        pexpr, params, disc_x0 = parametrize(sx)
        Xsanity = X[:, idx]
        sanity = physical_sanity(pexpr, vsyms, Xsanity, theta=disc_x0, seed=SEED)
        if thetas and len(thetas[0]) > 0:
            T = np.array([t for t in thetas if len(t) == len(thetas[0])])
            drift = (float(np.max(T.std(axis=0) / (np.abs(T.mean(axis=0)) + 1e-12)))
                     if len(T) > 1 else float("nan"))
        else:
            drift = float("nan")
        pos = int(sum(1 for p in per_fold if np.isfinite(p["R2"]) and p["R2"] > 0))
        out.append({
            "complexity": c["complexity"],
            "equation": c["equation"],
            "sympy": c["sympy"],
            "structural_key": structural_key(sx),
            "features_used": [cols[i] for i in idx],
            "n_free_constants": int(len(params)),
            "discovery_loss_in_sample": c["loss"],
            "discovery_R2_in_sample": float(1 - c["loss"] / float(np.var(y))),
            "oof": oof,
            "per_fold": per_fold,
            "sanity": sanity,
            "stability": {"max_relative_constant_drift": drift,
                          "folds_with_positive_R2": pos,
                          "n_folds": len(per_fold)},
            "_yhat": yhat,
        })
    out.sort(key=lambda r: r["oof"]["MAE"])
    return out


def train_mean_oof(y, folds):
    p = np.full(len(y), np.nan)
    for f in folds:
        tr, te = np.array(f["train_idx"]), np.array(f["test_idx"])
        p[te] = y[tr].mean()
    return p


def main():
    df, Xbase, y, groups = load_dev(ROOT / "data" / "dev_starrydata_alpha.parquet")
    splits = json.loads((ROOT / "data" / "splits.json").read_text())
    folds = splits["folds"]
    V = build_v2_features(Xbase)

    have_k300 = V["log10_k300"].notna().to_numpy()
    print(f"dev rows={len(V)}  with 300K anchor={have_k300.sum()}  "
          f"without={(~have_k300).sum()}", flush=True)

    out = {"phase": "3B", "dev_rows": int(len(V)),
           "n_with_kappa300": int(have_k300.sum()),
           "feature_defs": FEATURE_DEFS,
           "pysr_params": {k: v for k, v in PARAMS.items() if k != "verbosity"},
           "tracks": {}, "errors": {}}
    prev = {}
    if CV_ONLY and (RESULTS / "pysr_results_v2.json").exists():
        try:
            prev = json.loads((RESULTS / "pysr_results_v2.json").read_text())
        except Exception:
            prev = {}

    def prev_runtime(track):
        return (prev.get("tracks", {}).get(track, {}) or {}).get("runtime_s",
                                                                 float("nan"))

    # ---------------- Track A: all dev rows ----------------
    XA = V[COLS_A].to_numpy(float)
    yA = y
    tmA = train_mean_oof(yA, folds)
    print("===== Track A search =====", flush=True)
    try:
        if CV_ONLY:
            pareto = pd.read_csv(RESULTS / "pysr_pareto_v2_A.csv").to_dict("records")
            rt = prev_runtime("A")
        else:
            pareto, rt = search("A", XA, yA)
        cands = cross_fold("A", pareto, XA, yA, folds, COLS_A, tmA)
        best12 = next((c for c in cands if c["complexity"] <= 12), None)
        out["tracks"]["A"] = {
            "track": "A", "features": COLS_A, "n_rows": int(len(yA)),
            "runtime_s": rt, "n_pareto": len(pareto), "pareto": pareto,
            "candidates": cands, "best": cands[0] if cands else None,
            "best_le12": best12, "best_le14": cands[0] if cands else None,
            "baseline_train_mean": oof_metrics(yA, tmA),
        }
        np.save(RESULTS / "oof_v2_A.npy", np.array(
            cands[0]["_yhat"]) if cands else np.array([]))
        if cands:
            print(f"  A best: {cands[0]['equation']} MAE={cands[0]['oof']['MAE']:.4f} "
                  f"gain={cands[0]['oof']['gain_pct_vs_train_mean']:+.1f}%", flush=True)
    except Exception as e:
        out["errors"]["A"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    strip_preds(out)
    (RESULTS / "pysr_results_v2.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")

    # ---------------- Track B: subset with a 300 K anchor ----------------
    print("===== Track B search =====", flush=True)
    try:
        sub = np.where(have_k300)[0]
        VB = V.iloc[sub].copy()
        XB = VB[COLS_B].to_numpy(float)
        yB = y[sub]
        # map full-dev row indices -> subset positions (-1 when the row is out)
        full_to_sub = np.full(len(V), -1, dtype=int)
        full_to_sub[sub] = np.arange(len(sub))
        foldsB = []
        for f in folds:
            tr = full_to_sub[np.asarray(f["train_idx"], dtype=int)]
            te = full_to_sub[np.asarray(f["test_idx"], dtype=int)]
            foldsB.append({"fold": f["fold"],
                           "train_idx": tr[tr >= 0].tolist(),
                           "test_idx": te[te >= 0].tolist()})
        assert sum(len(f["test_idx"]) for f in foldsB) == len(sub), \
            "Track B fold remap lost rows"
        tmB = train_mean_oof(yB, foldsB)
        if CV_ONLY:
            paretoB = pd.read_csv(RESULTS / "pysr_pareto_v2_B.csv").to_dict("records")
            rtB = prev_runtime("B")
        else:
            paretoB, rtB = search("B", XB, yB)
        candsB = cross_fold("B", paretoB, XB, yB, foldsB, COLS_B, tmB)
        best12 = next((c for c in candsB if c["complexity"] <= 12), None)
        entry = {
            "track": "B", "features": COLS_B, "n_rows": int(len(yB)),
            "runtime_s": rtB, "n_pareto": len(paretoB), "pareto": paretoB,
            "candidates": candsB, "best": candsB[0] if candsB else None,
            "best_le12": best12, "best_le14": candsB[0] if candsB else None,
            "baseline_train_mean": oof_metrics(yB, tmB),
            "subset_index": sub.tolist(),
        }

        # ---- fallback composite: Track B where the anchor exists, else Track A
        if candsB and out["tracks"].get("A", {}).get("candidates"):
            a_cand = out["tracks"]["A"]["candidates"][0]
            sv = sp.sympify(a_cand["sympy"])
            av, aidx = var_symbols(sv)
            yhatA, _, _ = evaluate_form(a_cand["sympy"], av, aidx, XA, yA, folds)
            # out-of-group prediction of the Track-B winner on the subset
            sb = sp.sympify(candsB[0]["sympy"])
            bv, bidx = var_symbols(sb)
            yhatB_sub, _, _ = evaluate_form(candsB[0]["sympy"], bv, bidx,
                                            XB, yB, foldsB)
            comp = np.array(yhatA, dtype=float)          # default: Track A model
            comp[sub] = yhatB_sub                        # override where anchor exists
            entry["fallback_composite"] = {
                "description": "Track B formula where kappa_L(300 K) exists, "
                               "Track A formula otherwise",
                "track_A_form": a_cand["equation"],
                "track_B_form": candsB[0]["equation"],
                "oof": oof_metrics(y, comp),
                "n_from_B": int(len(sub)),
                "n_from_A": int(len(y) - len(sub)),
            }
            base_all = oof_metrics(y, tmA)
            entry["fallback_composite"]["oof"]["gain_pct_vs_train_mean"] = float(
                100 * (base_all["MAE"] - entry["fallback_composite"]["oof"]["MAE"])
                / base_all["MAE"])
            np.save(RESULTS / "oof_v2_fallback.npy", comp)
            np.save(RESULTS / "oof_v2_B_subset.npy",
                    np.array(candsB[0]["_yhat"]))
        out["tracks"]["B"] = entry
        if candsB:
            print(f"  B best: {candsB[0]['equation']} MAE={candsB[0]['oof']['MAE']:.4f} "
                  f"gain={candsB[0]['oof']['gain_pct_vs_train_mean']:+.1f}%", flush=True)
    except Exception as e:
        out["errors"]["B"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()

    # ---------------- verdict ----------------
    def clean(c):
        return bool(c["sanity"]["pass"]
                    and c["stability"]["folds_with_positive_R2"] >= 4
                    and c["oof"].get("coverage", 0.0) >= 0.99)

    clears = []
    for t in ["A", "B"]:
        e = out["tracks"].get(t)
        if not e or not e.get("candidates"):
            continue
        for key in ["best_le12", "best_le14"]:
            c = e.get(key)
            if c and clean(c) and c["oof"]["gain_pct_vs_train_mean"] >= 15.0:
                clears.append({"track": t, "complexity": c["complexity"],
                               "gain": c["oof"]["gain_pct_vs_train_mean"]})
    fb = out["tracks"].get("B", {}).get("fallback_composite", {}).get("oof")
    if fb and np.isfinite(fb.get("gain_pct_vs_train_mean", np.nan)) \
            and fb["gain_pct_vs_train_mean"] >= 15.0:
        clears.append({"track": "B-composite", "complexity": None,
                       "gain": fb["gain_pct_vs_train_mean"]})
    out["verdict"] = {
        "status": ("GREEN_LIGHT_FOR_HOLDOUT" if clears
                   else "READY_FOR_FINAL_HOLDOUT_AUDIT"),
        "clears_15pct": clears,
        "rule": ">=15% out-of-group MAE gain over train_mean with clean bounds "
                "and >=4/5 positive folds",
    }
    strip_preds(out)
    (RESULTS / "pysr_results_v2.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out["verdict"], indent=2))
    print("errors:", json.dumps(out.get("errors", {})))


if __name__ == "__main__":
    main()
