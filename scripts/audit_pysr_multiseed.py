"""POST-AUDIT Task 2: 3-seed PySR stability check on the DECOUPLED Track B data.

Multithreaded PySR under a wall-clock timeout is stochastic across runs and
machines, so the single Phase-3B run is not evidence of a stable structure.
This script re-searches the *decoupled* Track B problem (raw measured 290-315 K
anchor instead of the OLS-derived one) with three seeds and reports how much the
discovered law moves.

Dev only.  The archived holdout is NEVER touched here - it is spent and this
script does not read it.

Output: results/post_audit_multiseed.json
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.features_alpha import build_features  # noqa: E402
from src.run_pysr_alpha import build_v2_features, COLS_A  # noqa: E402
from src.sr_utils import parametrize, make_evaluator, refit_constants  # noqa: E402
from audit_raw_300k_coupling import parse_array, canonical_id, subset_folds  # noqa: E402

RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
SEEDS = [42, 43, 44]
TIMEOUT_S = 300
PARAMS = dict(
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["sqrt", "square", "log", "exp"],
    maxsize=12,
    niterations=600,
    populations=20,
    population_size=36,
    parsimony=0.002,
    parallelism="multithreading",
    procs=0,
    timeout_in_seconds=TIMEOUT_S,
    model_selection="best",
    verbosity=0,
    progress=False,
    temp_equation_file=False,
    delete_tempfiles=True,
)
COLS = COLS_A + ["log10_k300"]


def metrics(y, p):
    m = np.isfinite(p)
    if m.sum() < 5:
        return {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan"),
                "n": int(m.sum())}
    yy, pp = y[m], p[m]
    ssr = float(((yy - pp) ** 2).sum())
    sst = float(((yy - yy.mean()) ** 2).sum())
    return {"MAE": float(np.abs(yy - pp).mean()),
            "RMSE": float(np.sqrt(ssr / len(yy))),
            "R2": float(1 - ssr / sst) if sst > 0 else float("nan"),
            "n": int(m.sum())}


def extract_raw_anchor():
    """Per-composition median of the nearest directly measured point to 300 K."""
    cols = ["SID", "composition", "prop_y", "unit_x", "unit_y", "x", "y"]
    crv = pd.read_csv(RAW / "ThermoelectricMaterials_curves.csv.gz",
                      compression="gzip", encoding="utf-8-sig", usecols=cols,
                      dtype={"x": "string", "y": "string",
                             "composition": "string"})
    lat = crv[crv["prop_y"].astype("string").str.strip()
              == "Lattice thermal conductivity"]
    lat = lat[lat["unit_y"].astype("string").str.strip() == "W*m^(-1)*K^(-1)"]
    ux = lat["unit_x"].astype("string").str.strip()
    kev = ux.isin(["K", "k", "Kelvin"])
    cev = ux.isin(["°C", "C", "degC", "\u00b0C", "oC"])
    lat = lat[kev | cev]
    off = np.where(kev[kev | cev].values, 0.0, 273.15)
    recs = []
    for comp, xs, ys, of in zip(lat["composition"].values, lat["x"].values,
                                lat["y"].values, off):
        T = parse_array(xs)
        K = parse_array(ys)
        if T is None or K is None or len(T) != len(K):
            continue
        cid = canonical_id(comp)
        if cid is None:
            continue
        T = T + of
        ok = np.isfinite(T) & np.isfinite(K) & (K > 0)
        T, K = T[ok], K[ok]
        m = (T >= 290.0) & (T <= 315.0)
        if not m.any():
            continue
        j = int(np.argmin(np.abs(T[m] - 300.0)))
        recs.append({"canonical_id": cid, "kappa_raw_300": float(K[m][j])})
    df = pd.DataFrame.from_records(recs)
    return df.groupby("canonical_id", as_index=False).agg(
        kappa_raw_300=("kappa_raw_300", "median"))


def main():
    dev = pd.read_parquet(ROOT / "data" / "dev_starrydata_alpha.parquet")
    folds_full = json.loads((ROOT / "data" / "splits.json").read_text())["folds"]
    anchors = extract_raw_anchor()
    dev = dev.merge(anchors, on="canonical_id", how="left")
    mask = dev["kappa_raw_300"].notna().to_numpy()

    V = build_v2_features(build_features(dev))
    V = V.loc[mask].copy()
    V["log10_k300"] = np.log10(dev.loc[mask, "kappa_raw_300"].to_numpy())
    X = V[COLS].to_numpy(float)
    y = dev.loc[mask, "alpha"].to_numpy(float)
    folds = subset_folds(folds_full, mask)
    assert sum(len(f["test_idx"]) for f in folds) == int(mask.sum())

    tm = np.full(len(y), np.nan)
    for f in folds:
        tm[np.array(f["test_idx"])] = y[np.array(f["train_idx"])].mean()
    base_mae = metrics(y, tm)["MAE"]

    print(f"decoupled dev rows={len(y)}  features={len(COLS)}  "
          f"train_mean MAE={base_mae:.4f}", flush=True)

    from pysr import PySRRegressor

    runs = []
    for seed in SEEDS:
        t0 = time.time()
        kw = dict(PARAMS, random_state=seed)
        model = PySRRegressor(**kw)
        model.fit(X, y)
        rt = time.time() - t0
        eqs = model.equations_.copy()
        cand = []
        for i in range(len(eqs)):
            row = eqs.iloc[i]
            if int(row["complexity"]) > 12 or int(row["complexity"]) < 3:
                continue
            try:
                sxs = str(model.sympy(i))
            except Exception:
                sxs = str(row.get("sympy_format", row.get("equation")))
            cand.append({"complexity": int(row["complexity"]),
                         "loss": float(row["loss"]), "sympy": sxs})
        cand.sort(key=lambda c: c["loss"])

        entry = {"seed": seed, "runtime_s": round(rt, 1),
                 "n_pareto": int(len(eqs)),
                 "n_candidates_le12": int(len(cand))}
        if not cand:
            entry["error"] = "no candidate with 3 <= complexity <= 12"
            runs.append(entry)
            print(f"  seed {seed}: no candidate", flush=True)
            continue

        sx = sp.sympify(cand[0]["sympy"])
        vs = sorted([s for s in sx.free_symbols if s.name.startswith("x")],
                    key=lambda s: int(s.name[1:]))
        idx = [int(s.name[1:]) for s in vs]
        pexpr, params, x0 = parametrize(sx)
        yhat = np.full(len(y), np.nan)
        per_fold = []
        thetas = []
        for f in folds:
            tr, te = np.array(f["train_idx"]), np.array(f["test_idx"])
            th = refit_constants(pexpr, vs, X[tr][:, idx], y[tr], x0=x0,
                                 n_starts=8, seed=seed)
            with np.errstate(all="ignore"):
                pred = np.asarray(make_evaluator(pexpr, vs)(X[te][:, idx], th),
                                  dtype=float)
            yhat[te] = pred
            per_fold.append({"fold": f["fold"], **metrics(y[te], pred)})
            thetas.append([float(v) for v in np.atleast_1d(th)])

        oof = metrics(y, yhat)
        coverage = float(np.isfinite(yhat).mean())
        assert coverage >= 0.99, f"seed {seed} coverage {coverage:.3f} < 0.99"
        oof["coverage"] = coverage
        oof["gain_pct_vs_train_mean"] = float(100 * (base_mae - oof["MAE"]) / base_mae)

        entry.update({
            "formula": cand[0]["sympy"],
            "pysr_complexity": cand[0]["complexity"],
            "n_free_constants": int(len(params)),
            "features_used": [COLS[i] for i in idx],
            "discovery_loss_in_sample": cand[0]["loss"],
            "oof": oof,
            "per_fold_MAE": [round(p["MAE"], 4) for p in per_fold],
            "thetas_per_fold": thetas,
        })
        runs.append(entry)
        print(f"  seed {seed}: cx={entry['pysr_complexity']} "
              f"MAE={oof['MAE']:.4f} R2={oof['R2']:+.4f} "
              f"gain={oof['gain_pct_vs_train_mean']:+.1f}% "
              f"({rt:.0f}s)  {entry['formula'][:80]}", flush=True)

    ok = [r for r in runs if "oof" in r]
    summary = {}
    if ok:
        maes = [r["oof"]["MAE"] for r in ok]
        gains = [r["oof"]["gain_pct_vs_train_mean"] for r in ok]
        sets = [set(r["features_used"]) for r in ok]
        inter = set.intersection(*sets)
        union = set.union(*sets)
        summary = {
            "n_seeds_completed": len(ok),
            "MAE_values": [round(v, 4) for v in maes],
            "MAE_mean": float(np.mean(maes)), "MAE_std": float(np.std(maes)),
            "MAE_range": [float(min(maes)), float(max(maes))],
            "gain_pct_values": [round(v, 2) for v in gains],
            "gain_pct_range": [float(min(gains)), float(max(gains))],
            "variables_in_all_seeds": sorted(inter),
            "variables_in_any_seed": sorted(union),
            "structural_agreement": "identical formula across seeds"
                                    if len({r["formula"] for r in ok}) == 1
                                    else "different algebraic structures across seeds",
            "note": "Multithreaded PySR search is stochastic across seeds/machines; "
                    "constant refitting, holdout scoring and figure replay are "
                    "deterministic. These formulas are dev-only and have never been "
                    "evaluated on the archived holdout.",
        }

    out = {
        "task": "3-seed PySR stability on decoupled Track B-Raw dev data",
        "params": {k: v for k, v in PARAMS.items() if k != "verbosity"},
        "seeds": SEEDS,
        "dataset": {"n_rows": int(len(y)), "features": COLS,
                    "target": "alpha (original 300-700 K OLS)",
                    "anchor": "raw measured kappa_L nearest 300 K in [290,315] K",
                    "train_mean_MAE": base_mae},
        "runs": runs,
        "summary": summary,
        "holdout_status": "NOT EVALUATED - archived holdout is spent",
    }
    (RESULTS / "post_audit_multiseed.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
