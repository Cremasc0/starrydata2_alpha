"""POST-AUDIT Task 1: decouple kappa_L(300 K) from the OLS fit.

Background
----------
Phase 1 derived `kappa_L_300K` by evaluating the 300-700 K OLS line at T = 300 K:

    kappa_ols_300 = exp(intercept + slope * ln(300))

so the Track B feature and the target `alpha = -slope` share regression noise and
are algebraically coupled through the same fit.  This script re-extracts a
*directly measured, unfitted* anchor and re-tests the Track B lift.

Check A  raw nearest measured point inside [290, 315] K, target = original alpha
Check B  raw nearest measured point inside [290, 315] K, target = alpha refitted
         on a disjoint window 350-700 K (zero shared data points)

Everything runs on the FROZEN dev splits (data/splits.json).  The archived
holdout is only ever *scored post hoc* with already-frozen models and the result
is labelled as such.  Nothing is re-selected on it.

Output: results/post_audit_raw_300k.json   (repo-relative paths only)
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
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
from pymatgen.core import Composition, Element

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features_alpha import build_features  # noqa: E402
from src.run_pysr_alpha import build_v2_features, COLS_A  # noqa: E402
from src.sr_utils import parametrize, make_evaluator, refit_constants  # noqa: E402

RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
SEED = 42
LGB_PARAMS = dict(n_estimators=120, learning_rate=0.04, num_leaves=15,
                  min_child_samples=15, n_jobs=6, random_state=SEED,
                  verbose=-1, deterministic=True, force_col_wise=True)

ANCHOR_LO, ANCHOR_HI = 290.0, 315.0
DISJ_LO, DISJ_HI = 350.0, 700.0


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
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


def parse_array(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    s = str(s).strip()
    if not s or s in ("[]", "nan", "-"):
        return None
    try:
        arr = json.loads(s)
    except Exception:
        arr = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    try:
        out = np.asarray([float(v) for v in arr], dtype=float)
    except Exception:
        return None
    return out if np.all(np.isfinite(out)) else None


def canonical_id(comp):
    """Exactly the Phase 1 canonicalisation (alphabetical, 4-dp fractions)."""
    c = str(comp).strip()
    if not c or "+" in c:
        return None
    try:
        compo = Composition(c)
    except Exception:
        return None
    frac = {}
    for el, f in compo.fractional_composition.items():
        sym = getattr(el, "symbol", str(el))
        if not Element.is_valid_symbol(sym):
            return None
        f = float(f)
        if f > 0 and np.isfinite(f):
            frac[str(Element(sym))] = frac.get(str(Element(sym)), 0.0) + f
    if not frac:
        return None
    tot = sum(frac.values())
    frac = {k: v / tot for k, v in frac.items()}
    return "|".join(f"{el}{f:.4f}" for el, f in sorted(frac.items()))


def ols_fit(T, K):
    lx, ly = np.log(T), np.log(K)
    n = len(T)
    den = n * (lx * lx).sum() - lx.sum() ** 2
    if den <= 0:
        return None
    slope = (n * (lx * ly).sum() - lx.sum() * ly.sum()) / den
    inter = (ly.sum() - slope * lx.sum()) / n
    pred = inter + slope * lx
    ssr = float(((ly - pred) ** 2).sum())
    sst = float(((ly - ly.mean()) ** 2).sum())
    r2 = 1 - ssr / sst if sst > 0 else -np.inf
    return -slope, r2, inter, slope


def subset_folds(folds, mask):
    """Remap frozen full-dev fold indices onto a boolean subset."""
    pos = np.full(len(mask), -1, dtype=int)
    pos[np.where(mask)[0]] = np.arange(int(mask.sum()))
    out = []
    for f in folds:
        tr = pos[np.asarray(f["train_idx"], dtype=int)]
        te = pos[np.asarray(f["test_idx"], dtype=int)]
        out.append({"fold": f["fold"],
                    "train_idx": tr[tr >= 0].tolist(),
                    "test_idx": te[te >= 0].tolist()})
    return out


def run_models(X_all, y, folds, cols, label):
    """train_mean / Ridge / LightGBM out-of-group on the frozen splits."""
    X = X_all[cols].to_numpy(float)
    n = len(y)
    oof = {k: np.full(n, np.nan) for k in ["train_mean", "ridge", "lgb"]}
    for f in folds:
        tr, te = np.array(f["train_idx"]), np.array(f["test_idx"])
        if len(tr) < 10 or len(te) < 3:
            continue
        oof["train_mean"][te] = y[tr].mean()
        r = Pipeline([("i", SimpleImputer(strategy="median")),
                      ("s", StandardScaler()),
                      ("m", Ridge(alpha=1.0, random_state=SEED))])
        r.fit(X[tr], y[tr])
        oof["ridge"][te] = r.predict(X[te])
        g = lgb.LGBMRegressor(**LGB_PARAMS)
        g.fit(X[tr], y[tr])
        oof["lgb"][te] = g.predict(X[te])
    res = {}
    base = None
    for k in ["train_mean", "ridge", "lgb"]:
        res[k] = metrics(y, oof[k])
        res[k]["coverage"] = float(np.isfinite(oof[k]).mean())
    base = res["train_mean"]["MAE"]
    for k in res:
        res[k]["gain_pct_vs_train_mean"] = float(
            100 * (base - res[k]["MAE"]) / base)
    res["_label"] = label
    res["_cols"] = list(cols)
    return res, oof["lgb"]


def symbolics(sel_sympy, feats, V, y, folds, kappa_col_values, label):
    """Frozen-constant evaluation + per-fold constant refit on a new anchor."""
    Vx = V.copy()
    Vx["log10_k300"] = kappa_col_values
    X = Vx[feats].to_numpy(float)
    sx = sp.sympify(sel_sympy)
    vs = sorted([s for s in sx.free_symbols if s.name.startswith("x")],
                key=lambda s: int(s.name[1:]))
    ev = make_evaluator(sx, vs)
    with np.errstate(all="ignore"):
        frozen_pred = np.asarray(ev(X, []), dtype=float)

    pexpr, params, x0 = parametrize(sx)
    refit_pred = np.full(len(y), np.nan)
    thetas = []
    for f in folds:
        tr, te = np.array(f["train_idx"]), np.array(f["test_idx"])
        if len(tr) < 10 or len(te) < 3:
            continue
        pe = make_evaluator(pexpr, vs)
        th = refit_constants(pexpr, vs, X[tr], y[tr], x0=x0, n_starts=8, seed=SEED)
        with np.errstate(all="ignore"):
            refit_pred[te] = np.asarray(pe(X[te], th), dtype=float)
        thetas.append([float(v) for v in np.atleast_1d(th)])

    out = {}
    for name, pred in [("frozen_constants", frozen_pred),
                       ("fold_refit_constants", refit_pred)]:
        d = metrics(y, pred)
        d["coverage"] = float(np.isfinite(pred).mean())
        d["_label"] = label
        out[name] = d
    # gain over the train-mean baseline of the same folds/rows
    tm = np.full(len(y), np.nan)
    for f in folds:
        tr, te = np.array(f["train_idx"]), np.array(f["test_idx"])
        tm[te] = y[tr].mean()
    base = metrics(y, tm)["MAE"]
    for name in out:
        out[name]["gain_pct_vs_train_mean"] = float(
            100 * (base - out[name]["MAE"]) / base) if np.isfinite(
            out[name]["MAE"]) else float("nan")
    return out, thetas


# --------------------------------------------------------------------------
def main():
    out = {"meta": {
        "description": "Post-audit sensitivity: decoupling kappa_L(300 K) from the "
                       "300-700 K OLS fit. Dev-only CV + post-hoc archived-holdout "
                       "scoring. NOT a fresh blind holdout.",
        "anchor_window_K": [ANCHOR_LO, ANCHOR_HI],
        "disjoint_target_window_K": [DISJ_LO, DISJ_HI],
        "seed": SEED,
    }}

    # ---------------- load frozen artefacts ----------------
    dev = pd.read_parquet(ROOT / "data" / "dev_starrydata_alpha.parquet")
    hold = pd.read_parquet(ROOT / "data" / "locked_holdout.parquet")
    folds = json.loads((ROOT / "data" / "splits.json").read_text())["folds"]
    ff = json.loads((RESULTS / "final_formulas_v2.json").read_text())
    sel = ff["selected"]
    fallback = ff["fallback"]
    arch = json.loads((RESULTS / "holdout_report.json").read_text())[-1]

    # ---------------- re-extract raw anchors from the snapshot ----------------
    crv = pd.read_csv(RAW / "ThermoelectricMaterials_curves.csv.gz",
                      compression="gzip", encoding="utf-8-sig",
                      usecols=["SID", "sample_id", "composition", "prop_y",
                               "unit_x", "unit_y", "x", "y"],
                      dtype={"x": "string", "y": "string",
                             "composition": "string"})
    lat = crv[crv["prop_y"].astype("string").str.strip()
              == "Lattice thermal conductivity"].copy()
    lat = lat[lat["unit_y"].astype("string").str.strip() == "W*m^(-1)*K^(-1)"]
    ux = lat["unit_x"].astype("string").str.strip()
    kev = ux.isin(["K", "k", "Kelvin"])
    cev = ux.isin(["°C", "C", "degC", "\u00b0C", "oC"])
    lat = lat[kev | cev].copy()
    lat["off"] = np.where(kev[kev | cev].values, 0.0, 273.15)
    out["raw_300k_extraction"] = {"n_lattice_kappa_curves": int(len(lat))}

    recs = []
    n_anchor = n_disj = 0
    for sid, comp, xs, ys, off in zip(lat["SID"].values, lat["composition"].values,
                                      lat["x"].values, lat["y"].values,
                                      lat["off"].values):
        T = parse_array(xs)
        K = parse_array(ys)
        if T is None or K is None or len(T) != len(K):
            continue
        cid = canonical_id(comp)
        if cid is None:
            continue
        T = T + off
        ok = np.isfinite(T) & np.isfinite(K) & (K > 0)
        T, K = T[ok], K[ok]

        # Check A: nearest directly measured point to 300 K inside the window
        m = (T >= ANCHOR_LO) & (T <= ANCHOR_HI)
        k_raw = np.nan
        t_raw = np.nan
        if m.any():
            j = np.argmin(np.abs(T[m] - 300.0))
            k_raw = float(K[m][j])
            t_raw = float(T[m][j])
            n_anchor += 1

        # Check B: disjoint high-T fit, no point shared with the anchor window
        m2 = (T >= DISJ_LO) & (T <= DISJ_HI)
        a_disj = np.nan
        if m.shape == m2.shape and m2.sum() >= 4:
            T2, K2 = T[m2], K[m2]
            if (T2.max() - T2.min()) >= 150:
                fit = ols_fit(T2, K2)
                if fit is not None:
                    a, r2, _i, _s = fit
                    if np.isfinite(a) and 0.0 <= a <= 2.5 and r2 >= 0.95:
                        a_disj = float(a)
                        n_disj += 1
        recs.append({"canonical_id": cid, "SID": int(sid),
                     "kappa_raw_300": k_raw, "T_raw_300": t_raw,
                     "alpha_disjoint": a_disj})

    raw = pd.DataFrame.from_records(recs)
    out["raw_300k_extraction"].update({
        "n_curves_with_anchor_290_315": int(n_anchor),
        "n_curves_with_disjoint_fit": int(n_disj),
        "n_unique_compositions_with_anchor": int(raw.loc[
            raw["kappa_raw_300"].notna(), "canonical_id"].nunique()),
    })

    # per-composition median aggregation (mirrors Phase 1)
    agg = raw.groupby("canonical_id", as_index=False).agg(
        kappa_raw_300=("kappa_raw_300", "median"),
        T_raw_300=("T_raw_300", "median"),
        alpha_disjoint=("alpha_disjoint", "median"),
        n_curves_anchor=("kappa_raw_300", "count"),
        n_curves_disjoint=("alpha_disjoint", "count"))

    # ---------------- merge onto dev / holdout ----------------
    dev = dev.merge(agg, on="canonical_id", how="left")
    hold = hold.merge(agg, on="canonical_id", how="left")
    dev["log10_kappa_raw_300"] = np.log10(dev["kappa_raw_300"])
    dev["log10_kappa_ols_300"] = np.log10(dev["kappa_L_300K"])
    hold["log10_kappa_raw_300"] = np.log10(hold["kappa_raw_300"])
    hold["log10_kappa_ols_300"] = np.log10(hold["kappa_L_300K"])

    covA_dev = dev["kappa_raw_300"].notna()
    covA_hold = hold["kappa_raw_300"].notna()
    both = dev["log10_kappa_raw_300"].notna() & dev["log10_kappa_ols_300"].notna()
    pr = pearsonr(dev.loc[both, "log10_kappa_raw_300"],
                  dev.loc[both, "log10_kappa_ols_300"])
    sr = spearmanr(dev.loc[both, "log10_kappa_raw_300"],
                   dev.loc[both, "log10_kappa_ols_300"])
    mae_ll = float(np.abs(dev.loc[both, "log10_kappa_raw_300"]
                          - dev.loc[both, "log10_kappa_ols_300"]).mean())

    out["raw_300k_extraction"].update({
        "coverage_dev_pct": float(100 * covA_dev.mean()),
        "coverage_holdout_pct": float(100 * covA_hold.mean()),
        "n_dev_rows": int(len(dev)), "n_dev_rows_covered": int(covA_dev.sum()),
        "n_holdout_rows": int(len(hold)),
        "n_holdout_rows_covered": int(covA_hold.sum()),
        "ols_vs_raw": {
            "pearson_r_log10": float(pr[0]), "pearson_p": float(pr[1]),
            "spearman_rho": float(sr[0]), "spearman_p": float(sr[1]),
            "MAE_log10_dex": mae_ll,
            "median_abs_delta_pct": float(np.median(np.abs(
                10 ** (dev.loc[both, "log10_kappa_raw_300"]
                     - dev.loc[both, "log10_kappa_ols_300"]) - 1)) * 100),
        },
        "T_anchor_offset_stats": {
            "median_abs_T_minus_300_K": float(np.median(np.abs(
                dev.loc[covA_dev, "T_raw_300"] - 300.0))),
            "p95_abs_T_minus_300_K": float(np.percentile(np.abs(
                dev.loc[covA_dev, "T_raw_300"] - 300.0), 95)),
        },
    })

    # ---------------- feature frames ----------------
    Vd = build_v2_features(build_features(dev))
    Vh = build_v2_features(build_features(hold))
    yd = dev["alpha"].to_numpy(float)
    yh = hold["alpha"].to_numpy(float)

    feats = sel["features"]          # Tm_kK, dchi, gamma_M, log10_k300
    cols_ols = COLS_A + ["log10_k300"]

    # =============================== CHECK A ===============================
    mask = covA_dev.to_numpy()
    fA = subset_folds(folds, mask)
    assert sum(len(f["test_idx"]) for f in fA) == int(mask.sum())
    yA = yd[mask]
    VA = Vd.loc[mask].copy()
    V_ols = VA.copy()
    V_ols["log10_k300"] = dev.loc[mask, "log10_kappa_ols_300"].to_numpy()
    V_raw = VA.copy()
    V_raw["log10_k300"] = dev.loc[mask, "log10_kappa_raw_300"].to_numpy()

    resA_A, _ = run_models(V_ols, yA, fA, COLS_A, "Track A (composition only)")
    resA_ols, _ = run_models(V_ols, yA, fA, cols_ols, "Track B (OLS-derived 300 K)")
    resA_raw, _ = run_models(V_raw, yA, fA, cols_ols, "Track B (raw measured 290-315 K)")
    symA_raw, _ = symbolics(sel["sympy"], feats, V_raw, yA, fA,
                            V_raw["log10_k300"].to_numpy(),
                            "frozen Track B formula on raw 300 K")

    out["check_A"] = {
        "target": "alpha (original 300-700 K OLS fit)",
        "n_rows": int(mask.sum()),
        "folds": len(fA),
        "track_A": resA_A, "track_B_ols": resA_ols, "track_B_raw": resA_raw,
        "symbolic_on_raw": symA_raw,
        "lift_over_track_A": {
            "ols_pct_points": float(resA_ols["lgb"]["gain_pct_vs_train_mean"]
                                    - resA_A["lgb"]["gain_pct_vs_train_mean"]),
            "raw_pct_points": float(resA_raw["lgb"]["gain_pct_vs_train_mean"]
                                    - resA_A["lgb"]["gain_pct_vs_train_mean"]),
        },
    }

    # =============================== CHECK B ===============================
    maskB = (dev["kappa_raw_300"].notna() & dev["alpha_disjoint"].notna()).to_numpy()
    fB = subset_folds(folds, maskB)
    assert sum(len(f["test_idx"]) for f in fB) == int(maskB.sum())
    yB = dev.loc[maskB, "alpha_disjoint"].to_numpy(float)
    VB = Vd.loc[maskB].copy()
    VB_ols = VB.copy()
    VB_ols["log10_k300"] = dev.loc[maskB, "log10_kappa_ols_300"].to_numpy()
    VB_raw = VB.copy()
    VB_raw["log10_k300"] = dev.loc[maskB, "log10_kappa_raw_300"].to_numpy()

    resB_A, _ = run_models(VB_raw, yB, fB, COLS_A, "Track A (composition only)")
    resB_ols, _ = run_models(VB_ols, yB, fB, cols_ols, "Track B (OLS-derived) ")
    resB_raw, _ = run_models(VB_raw, yB, fB, cols_ols, "Track B (raw 290-315 K)")
    symB_raw, _ = symbolics(sel["sympy"], feats, VB_raw, yB, fB,
                            VB_raw["log10_k300"].to_numpy(),
                            "frozen Track B formula on raw 300 K")

    out["check_B"] = {
        "target": "alpha refitted on the DISJOINT window 350-700 K "
                  "(zero shared points with the 290-315 K anchor)",
        "n_rows": int(maskB.sum()),
        "folds": len(fB),
        "target_stats": {"mean": float(yB.mean()), "std": float(yB.std()),
                         "min": float(yB.min()), "max": float(yB.max())},
        "corr_with_original_alpha": float(np.corrcoef(
            yB, dev.loc[maskB, "alpha"].to_numpy(float))[0, 1]),
        "track_A": resB_A, "track_B_ols": resB_ols, "track_B_raw": resB_raw,
        "symbolic_on_raw": symB_raw,
        "lift_over_track_A": {
            "ols_pct_points": float(resB_ols["lgb"]["gain_pct_vs_train_mean"]
                                    - resB_A["lgb"]["gain_pct_vs_train_mean"]),
            "raw_pct_points": float(resB_raw["lgb"]["gain_pct_vs_train_mean"]
                                    - resB_A["lgb"]["gain_pct_vs_train_mean"]),
        },
    }

    # ==================== POST-HOC: archived holdout ====================
    # (labelled post hoc; the holdout is spent and is NOT used for selection)
    mh = covA_hold.to_numpy()
    Vh_raw = Vh.copy()
    Vh_raw["log10_k300"] = hold["log10_kappa_raw_300"].to_numpy()

    # frozen symbolic on raw anchor, Track A fallback where the raw anchor is missing
    pred_sym = np.full(len(yh), np.nan)
    with np.errstate(all="ignore"):
        p_raw = np.asarray(make_evaluator(
            sp.sympify(sel["sympy"]),
            sorted([s for s in sp.sympify(sel["sympy"]).free_symbols
                    if s.name.startswith("x")], key=lambda s: int(s.name[1:]))
        )(Vh_raw[feats].to_numpy(float), []), dtype=float)
        p_fb = np.asarray(make_evaluator(
            sp.sympify(fallback["sympy"]),
            sorted([s for s in sp.sympify(fallback["sympy"]).free_symbols
                    if s.name.startswith("x")], key=lambda s: int(s.name[1:]))
        )(Vh[fallback["features"]].to_numpy(float), []), dtype=float)
    pred_sym = np.where(mh, p_raw, p_fb)
    pred_sym = np.nan_to_num(pred_sym, nan=float(np.median(yd)))

    # LightGBM trained on dev with the RAW anchor, with Track A fallback where
    # the raw anchor is missing (so missing-anchor rows do not route blindly
    # through trees trained on 0 NaNs).
    g = lgb.LGBMRegressor(**LGB_PARAMS)
    g.fit(V_raw[cols_ols].to_numpy(float), yA)
    g_fb = lgb.LGBMRegressor(**LGB_PARAMS)
    g_fb.fit(Vd[COLS_A].to_numpy(float), yd)
    pred_lgb = np.where(
        mh,
        g.predict(Vh_raw[cols_ols].to_numpy(float)),
        g_fb.predict(Vh[COLS_A].to_numpy(float)),
    )

    base = float(np.abs(yh - yd.mean()).mean())
    ph = {"note": "POST HOC on the archived (spent) holdout - not a fresh blind score. "
                  "Models trained on dev only, no selection on holdout.",
          "n_rows": int(len(yh)),
          "n_rows_with_raw_anchor": int(mh.sum()),
          "n_rows_from_track_A_fallback": int((~mh).sum())}
    for name, pred in [("symbolic_raw_anchor", pred_sym),
                       ("lightgbm_raw_anchor", pred_lgb)]:
        d = metrics(yh, pred)
        d["gain_pct_vs_train_mean"] = float(100 * (base - d["MAE"]) / base)
        ph[name] = d
    ph["archived_reference"] = {
        "symbolic_gain_pct": arch["scores"]["symbolic"]["gain_pct_vs_train_mean"],
        "lightgbm_gain_pct": arch["scores"]["lightgbm"]["gain_pct_vs_train_mean"],
        "symbolic_MAE": arch["scores"]["symbolic"]["MAE"],
        "lightgbm_MAE": arch["scores"]["lightgbm"]["MAE"],
    }
    ph["delta_vs_archived"] = {
        "symbolic_gain_pct_points": float(
            ph["symbolic_raw_anchor"]["gain_pct_vs_train_mean"]
            - arch["scores"]["symbolic"]["gain_pct_vs_train_mean"]),
        "lightgbm_gain_pct_points": float(
            ph["lightgbm_raw_anchor"]["gain_pct_vs_train_mean"]
            - arch["scores"]["lightgbm"]["gain_pct_vs_train_mean"]),
    }

    # same-rows comparison: only the holdout rows that DO have a raw anchor,
    # archived predictions (from the saved npz) vs the raw-anchor models
    npz_path = RESULTS / "holdout_predictions.npz"
    if npz_path.exists():
        z = np.load(npz_path, allow_pickle=True)
        arch_sym = z["symbolic"]
        arch_lgb = z["lightgbm"]
        m2 = mh
        ph["matched_subset_comparison"] = {
            "note": "Same 293 holdout rows (those with a raw 290-315 K anchor): "
                    "archived models vs raw-anchor models. Post hoc only.",
            "n_rows": int(m2.sum()),
            "archived_symbolic": metrics(yh[m2], arch_sym[m2]),
            "raw_anchor_symbolic": metrics(yh[m2], pred_sym[m2]),
            "archived_lightgbm": metrics(yh[m2], arch_lgb[m2]),
            "raw_anchor_lightgbm": metrics(yh[m2], pred_lgb[m2]),
        }
        ph["matched_subset_comparison"]["delta_MAE"] = {
            "symbolic": float(ph["matched_subset_comparison"]["raw_anchor_symbolic"]["MAE"]
                              - ph["matched_subset_comparison"]["archived_symbolic"]["MAE"]),
            "lightgbm": float(ph["matched_subset_comparison"]["raw_anchor_lightgbm"]["MAE"]
                              - ph["matched_subset_comparison"]["archived_lightgbm"]["MAE"]),
        }
        # CONTROL: same 1,554 training rows, same 293 scored rows, only the
        # anchor definition changes (OLS-derived vs raw measured). This isolates
        # "anchor definition" from "training-set size" in the LightGBM delta.
        g_ols_ctrl = lgb.LGBMRegressor(**LGB_PARAMS)
        g_ols_ctrl.fit(V_ols[cols_ols].to_numpy(float), yA)
        Vh_ols = Vh.copy()
        Vh_ols["log10_k300"] = hold["log10_kappa_ols_300"].to_numpy()
        pred_ctrl = g_ols_ctrl.predict(Vh_ols[cols_ols].to_numpy(float))
        ph["matched_subset_comparison"]["control_ols_anchor_same_training_rows"] = \
            metrics(yh[m2], pred_ctrl[m2])
        ph["matched_subset_comparison"]["delta_MAE"]["control_ols_vs_raw"] = float(
            ph["matched_subset_comparison"]["raw_anchor_lightgbm"]["MAE"]
            - ph["matched_subset_comparison"]["control_ols_anchor_same_training_rows"]["MAE"])
    out["post_hoc_holdout"] = ph

    # =============================== VERDICT ===============================
    lift_ols = out["check_A"]["lift_over_track_A"]["ols_pct_points"]
    lift_raw = out["check_A"]["lift_over_track_A"]["raw_pct_points"]
    ratio = float(lift_raw / lift_ols) if lift_ols > 0 else float("nan")
    lift_raw_B = out["check_B"]["lift_over_track_A"]["raw_pct_points"]

    if ratio >= 0.80 and lift_raw_B >= 5.0:
        verdict = "SIGNAL_SURVIVES_DECOUPLING"
    elif ratio >= 0.30 and lift_raw_B > 0.0:
        verdict = "PARTIAL_COUPLING_INFLATION"
    else:
        verdict = "COUPLING_ARTIFACT"

    out["verdict"] = {
        "status": verdict,
        "check_A_lift_ols_pct_points": lift_ols,
        "check_A_lift_raw_pct_points": lift_raw,
        "retained_fraction_of_lift": ratio,
        "check_B_lift_raw_pct_points": lift_raw_B,
        "rule": "SIGNAL_SURVIVES if raw lift >= 80% of OLS lift AND Check-B lift "
                ">= 5 pts; PARTIAL if >= 30% and Check-B lift > 0; else ARTIFACT",
    }

    (RESULTS / "post_audit_raw_300k.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")

    # ---- console summary ----
    print("=== RAW ANCHOR EXTRACTION ===")
    print(json.dumps(out["raw_300k_extraction"], indent=1)[:1400])
    for ck in ["check_A", "check_B"]:
        c = out[ck]
        print(f"\n=== {ck}  (n={c['n_rows']}, target: {c['target'][:60]}...) ===")
        for tag in ["track_A", "track_B_ols", "track_B_raw"]:
            r = c[tag]
            print(f"  {tag:12s} lgb MAE={r['lgb']['MAE']:.4f} "
                  f"gain={r['lgb']['gain_pct_vs_train_mean']:+.2f}% "
                  f"| ridge gain={r['ridge']['gain_pct_vs_train_mean']:+.2f}% "
                  f"| coverage={r['lgb']['coverage']:.3f}")
        for tag in ["frozen_constants", "fold_refit_constants"]:
            r = c["symbolic_on_raw"][tag]
            print(f"  symbolic {tag:22s} MAE={r['MAE']:.4f} "
                  f"gain={(r['gain_pct_vs_train_mean'] if 'gain_pct_vs_train_mean' in r else float('nan')):.2f}")
    print("\n=== POST-HOC HOLD OUT ===")
    print(json.dumps(out["post_hoc_holdout"]["delta_vs_archived"], indent=1))
    print("\n=== VERDICT ===")
    print(json.dumps(out["verdict"], indent=1))


if __name__ == "__main__":
    main()
