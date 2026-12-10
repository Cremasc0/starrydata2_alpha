"""Post-mortem statistics + publication figures for the frozen experiment.

READ-ONLY with respect to the science: this script never fits anything for
model selection. Two things are replayed *deterministically* so that per-row
predictions exist for plotting (the unseal run stored aggregate metrics only):

  * the Track B symbolic law, evaluated from the frozen constants; and
  * Ridge / LightGBM, re-instantiated with exactly the same hyper-parameters,
    seed and feature matrix as scripts/unseal_holdout.py.

Both replays are checked against results/holdout_report.json to < 1e-9 before
anything is plotted; if they disagreed the script aborts.

Outputs
  figures/01_alpha_distribution.png
  figures/02_holdout_parity.png
  figures/03_holdout_per_family.png
  results/postmortem_stats.json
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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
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

RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)
SEED = 42
LGB_PARAMS = dict(n_estimators=120, learning_rate=0.04, num_leaves=15,
                  min_child_samples=15, n_jobs=6, random_state=SEED,
                  verbose=-1, deterministic=True, force_col_wise=True)

C_SYM = "#1f4e79"
C_LGB = "#c0392b"
C_GREY = "#7f8c8d"
C_MED = "#b9770e"
C_UK = "#7b241c"

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "axes.grid": False,
})


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


def predict_formula(entry, V):
    X = V[entry["features"]].to_numpy(float)
    sx = sp.sympify(entry["sympy"])
    vs = sorted([s for s in sx.free_symbols if s.name.startswith("x")],
                key=lambda s: int(s.name[1:]))
    with np.errstate(all="ignore"):
        return np.asarray(make_evaluator(sx, vs)(X, []), dtype=float)


def main():
    rep = json.loads((RESULTS / "holdout_report.json").read_text())[-1]
    ff = json.loads((RESULTS / "final_formulas_v2.json").read_text())
    sel, fb = ff["selected"], ff["fallback"]

    dev = pd.read_parquet(ROOT / "data" / "dev_starrydata_alpha.parquet")
    hold = pd.read_parquet(ROOT / "data" / "locked_holdout.parquet")
    Xd, Xh = build_features(dev), build_features(hold)
    Vd, Vh = build_v2_features(Xd), build_v2_features(Xh)
    yd, yh = dev["alpha"].to_numpy(float), hold["alpha"].to_numpy(float)
    fam = hold["alloy_family"].astype(str).to_numpy()

    cols = sel["features"]
    # ---- symbolic (Track B + Track A fallback), frozen constants, no fitting
    pred_sym = predict_formula(sel, Vh)
    need_fb = Vh["log10_k300"].isna().to_numpy()
    pred_sym = np.where(need_fb, predict_formula(fb, Vh), pred_sym)
    pred_sym = np.nan_to_num(pred_sym, nan=float(np.median(yd)),
                             posinf=1e6, neginf=-1e6)

    # ---- deterministic replay of the two baselines (identical to the unseal run)
    ridge = Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler()),
                      ("m", Ridge(alpha=1.0, random_state=SEED))])
    ridge.fit(Vd[cols].to_numpy(float), yd)
    pred_ridge = ridge.predict(Vh[cols].to_numpy(float))

    gbm = lgb.LGBMRegressor(**LGB_PARAMS)
    gbm.fit(Vd[cols].to_numpy(float), yd)
    pred_lgb = gbm.predict(Vh[cols].to_numpy(float))

    pred_mean = np.full_like(yh, yd.mean())
    pred_one = np.ones_like(yh)

    # ---- fidelity gate: replays must reproduce the stored holdout report
    for name, pred in [("symbolic", pred_sym), ("ridge", pred_ridge),
                       ("lightgbm", pred_lgb)]:
        got = metrics(yh, pred)["MAE"]
        want = rep["scores"][name]["MAE"]
        d = abs(got - want)
        print(f"replay {name:9s} MAE={got:.12f} report={want:.12f} |d|={d:.2e}")
        assert d < 1e-9, f"{name} replay does not match the frozen report"

    models = {"const_alpha_1": pred_one, "dev_train_mean": pred_mean,
              "ridge": pred_ridge, "symbolic": pred_sym, "lightgbm": pred_lgb}
    scores = {k: metrics(yh, v) for k, v in models.items()}
    base = scores["dev_train_mean"]["MAE"]
    for v in scores.values():
        v["gain_pct_vs_train_mean"] = float(100 * (base - v["MAE"]) / base)

    # ---- per-family breakdown
    per_family = {}
    for f in sorted(set(fam)):
        m = fam == f
        per_family[f] = {"n": int(m.sum())}
        for k, pred in models.items():
            per_family[f][k] = metrics(yh[m], pred[m])
        per_family[f]["actual_mean"] = float(yh[m].mean())
        per_family[f]["actual_std"] = float(yh[m].std())
        per_family[f]["pred_symbolic_mean"] = float(pred_sym[m].mean())
        per_family[f]["pred_symbolic_std"] = float(pred_sym[m].std())
        per_family[f]["pred_symbolic_min"] = float(pred_sym[m].min())
        per_family[f]["pred_symbolic_max"] = float(pred_sym[m].max())
        per_family[f]["pred_lightgbm_mean"] = float(pred_lgb[m].mean())
        per_family[f]["pred_lightgbm_std"] = float(pred_lgb[m].std())
        per_family[f]["bias_symbolic"] = float(pred_sym[m].mean() - yh[m].mean())
        per_family[f]["bias_lightgbm"] = float(pred_lgb[m].mean() - yh[m].mean())

    fam_order = sorted(per_family, key=lambda f: -per_family[f]["symbolic"]["MAE"])

    # ---- fallback subset
    fb_stats = {
        "n_symbolic_trackB": int((~need_fb).sum()),
        "n_fallback_trackA": int(need_fb.sum()),
        "MAE_trackB_subset": float(np.abs(yh[~need_fb] - pred_sym[~need_fb]).mean()),
        "MAE_fallback_subset": (float(np.abs(yh[need_fb] - pred_sym[need_fb]).mean())
                                if need_fb.any() else None),
        "families_of_fallback_rows": {str(k): int(v) for k, v in
                                      pd.Series(fam[need_fb]).value_counts().items()},
        "actual_mean_fallback": float(yh[need_fb].mean()) if need_fb.any() else None,
        "pred_mean_fallback": float(pred_sym[need_fb].mean()) if need_fb.any() else None,
    }

    stats = {
        "n_holdout": int(len(yh)),
        "n_dev": int(len(yd)),
        "scores_holdout": scores,
        "per_family": per_family,
        "family_order_worst_symbolic": fam_order,
        "prediction_ranges": {
            "actual": {"min": float(yh.min()), "max": float(yh.max()),
                       "mean": float(yh.mean()), "std": float(yh.std())},
            "symbolic": {"min": float(pred_sym.min()), "max": float(pred_sym.max()),
                         "mean": float(pred_sym.mean()), "std": float(pred_sym.std())},
            "lightgbm": {"min": float(pred_lgb.min()), "max": float(pred_lgb.max()),
                         "mean": float(pred_lgb.mean()), "std": float(pred_lgb.std())},
        },
        "variance_compression_symbolic": float(pred_sym.std() / yh.std()),
        "variance_compression_lightgbm": float(pred_lgb.std() / yh.std()),
        "corr_pred_actual_symbolic": float(np.corrcoef(pred_sym, yh)[0, 1]),
        "corr_pred_actual_lightgbm": float(np.corrcoef(pred_lgb, yh)[0, 1]),
        "fallback": fb_stats,
        "dev_reference": {
            "symbolic_gain_pct": ff["selected"]["oof"]["gain_pct_vs_train_mean"],
            "symbolic_MAE": ff["selected"]["oof"]["MAE"],
            "symbolic_R2": ff["selected"]["oof"]["R2"],
        },
        "alpha_all_compositions": {
            "n": int(len(yd) + len(yh)),
            "median": float(np.median(np.concatenate([yd, yh]))),
            "mean": float(np.concatenate([yd, yh]).mean()),
            "frac_below_1": float((np.concatenate([yd, yh]) < 1.0).mean()),
            "frac_below_0.5": float((np.concatenate([yd, yh]) < 0.5).mean()),
        },
    }

    # ================= predictions saved for the record =================
    np.savez(RESULTS / "holdout_predictions.npz", actual=yh,
             symbolic=pred_sym, ridge=pred_ridge, lightgbm=pred_lgb,
             family=fam, used_fallback=need_fb)

    # ============================ FIGURE 1 ==============================
    alpha = np.concatenate([yd, yh])
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    ax.hist(alpha, bins=45, density=True, color="#a9cce3",
            edgecolor="white", linewidth=0.45, zorder=2)
    xs = np.linspace(alpha.min(), alpha.max(), 400)
    ax.plot(xs, gaussian_kde(alpha)(xs), color=C_SYM, lw=1.5, zorder=3,
            label="Gaussian KDE")
    med = float(np.median(alpha))
    kde = gaussian_kde(alpha)
    ymax = float(kde(xs).max()) * 1.30
    ax.set_ylim(0, ymax)
    ax.vlines(med, 0, ymax * 0.86, color=C_MED, lw=1.3, ls="-", zorder=4)
    ax.vlines(1.0, 0, ymax * 0.86, color=C_UK, lw=1.3, ls="--", zorder=4)
    ax.annotate(f"median α = {med:.2f}", xy=(med, kde(med)[0] * 1.04),
                xytext=(med - 0.64, ymax * 0.45), fontsize=8.2,
                color=C_MED, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color=C_MED, lw=0.8,
                                shrinkA=2, shrinkB=2))
    ax.annotate("classical Umklapp\nα = 1.0", xy=(1.0, kde(1.0)[0] * 1.02),
                xytext=(1.30, ymax * 0.40), fontsize=8.2,
                color=C_UK, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", color=C_UK, lw=0.8,
                                shrinkA=2, shrinkB=2))
    frac = float((alpha < 1.0).mean())
    ax.text(0.025, 0.975, f"n = {len(alpha):,} canonical compositions\n"
                          f"{frac*100:.0f}% lie below α = 1.0",
            transform=ax.transAxes, fontsize=8.2, va="top", ha="left")
    ax.set_xlabel(r"High-temperature decay exponent  $\alpha$   "
                  r"($\kappa_L \propto T^{-\alpha}$, 300–700 K)")
    ax.set_ylabel("Probability density")
    ax.set_title("Real lattices decay more slowly than classical Umklapp theory predicts")
    ax.set_xlim(0, max(2.2, alpha.max() + 0.1))
    ax.legend(frameon=False, loc="upper right", fontsize=8.2,
              bbox_to_anchor=(1.0, 0.90))
    fig.savefig(FIGS / "01_alpha_distribution.png")
    plt.close(fig)

    # ============================ FIGURE 2 ==============================
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.55), sharex=True, sharey=True)
    lim_lo = min(yh.min(), pred_sym.min(), pred_lgb.min()) - 0.05
    lim_hi = max(yh.max(), pred_sym.max(), pred_lgb.max()) + 0.05
    for ax, pred, name, col, m in [
            (axes[0], pred_sym, "PySR symbolic (10 ops)", C_SYM, scores["symbolic"]),
            (axes[1], pred_lgb, "LightGBM", C_LGB, scores["lightgbm"])]:
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="#444444", lw=1.0,
                ls="--", zorder=1)
        ax.scatter(yh[~need_fb], pred[~need_fb], s=11, alpha=0.55, color=col,
                   edgecolor="none", zorder=2)
        if name.startswith("PySR") and need_fb.any():
            ax.scatter(yh[need_fb], pred[need_fb], s=26, facecolor="none",
                       edgecolor="#e67e22", linewidth=0.9, zorder=3)
        ax.set_xlim(lim_lo, lim_hi)
        ax.set_ylim(lim_lo, lim_hi)
        ax.set_aspect("equal")
        ax.set_xlabel("Actual  $\\alpha$  (blind holdout)")
        ax.set_title(name)
        ax.text(0.04, 0.96,
                f"MAE  {m['MAE']:.3f}\nRMSE {m['RMSE']:.3f}\nR²   {m['R2']:+.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.4,
                family="DejaVu Sans Mono",
                bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#bbbbbb",
                          lw=0.6, alpha=0.9))
    axes[0].set_ylabel("Predicted  $\\alpha$")
    handles = [Line2D([], [], marker="o", ls="", color=C_SYM, ms=4,
                      label="Track B (300 K anchor)"),
               Line2D([], [], marker="o", ls="", mfc="none", mec="#e67e22",
                      ms=5, label="Track A fallback (no anchor)")]
    axes[0].legend(handles=handles, frameon=False, fontsize=7.6, loc="lower right")
    fig.suptitle("Blind holdout: 394 compositions from 3 unseen chemical families",
                 fontsize=10.5, y=1.02)
    fig.savefig(FIGS / "02_holdout_parity.png")
    plt.close(fig)

    # ============================ FIGURE 3 ==============================
    series = [("const_alpha_1", "α ≡ 1.0 (classical)", C_GREY, "//"),
              ("symbolic", "PySR symbolic", C_SYM, ""),
              ("lightgbm", "LightGBM", C_LGB, "")]
    fig, ax = plt.subplots(figsize=(5.9, 3.0))
    n_f = len(fam_order)
    h = 0.8 / len(series)
    ypos = np.arange(n_f)
    for i, (key, label, col, hatch) in enumerate(series):
        vals = [per_family[f][key]["MAE"] for f in fam_order]
        off = (i - (len(series) - 1) / 2) * h
        bars = ax.barh(ypos + off, vals, height=h * 0.92, color=col,
                       hatch=hatch, edgecolor="white", linewidth=0.6,
                       label=label, zorder=2)
        for b, v in zip(bars, vals):
            ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                    va="center", fontsize=7.4, color="#333333")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{f}\n(n = {per_family[f]['n']})" for f in fam_order])
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute error on α  (blind holdout)")
    ax.set_title("Where the symbolic law breaks: unseen telluride families")
    ax.set_xlim(0, max(per_family[f]["const_alpha_1"]["MAE"] for f in fam_order) * 1.22)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, -0.34))
    ax.grid(axis="x", color="#dddddd", lw=0.5, zorder=0)
    fig.savefig(FIGS / "03_holdout_per_family.png")
    plt.close(fig)

    (RESULTS / "postmortem_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")

    print("\n--- HOLD OUT ---")
    for k in ["const_alpha_1", "dev_train_mean", "ridge", "symbolic", "lightgbm"]:
        s = scores[k]
        print(f"  {k:15s} MAE={s['MAE']:.4f} RMSE={s['RMSE']:.4f} "
              f"R2={s['R2']:+.4f} gain={s['gain_pct_vs_train_mean']:+.2f}%")
    print("\n--- PER FAMILY (worst symbolic first) ---")
    for f in fam_order:
        d = per_family[f]
        print(f"  {f:12s} n={d['n']:3d} | sym {d['symbolic']['MAE']:.4f} "
              f"lgb {d['lightgbm']['MAE']:.4f} ridge {d['ridge']['MAE']:.4f} "
              f"mean {d['dev_train_mean']['MAE']:.4f} a1 {d['const_alpha_1']['MAE']:.4f}"
              f" | pred_sd {d['pred_symbolic_std']:.3f} vs act_sd {d['actual_std']:.3f}")
    print("\nranges:", json.dumps(stats["prediction_ranges"], indent=1))
    print("variance compression (sym / lgb): "
          f"{stats['variance_compression_symbolic']:.3f} / "
          f"{stats['variance_compression_lightgbm']:.3f}")
    print("fallback:", json.dumps(fb_stats))
    print("figures written:", [p.name for p in sorted(FIGS.glob('*.png'))])


if __name__ == "__main__":
    main()
