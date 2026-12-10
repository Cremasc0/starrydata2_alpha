"""Cross-check every number quoted in ACTION_REQUIRED.md against the artefacts."""
import json
import re
from pathlib import Path

R = Path(__file__).resolve().parents[1]
raw_md = (R / "ACTION_REQUIRED.md").read_text(encoding="utf-8")
md = raw_md.replace("\u2212", "-")   # normalise the typographic minus

v1 = json.loads((R / "results/pysr_results_v1.json").read_text())
v2 = json.loads((R / "results/pysr_results_v2.json").read_text())
ff = json.loads((R / "results/final_formulas_v2.json").read_text())
bl = json.loads((R / "results/baselines_v2.json").read_text())
gate = json.loads((R / "results/gate_check.json").read_text())
prep = json.loads((R / "logs/prepare_report.json").read_text())

checks = []


def chk(label, ok):
    checks.append((label, bool(ok)))


def has(x, n=4):
    return f"{x:.{n}f}" in md


# funnel
f = prep["funnel"]
for k, s in [("raw_curve_rows", "159,914"), ("lattice_kappa_curve_rows", "7,083"),
             ("curves_passing_powerlaw", "3,380"), ("unique_canonical_compositions", "2,603"),
             ("dev_rows", "2,209"), ("holdout_rows", "394"), ("n_families_dev", "80")]:
    chk(f"funnel {k}={s}", s in md)

# gate baselines
chk("const1 MAE", has(gate["track_A"]["const1"]["MAE"]))
chk("train_mean MAE", has(gate["track_A"]["train_mean"]["MAE"]))
chk("yrand R2", f"{gate['track_A']['yrand']['R2']:.3f}" in md)

# 3A
for t in ["A", "B"]:
    c = v1["tracks"][t]["best"]
    chk(f"3A {t} MAE", has(c["oof"]["MAE"]))
    chk(f"3A {t} RMSE", has(c["oof"]["RMSE"]))
    chk(f"3A {t} gain", f"{c['oof']['gain_pct_vs_train_mean']:.2f}" in md)
    chk(f"3A {t} runtime", f"{v1['tracks'][t]['runtime_s']:.1f} s" in md
        or f"{v1['tracks'][t]['runtime_s']:.1f}" in md)

# 3B
a = v2["tracks"]["A"]
b = v2["tracks"]["B"]
chk("3B A runtime", f"{a['runtime_s']:.1f} s" in md)
chk("3B B runtime", f"{b['runtime_s']:.1f} s" in md)
chk("3B A best MAE", has(a["best"]["oof"]["MAE"]))
chk("3B A best R2", f"{a['best']['oof']['R2']:.3f}" in md)
chk("3B A gain", f"{a['best']['oof']['gain_pct_vs_train_mean']:.2f}" in md)
chk("3B B cx10 MAE", has(b["best_le12"]["oof"]["MAE"]))
chk("3B B cx10 gain", f"{b['best_le12']['oof']['gain_pct_vs_train_mean']:.2f}" in md)
chk("3B B cx13 MAE", has(b["best_le14"]["oof"]["MAE"]))
g13 = b['best_le14']['oof']['gain_pct_vs_train_mean']
chk("3B B cx13 gain", (f"{g13:.2f}" in md) or (f"{g13:.1f}" in md))
fb = b["fallback_composite"]["oof"]
chk("composite MAE", has(fb["MAE"]))
chk("composite RMSE", has(fb["RMSE"]))
chk("composite R2", f"{fb['R2']:.3f}" in md)
chk("composite gain", f"{fb['gain_pct_vs_train_mean']:.2f}" in md)
chk("n from A", f"{b['fallback_composite']['n_from_A']} of 2,209" in md)

# baselines
for k in ["A_all_rows", "B_subset"]:
    for m in ["ridge", "lgb"]:
        chk(f"{k}/{m} MAE", has(bl[k][m]["MAE"]))
        chk(f"{k}/{m} gain", f"{bl[k][m]['gain_pct']:.1f}" in md)

# frozen formula
sel = ff["selected"]
chk("selected track B", sel["track"] == "B")
chk("selected constants in md", all(s in md for s in ["1.1142", "1.9070", "0.74165"]))
chk("selected in-sample MAE", f"{sel['dev_in_sample']['MAE']:.4f}" in md)
chk("frozen dev metrics sane", 0.0 < sel["dev_in_sample"]["R2"] < 0.6
    and 0.1 < sel["dev_in_sample"]["MAE"] < 0.4
    and sel["dev_in_sample"]["n"] == 2124)
chk("selection rule <=12", ff.get("best_le12")["sympy"] == sel["sympy"])
chk("fallback present", ff.get("fallback") is not None)
chk("fallback constants in md", all(s in md for s in ["2.0918", "1.1410"]))
chk("fallback features in md", "S_mix" in md and "p_frac" in md)

# safety
hr = R / "results/holdout_report.json"
chk("holdout scored exactly once", hr.exists()
    and isinstance(json.loads(hr.read_text()), list)
    and len(json.loads(hr.read_text())) == 1)
chk("holdout still read-only", (R / "data/locked_holdout.parquet").stat().st_mode & 0o200 == 0)
chk("Pareto <=12 and <=14 both reported", "best ≤12" in md and "best ≤14" in md)
chk("status badge", "GREEN_LIGHT_FOR_HOLDOUT" in md)

bad = [c for c in checks if not c[1]]
print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
for lbl, _ in bad:
    print("  FAIL:", lbl)
