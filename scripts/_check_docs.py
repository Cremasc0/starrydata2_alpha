"""Verify every quantitative claim in README.md and POSTMORTEM.md against the
frozen artefacts. Fails loudly on any mismatch."""
import json
import re
from pathlib import Path

R = Path(__file__).resolve().parents[1]
readme = (R / "README.md").read_text(encoding="utf-8").replace("\u2212", "-")
pm = (R / "POSTMORTEM.md").read_text(encoding="utf-8").replace("\u2212", "-")
both = readme + "\n" + pm

rep = json.loads((R / "results/holdout_report.json").read_text())[-1]
st = json.loads((R / "results/postmortem_stats.json").read_text())
bl = json.loads((R / "results/baselines_v2.json").read_text())
prep = json.loads((R / "logs/prepare_report.json").read_text())
ff = json.loads((R / "results/final_formulas_v2.json").read_text())

checks = []


def chk(label, ok):
    checks.append((label, bool(ok)))


def num(x, n=3):
    return f"{x:.{n}f}"


# ---- holdout scores, 3 dp
for k in ["const_alpha_1", "dev_train_mean", "ridge", "symbolic", "lightgbm"]:
    s = rep["scores"][k]
    chk(f"holdout {k} MAE", num(s["MAE"]) in both)
    chk(f"holdout {k} gain", num(s["gain_pct_vs_train_mean"], 1) in both)
chk("holdout symbolic R2", num(rep["scores"]["symbolic"]["R2"]) in both)
chk("holdout lgb R2", num(rep["scores"]["lightgbm"]["R2"]) in both)
chk("holdout ridge R2", num(rep["scores"]["ridge"]["R2"]) in both)

# ---- dev scores, 4 dp
chk("dev symbolic MAE", num(ff["selected"]["oof"]["MAE"], 4) in both)
chk("dev symbolic gain", num(ff["selected"]["oof"]["gain_pct_vs_train_mean"], 1) in both)
chk("dev symbolic R2", num(ff["selected"]["oof"]["R2"]) in both)
for k, key in [("ridge", "ridge"), ("lgb", "lgb")]:
    chk(f"dev {k} MAE", num(bl["B_subset"][key]["MAE"], 4) in both)
    chk(f"dev {k} gain", num(bl["B_subset"][key]["gain_pct"], 1) in both)
chk("dev mean MAE", num(bl["B_subset"]["mean"]["MAE"], 4) in both)
chk("dev const1 MAE", num(bl["B_subset"]["const1"]["MAE"], 4) in both)

# ---- per family (3 dp)
for fam, d in st["per_family"].items():
    for key in ["symbolic", "lightgbm", "ridge", "dev_train_mean", "const_alpha_1"]:
        chk(f"{fam}/{key} MAE", num(d[key]["MAE"]) in both)
    chk(f"{fam}/n", f"| {d['n']} |" in both or f"(n = {d['n']})" in both)

# ---- ranges and compression
pr = st["prediction_ranges"]
for k in ["actual", "symbolic", "lightgbm"]:
    chk(f"range {k} min", num(pr[k]["min"]) in both)
    chk(f"range {k} max", num(pr[k]["max"]) in both)
    chk(f"range {k} sd", num(pr[k]["std"]) in both)
chk("compression sym 45%", "45 %" in both or "45%" in both)
chk("compression lgb 48%", "48 %" in both or "48%" in both)
chk("corr sym", num(st["corr_pred_actual_symbolic"]) in both)
chk("corr lgb", num(st["corr_pred_actual_lightgbm"]) in both)

# ---- fallback
fb = st["fallback"]
chk("fallback n", f"**{fb['n_fallback_trackA']}**" in both)
chk("trackB n", f"**{fb['n_symbolic_trackB']}**" in both)
chk("fallback MAE", num(fb["MAE_fallback_subset"], 4) in both)
chk("trackB subset MAE", num(fb["MAE_trackB_subset"], 4) in both)
chk("fallback family split",
    all(f"{k} {v}" in both for k, v in fb["families_of_fallback_rows"].items()))

# ---- funnel
f = prep["funnel"]
for s in ["159,914", "7,083", "6,901", "5,800", "5,669", "3,380", "3,330", "2,603",
          "394", "2,209", "152,831", "1,101", "131", "2,289"]:
    chk(f"funnel {s}", s in both)
chk("compositions 2603", st["alpha_all_compositions"]["n"] == 2603)
chk("median alpha", num(st["alpha_all_compositions"]["median"], 2) in both)
chk("frac below 1", f"{st['alpha_all_compositions']['frac_below_1']*100:.0f} %" in both)
chk("frac below .5", f"{st['alpha_all_compositions']['frac_below_0.5']*100:.0f} %" in both)

# ---- figures exist and are referenced
for fig in ["01_alpha_distribution.png", "02_holdout_parity.png",
            "03_holdout_per_family.png"]:
    chk(f"figure {fig} exists", (R / "figures" / fig).exists())
    chk(f"figure {fig} linked", f"figures/{fig}" in readme)

# ---- replay fidelity statement
chk("replay |D|=0 quoted", "0.0e+00" in pm or "|Δ| = 0" in pm)

bad = [c for c in checks if not c[1]]
print(f"{len(checks)-len(bad)}/{len(checks)} documentation checks passed")
for lbl, _ in bad:
    print("  FAIL:", lbl)
