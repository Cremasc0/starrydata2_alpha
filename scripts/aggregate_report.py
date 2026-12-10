"""Aggregate every artefact into the tables needed for ACTION_REQUIRED.md."""
import os

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["JULIA_NUM_THREADS"] = "6"

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

prep = json.loads((ROOT / "logs" / "prepare_report.json").read_text())
gate = json.loads((R / "gate_check.json").read_text())
dec = json.loads((R / "gate_decision.json").read_text())
sr = json.loads((R / "pysr_results.json").read_text()) if (R / "pysr_results.json").exists() else {}

print("=" * 70)
print("STATUS:", dec["status"])
print("=" * 70)
f = prep["funnel"]
print("\nFUNNEL")
print(f"  raw curve rows                       {f['raw_curve_rows']}")
print(f"  lattice-kappa curves                 {f['lattice_kappa_curve_rows']}")
print(f"  300-700K + R2>=0.95 + 0<alpha<2.5    {f['curves_passing_powerlaw']}")
print(f"  rows after composition parse         {f['rows_after_composition_parse']}")
print(f"  unique canonical compositions        {f['unique_canonical_compositions']}")
print(f"  dev rows / holdout rows              {f['dev_rows']} / {f['holdout_rows']}")
print(f"  dev families                         {f['n_families_dev']}")
print(f"  holdout families                     {prep['holdout_families']}")
print("\nTOP FAMILIES (dev)")
for k, v in list(prep["family_counts_dev"].items())[:10]:
    print(f"  {k:12s} {v}")

print("\nALPHA STATS DEV:", json.dumps(prep["alpha_stats_dev"], indent=2))

print("\nBENCHMARKS (pooled OOF over 5 GroupKFold)")
rows = []
for trk in ["A", "B"]:
    t = gate[f"track_{trk}"]
    for k in ["const1", "train_mean", "ridge", "lgb", "yrand"]:
        m = t[k]
        rows.append({"track": trk, "model": k, "MAE": round(m["MAE"], 4),
                     "RMSE": round(m["RMSE"], 4), "R2": round(m["R2"], 4),
                     "gain_pct": round(m.get("gain_pct_vs_train_mean", float("nan")), 2)})
print(pd.DataFrame(rows).to_string(index=False))

if sr.get("tracks"):
    for trk, data in sr["tracks"].items():
        print(f"\nPySR TRACK {trk}  runtime={data['runtime_s']}s  "
              f"pareto={data['n_pareto_equations']}")
        for c in data["candidates"]:
            print(f"  cx={c['complexity']:2d} MAE={c['oof']['MAE']:.4f} "
                  f"R2={c['oof']['R2']:+.4f} gain={c['oof']['gain_pct_vs_train_mean']:+.1f}% "
                  f"nconst={c['n_free_constants']} "
                  f"pos_folds={c['stability']['folds_with_positive_R2']}/5 "
                  f"sanity={c['sanity']['pass']}")
            print(f"       {c['equation']}")
    print("\nBEST OVERALL:", json.dumps(sr.get("best_overall", {}).get("equation")))
    print("errors:", sr.get("errors"))
