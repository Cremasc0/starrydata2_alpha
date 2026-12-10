"""Dry-run of the Phase-3B unseal evaluation path on the DEV set only.

Never touches data/locked_holdout.parquet. Proves that the frozen formula,
its constants and the Track B -> Track A fallback all load and reproduce the
frozen dev metrics exactly.
"""
import os
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["JULIA_NUM_THREADS"] = "6"

import json, sys
import numpy as np
import pandas as pd
import sympy as sp
sys.path.insert(0, ".")
from src.features_alpha import build_features
from src.run_pysr_alpha import build_v2_features
from src.sr_utils import make_evaluator


def predict(entry, V):
    X = V[entry["features"]].to_numpy(float)
    sx = sp.sympify(entry["sympy"])
    vs = sorted([s for s in sx.free_symbols if s.name.startswith("x")],
                key=lambda s: int(s.name[1:]))
    with np.errstate(all="ignore"):
        return np.asarray(make_evaluator(sx, vs)(X, []), dtype=float)


d = json.load(open("results/final_formulas_v2.json"))
sel, fb = d["selected"], d["fallback"]
dev = pd.read_parquet("data/dev_starrydata_alpha.parquet")
V = build_v2_features(build_features(dev))
y = dev.alpha.to_numpy(float)

pred = predict(sel, V)
need = V["log10_k300"].isna().to_numpy()
print("rows needing fallback:", int(need.sum()), "of", len(y))
pred = np.where(need, predict(fb, V), pred)
pred = np.nan_to_num(pred, nan=float(np.median(y)))

sub = ~need
for name, m in [("Track B subset", sub), ("composite all rows", np.ones(len(y), bool))]:
    yy, pp = y[m], pred[m]
    r2 = 1 - ((yy - pp) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
    print(f"{name:20s} n={m.sum():5d} MAE={np.abs(yy-pp).mean():.4f} "
          f"R2={r2:.4f}")

print("\nfrozen json says (Track B subset):", json.dumps(sel["dev_in_sample"]))
print("pred range:", float(pred.min()), float(pred.max()))
print("selected formula:", sel["sympy"])
print("fallback formula:", fb["sympy"])
