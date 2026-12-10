"""Leakage audit of the chemical-family splits.

Checks that no composition or near-identical doped variant of the same base
system lands in two different folds:
  * exact canonical duplicates across folds (must be zero)
  * element-set equality across folds
  * element-set subset relations across folds (one base system contained in another)
  * Jaccard-style similarity of the major-element sets
"""
import os

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["JULIA_NUM_THREADS"] = "6"

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
dev = pd.read_parquet(ROOT / "data" / "dev_starrydata_alpha.parquet")
hold = pd.read_parquet(ROOT / "data" / "locked_holdout.parquet")
splits = json.loads((ROOT / "data" / "splits.json").read_text())


def parse(cid):
    out = {}
    for part in str(cid).split("|"):
        i = 0
        while i < len(part) and part[i].isalpha():
            i += 1
        out[part[:i]] = float(part[i:])
    return out


def base_set(cid, thr=0.05):
    d = parse(cid)
    s = frozenset(e for e, f in d.items() if f >= thr)
    return s if s else frozenset([max(d, key=d.get)])


dev = dev.copy()
dev["fold"] = -1
for f in splits["folds"]:
    dev.loc[f["test_idx"], "fold"] = f["fold"]
hold["fold"] = 99
allrows = pd.concat([dev, hold], ignore_index=True)
allrows["base"] = allrows["canonical_id"].map(base_set)

print("rows:", len(allrows), "unique canonical:", allrows["canonical_id"].nunique())
print("fold sizes:", allrows["fold"].value_counts().sort_index().to_dict())

# 1 exact duplicates across folds
dup = allrows.groupby("canonical_id")["fold"].nunique()
print("canonical ids in >1 fold:", int((dup > 1).sum()))

# 2 same base set across folds
bs = allrows.groupby("base")["fold"].nunique()
print("base element-sets appearing in >1 fold:", int((bs > 1).sum()))

# 3 subset relations across folds
sets_by_fold = defaultdict(set)
for _, r in allrows.iterrows():
    sets_by_fold[r["fold"]].add(r["base"])
viol_subset = []
folds = sorted(sets_by_fold)
for a, b in itertools.combinations(folds, 2):
    for sa in sets_by_fold[a]:
        for sb in sets_by_fold[b]:
            if sa < sb or sb < sa:
                viol_subset.append((a, b, sorted(sa), sorted(sb)))
print("cross-fold base-set subset relations:", len(viol_subset))
for v in viol_subset[:15]:
    print("   folds", v[0], v[1], v[2], "<->", v[3])

# 4 family purity per fold
print("\nfamilies per fold:")
for f in folds:
    sub = allrows[allrows["fold"] == f]
    print(f"  fold {f}: rows={len(sub):5d} families={sub['alloy_family'].nunique():3d} "
          f"top={sub['alloy_family'].value_counts().head(4).to_dict()}")

# 5 near-identical compositions (compositional L1 distance) across folds
def vec(cid, universe):
    d = parse(cid)
    return np.array([d.get(e, 0.0) for e in universe])


universe = sorted({e for s in allrows["base"] for e in s})
V = np.vstack([vec(c, universe) for c in allrows["canonical_id"]])
fold = allrows["fold"].to_numpy()
n = len(allrows)
close_pairs = 0
examples = []
rng = np.random.default_rng(0)
for i in range(n):
    d = np.abs(V - V[i]).sum(axis=1)
    m = (d < 0.02) & (fold != fold[i])
    if m.any():
        close_pairs += int(m.sum())
        if len(examples) < 10:
            j = int(np.argmax(m))
            examples.append((allrows.loc[i, "canonical_id"], int(fold[i]),
                             allrows.loc[j, "canonical_id"], int(fold[j]),
                             round(float(d[j]), 4)))
print("\ncomposition pairs (L1<0.02, i.e. near-identical doping variants) across folds:",
      close_pairs)
for e in examples:
    print("   ", e)

out = {
    "n_rows": int(len(allrows)),
    "exact_duplicate_cross_fold": int((dup > 1).sum()),
    "same_base_set_cross_fold": int((bs > 1).sum()),
    "subset_relations_cross_fold": len(viol_subset),
    "near_identical_pairs_cross_fold_L1_lt_0.02": close_pairs,
    "examples": [{"comp_a": e[0], "fold_a": e[1], "comp_b": e[2],
                  "fold_b": e[3], "L1": e[4]} for e in examples],
    "family_purity": {int(f): {"rows": int((allrows["fold"] == f).sum()),
                               "families": int(allrows[allrows["fold"] == f]["alloy_family"].nunique())}
                      for f in folds},
}
(ROOT / "logs" / "family_leakage_audit.json").write_text(
    json.dumps(out, indent=2), encoding="utf-8")
print("\nwrote logs/family_leakage_audit.json")
