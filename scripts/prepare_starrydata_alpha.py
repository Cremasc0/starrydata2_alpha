"""Phase 1: clean extraction + zero-leakage splits for the Starrydata2 alpha target.

Inputs  : data/raw/ThermoelectricMaterials_{curves,samples}.csv.gz
Outputs : data/dev_starrydata_alpha.parquet
          data/locked_holdout.parquet      (read-only, never touched again)
          data/splits.json                 (read-only, frozen GroupKFold indices)
          logs/prepare_report.json         (full data funnel + drop reasons)

Rules implemented exactly as specified in the mission brief:
  * join curves<->samples on the composite key (SID, sample_id)
  * keep only prop_y == 'Lattice thermal conductivity'
  * kelvin conversion, W/m/K unit enforcement
  * 300 <= T <= 700 K, kappa_L > 0, >= 5 points, T_range >= 150 K, Tmax/Tmin >= 1.4
  * OLS ln(kappa) = b - alpha*ln(T), keep R2 >= 0.95 and 0 <= alpha <= 2.5
  * kappa_L_300K from the fitted line, only if a measured point lies in 280-360 K
  * pymatgen canonicalisation, median aggregation per canonical composition
  * chemical-family grouping, sealed holdout, frozen 5-fold GroupKFold
"""
import os

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["JULIA_NUM_THREADS"] = "6"

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

from pymatgen.core import Composition, Element

RNG_SEED = 42
df_rep: dict = {"funnel": {}, "drops": {}, "notes": []}


def bump(d, k, v=1):
    d[k] = d.get(k, 0) + v


# ----------------------------------------------------------------------------
# 1. load curves (column subset) and join samples on (SID, sample_id)
# ----------------------------------------------------------------------------
CURVE_COLS = ["SID", "sample_id", "composition", "prop_x", "prop_y",
              "unit_x", "unit_y", "x", "y", "figure_id"]
curves = pd.read_csv(RAW / "ThermoelectricMaterials_curves.csv.gz",
                     compression="gzip", encoding="utf-8-sig",
                     usecols=CURVE_COLS, dtype={"x": "string", "y": "string",
                                                "composition": "string"})
df_rep["funnel"]["raw_curve_rows"] = int(len(curves))

lat = curves[curves["prop_y"].astype("string").str.strip()
             == "Lattice thermal conductivity"].copy()
df_rep["funnel"]["lattice_kappa_curve_rows"] = int(len(lat))
df_rep["drops"]["prop_y_not_lattice"] = int(len(curves) - len(lat))
del curves

samples = pd.read_csv(RAW / "ThermoelectricMaterials_samples.csv.gz",
                      compression="gzip", encoding="utf-8-sig",
                      usecols=["SID", "sample_id", "composition", "sample_name"],
                      dtype={"composition": "string"})
df_rep["funnel"]["sample_rows"] = int(len(samples))

# composite key join -- NEVER sample_id alone
samples = samples.drop_duplicates(subset=["SID", "sample_id"])
lat = lat.merge(samples[["SID", "sample_id", "composition"]].rename(
    columns={"composition": "composition_samples"}),
    on=["SID", "sample_id"], how="left", validate="m:1")

df_rep["funnel"]["curves_with_sample_match"] = int(
    lat["composition_samples"].notna().sum())
df_rep["drops"]["no_sample_composition"] = int(
    lat["composition_samples"].isna().sum())

# curve composition is the primary source; fall back to the sample record
lat["comp"] = lat["composition"].astype("string").str.strip()
empty = lat["comp"].isna() | (lat["comp"] == "")
lat.loc[empty, "comp"] = lat.loc[empty, "composition_samples"].astype("string").str.strip()
lat = lat[lat["comp"].notna() & (lat["comp"] != "")].copy()
del samples

# ----------------------------------------------------------------------------
# 2. strict unit filtering + Kelvin conversion
# ----------------------------------------------------------------------------
df_rep["drops"]["unit_y_not_W_m_K"] = int(
    (lat["unit_y"].astype("string").str.strip() != "W*m^(-1)*K^(-1)").sum())
lat = lat[lat["unit_y"].astype("string").str.strip() == "W*m^(-1)*K^(-1)"].copy()

ux = lat["unit_x"].astype("string").str.strip().str.replace(" ", "", regex=False)
df_rep["value_counts_unit_x_kept"] = {k: int(v) for k, v in ux.value_counts().items()}
kelvin = ux.isin(["K", "k", "Kelvin"])
celsius = ux.isin(["°C", "C", "degC", "\u00b0C", "oC"])
df_rep["drops"]["unit_x_unrecognised"] = int((~kelvin & ~celsius).sum())
lat = lat[kelvin | celsius].copy()
ux = ux[kelvin | celsius]
lat["x_offset"] = np.where(kelvin[kelvin | celsius].values, 0.0, 273.15)

# ----------------------------------------------------------------------------
# 3. parse x / y JSON-ish arrays and run the high-T power-law fit
# ----------------------------------------------------------------------------
_num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def parse_array(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    s = str(s).strip()
    if not s or s in ("[]", "nan", "-"):
        return None
    try:
        arr = json.loads(s)
    except Exception:
        arr = _num_re.findall(s)
    out = []
    for v in arr:
        try:
            f = float(v)
        except Exception:
            return None
        if not np.isfinite(f):
            return None
        out.append(f)
    return np.asarray(out, dtype=float)


T_LO, T_HI = 300.0, 700.0
MIN_PTS, MIN_RANGE, MIN_RATIO, MIN_R2 = 5, 150.0, 1.4, 0.95
ALPHA_LO, ALPHA_HI = 0.0, 2.5

records = []
drops = df_rep["drops"]
for sid, sample_id, comp, xs, ys, ofs, fig in zip(
        lat["SID"].values, lat["sample_id"].values, lat["comp"].values,
        lat["x"].values, lat["y"].values, lat["x_offset"].values,
        lat["figure_id"].values):
    T = parse_array(xs)
    K = parse_array(ys)
    if T is None or K is None or len(T) != len(K):
        bump(drops, "unparsable_xy")
        continue
    T = T + ofs
    keep = np.isfinite(T) & np.isfinite(K) & (T >= T_LO) & (T <= T_HI) & (K > 0)
    T, K = T[keep], K[keep]
    if len(T) < MIN_PTS:
        bump(drops, "lt5_points")
        continue
    if (T.max() - T.min()) < MIN_RANGE:
        bump(drops, "Trange_lt150")
        continue
    if (T.max() / T.min()) < MIN_RATIO:
        bump(drops, "Tmax_Tmin_lt1p4")
        continue
    lx, ly = np.log(T), np.log(K)
    n = len(T)
    denom = n * (lx * lx).sum() - lx.sum() ** 2
    if denom <= 0:
        bump(drops, "degenerate_fit")
        continue
    slope = (n * (lx * ly).sum() - lx.sum() * ly.sum()) / denom
    intercept = (ly.sum() - slope * lx.sum()) / n
    pred = intercept + slope * lx
    ss_res = float(((ly - pred) ** 2).sum())
    ss_tot = float(((ly - ly.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else -np.inf
    alpha = -float(slope)
    if not np.isfinite(alpha) or alpha < ALPHA_LO or alpha > ALPHA_HI:
        bump(drops, "alpha_out_of_range")
        continue
    if r2 < MIN_R2:
        bump(drops, "r2_loglog_lt0p95")
        continue
    anchor_ok = bool(((T >= 280.0) & (T <= 360.0)).any())
    k300 = float(np.exp(intercept + slope * np.log(300.0))) if anchor_ok else np.nan
    records.append({
        "SID": int(sid), "sample_id": int(sample_id), "figure_id": fig,
        "composition": comp, "alpha": alpha, "r2_loglog": float(r2),
        "n_points": int(n), "T_min": float(T.min()), "T_max": float(T.max()),
        "kappa_L_300K": k300,
    })

fit = pd.DataFrame.from_records(records)
df_rep["funnel"]["curves_passing_powerlaw"] = int(len(fit))
del lat

# ----------------------------------------------------------------------------
# 4. pymatgen canonicalisation + median aggregation per composition
# ----------------------------------------------------------------------------
drop_parse = {"unparsable_composition": 0, "composite_plus": 0,
              "zero_valid_elements": 0, "placeholder_or_invalid_element": 0}
rows = []
for comp, grp in fit.groupby("composition", sort=False):
    c = comp.strip()
    if "+" in c:
        drop_parse["composite_plus"] += len(grp)
        continue
    try:
        compo = Composition(c)
    except Exception:
        drop_parse["unparsable_composition"] += len(grp)
        continue
    frac = {}
    bad_element = False
    for el, f in compo.fractional_composition.items():
        # pymatgen silently accepts journal placeholders (M, Zd, Gi, A, ...) as
        # zero-oxidation Species; those are not real chemistry -> drop the row.
        sym = getattr(el, "symbol", str(el))
        if not Element.is_valid_symbol(sym):
            bad_element = True
            break
        f = float(f)
        if f > 0 and np.isfinite(f):
            frac[str(Element(sym))] = frac.get(str(Element(sym)), 0.0) + f
    if bad_element:
        drop_parse["placeholder_or_invalid_element"] += len(grp)
        continue
    if not frac:
        drop_parse["zero_valid_elements"] += len(grp)
        continue
    tot = sum(frac.values())
    frac = {k: v / tot for k, v in frac.items()}
    canon = "|".join(f"{el}{f:.4f}" for el, f in sorted(frac.items()))
    rows.append({
        "canonical_id": canon,
        "frac": frac,
        "alpha": float(np.median(grp["alpha"])),
        "kappa_L_300K": float(np.nanmedian(grp["kappa_L_300K"]))
        if grp["kappa_L_300K"].notna().any() else np.nan,
        "n_curves": int(len(grp)),
        "r2_median": float(np.median(grp["r2_loglog"])),
        "n_points_median": float(np.median(grp["n_points"])),
        "Tmax_median": float(np.median(grp["T_max"])),
    })
df_rep["drops"]["composition_parse"] = drop_parse
df_rep["funnel"]["rows_after_composition_parse"] = int(sum(
    r["n_curves"] for r in rows))

agg = pd.DataFrame.from_records([{k: v for k, v in r.items() if k != "frac"}
                                 for r in rows])
agg = agg.groupby("canonical_id", as_index=False).agg(
    alpha=("alpha", "median"), kappa_L_300K=("kappa_L_300K", "median"),
    n_curves=("n_curves", "sum"), r2_median=("r2_median", "median"),
    n_points_median=("n_points_median", "median"),
    Tmax_median=("Tmax_median", "median"))
frac_map = {}
for r in rows:
    frac_map.setdefault(r["canonical_id"], r["frac"])
agg["frac"] = agg["canonical_id"].map(frac_map)
df_rep["funnel"]["unique_canonical_compositions"] = int(len(agg))

# ----------------------------------------------------------------------------
# 5. chemical-family assignment
# ----------------------------------------------------------------------------
EN = {str(el): float(el.X) for el in Element}
if not EN:
    EN = {}
_missing_en = set()


def family_of(frac: dict) -> str:
    """Dominant chemical system.

    All elements with atomic fraction >= 5 at.% define the system (sorted).
    Using the full major-element set instead of only the top two avoids the
    pathological case where a 0.5 at.% dopant reshuffles a 4-element tie
    (e.g. BiCuOSe -> 'O-Se' vs 'Bi-O') and splits chemically identical variants
    across folds.
    """
    items = sorted(frac.items(), key=lambda kv: (-kv[1], kv[0]))
    major = [el for el, f in items if f >= 0.05]
    if not major:
        return items[0][0]
    if len(major) == 1:
        return major[0]
    return "-".join(sorted(major[:4]))


agg["alloy_family_raw"] = agg["frac"].map(family_of)
fam_counts = agg["alloy_family_raw"].value_counts()
df_rep["notes"].append(f"raw families before tiny-merge: {len(fam_counts)}")
df_rep["drops"]["tiny_families_merged"] = int((fam_counts < 10).sum())


def anion_of(frac: dict) -> str:
    best, bx = None, -1e9
    for el, f in frac.items():
        x = EN.get(el, 0.0)
        if x > bx:
            best, bx = el, x
    return best or sorted(frac)[0]


def family_merged(row):
    fam = row["alloy_family_raw"]
    if fam_counts.get(fam, 0) >= 10:
        return fam
    base = anion_of(row["frac"])
    return f"{base}*"


agg["alloy_family"] = agg.apply(family_merged, axis=1)

# ---------------------------------------------------------------------------
# 5b. union-find merge of near-identical compositions across families.
#     Any two compositions whose atomic-fraction vectors differ by L1 <= 0.02
#     are doping variants of the same base system and MUST share a fold.
#     Note: exact 1 at.% substitutions sit at L1 = 0.0200, so <= avoids
#     splitting them across the 5 at.% family_of() cutoff.
# ---------------------------------------------------------------------------
universe = sorted({el for fr in agg["frac"] for el in fr})
V = np.zeros((len(agg), len(universe)))
for i, fr in enumerate(agg["frac"].values):
    for el, f in fr.items():
        V[i, universe.index(el)] = f

parent = list(range(len(agg)))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra


L1_MERGE = 0.02
n_union = 0
for i in range(len(agg)):
    d = np.abs(V - V[i]).sum(axis=1)
    close = np.where(d <= L1_MERGE)[0]
    for j in close:
        if find(i) != find(j):
            union(int(i), int(j))
            n_union += 1

roots = np.array([find(i) for i in range(len(agg))])
tmp = pd.DataFrame({"root": roots, "fam": agg["alloy_family"].values})
# label each merged cluster by its most common family name
label = tmp.groupby("root")["fam"].agg(lambda s: s.value_counts().index[0])
agg["alloy_family"] = roots
agg["alloy_family"] = agg["alloy_family"].map(label)
df_rep["drops"]["near_identical_family_merges"] = int(n_union)
df_rep["notes"].append(
    f"union-find merges for L1<{L1_MERGE} near-identical compositions: {n_union}")

fam_counts2 = agg["alloy_family"].value_counts()
df_rep["notes"].append(f"families after tiny-merge + near-identical merge: {len(fam_counts2)}")

df_rep["top_families"] = {str(k): int(v) for k, v in fam_counts2.head(12).items()}

# ----------------------------------------------------------------------------
# 6. sealed holdout (~15%) from medium-sized, chemically distinct families
# ----------------------------------------------------------------------------
N = len(agg)
target = 0.15 * N
# prefer *named* chemical systems (not the 'Anion*' merged buckets) so the
# holdout is a chemically coherent family rather than a grab-bag of leftovers
cands = fam_counts2[(fam_counts2 >= 10) & (fam_counts2 <= 0.10 * N)]
named = cands[~cands.index.astype(str).str.endswith("*")]
cands = named if len(named) else cands
ordered = cands.sort_values(ascending=False)
holdout_fams, acc = [], 0
for fam, cnt in ordered.items():
    if len(holdout_fams) >= 3:
        break
    if acc >= 0.13 * N:
        break
    holdout_fams.append(str(fam))
    acc += int(cnt)
if not holdout_fams:  # fallback: single mid-size family closest to 15 %
    diffs = (fam_counts2[fam_counts2 >= 10] - target).abs()
    holdout_fams = [str(diffs.idxmin())]

agg["split"] = np.where(agg["alloy_family"].isin(holdout_fams), "holdout", "dev")
df_rep["holdout_families"] = holdout_fams
df_rep["funnel"]["holdout_rows"] = int((agg["split"] == "holdout").sum())
df_rep["funnel"]["dev_rows"] = int((agg["split"] == "dev").sum())

dev = agg[agg["split"] == "dev"].reset_index(drop=True).copy()
hold = agg[agg["split"] == "holdout"].reset_index(drop=True).copy()

# hard guarantee: families are disjoint and no composition appears twice
assert set(dev["alloy_family"]) & set(hold["alloy_family"]) == set()
assert dev["canonical_id"].is_unique and hold["canonical_id"].is_unique

# ----------------------------------------------------------------------------
# 7. frozen 5-fold GroupKFold indices on dev
# ----------------------------------------------------------------------------
from sklearn.model_selection import GroupKFold

gkf = GroupKFold(n_splits=5)
folds = []
for k, (tr, te) in enumerate(gkf.split(dev, groups=dev["alloy_family"].values)):
    tr_fams = set(dev["alloy_family"].values[tr])
    te_fams = set(dev["alloy_family"].values[te])
    assert not (tr_fams & te_fams), "family leakage between folds"
    folds.append({"fold": k, "train_idx": tr.tolist(), "test_idx": te.tolist(),
                  "n_train": int(len(tr)), "n_test": int(len(te)),
                  "test_families": sorted(te_fams)})
df_rep["funnel"]["n_families_dev"] = int(dev["alloy_family"].nunique())

# ----------------------------------------------------------------------------
# 8. persist
# ----------------------------------------------------------------------------
keep_cols = ["canonical_id", "alpha", "kappa_L_300K", "alloy_family",
             "n_curves", "r2_median", "n_points_median", "Tmax_median"]
dev_out = dev[keep_cols].copy()
hold_out = hold[keep_cols].copy()
dev_out.to_parquet(DATA / "dev_starrydata_alpha.parquet", index=False)
hold_out.to_parquet(DATA / "locked_holdout.parquet", index=False)

splits = {
    "seed": RNG_SEED,
    "n_splits": 5,
    "group_column": "alloy_family",
    "n_dev_rows": int(len(dev)),
    "n_dev_families": int(dev["alloy_family"].nunique()),
    "folds": folds,
    "target": "alpha",
    "holdout_families": holdout_fams,
}
(DATA / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

df_rep["alpha_stats_dev"] = {
    "mean": float(dev["alpha"].mean()), "std": float(dev["alpha"].std()),
    "min": float(dev["alpha"].min()), "median": float(dev["alpha"].median()),
    "max": float(dev["alpha"].max()),
    "frac_kappa300_present": float(dev["kappa_L_300K"].notna().mean()),
}
df_rep["family_counts_dev"] = {str(k): int(v) for k, v in
                               dev["alloy_family"].value_counts().items()}
(LOGS / "prepare_report.json").write_text(
    json.dumps(df_rep, indent=2, default=str), encoding="utf-8")


def set_readonly(p: Path):
    p.chmod(0o444)
    try:  # Windows attribute as belt-and-braces
        import stat
        p.chmod(p.stat().st_mode | stat.S_IREAD)
    except Exception:
        pass


set_readonly(DATA / "locked_holdout.parquet")
set_readonly(DATA / "splits.json")

print(json.dumps({k: df_rep["funnel"] for k in ["funnel"]}, indent=2))
print("drops:", json.dumps(df_rep["drops"], indent=2))
print("holdout families:", holdout_fams, "holdout rows:", len(hold))
print("dev rows:", len(dev), "dev families:", dev["alloy_family"].nunique())
print("alpha stats:", json.dumps(df_rep["alpha_stats_dev"], indent=2))
print("TOP FAMILIES:", json.dumps(df_rep["top_families"], indent=2))
