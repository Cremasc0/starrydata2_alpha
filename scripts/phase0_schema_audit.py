"""Phase 0: schema audit of the Starrydata2 ThermoelectricMaterials snapshot.

Writes logs/schema_audit.json with filenames, row counts, full column lists and
the unique prop_x / prop_y / unit_x / unit_y values relevant to temperature and
thermal conductivity.
"""
import os

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["JULIA_NUM_THREADS"] = "6"

import json
import hashlib
import gzip
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

FILES = {
    "curves": "ThermoelectricMaterials_curves.csv.gz",
    "samples": "ThermoelectricMaterials_samples.csv.gz",
    "papers": "ThermoelectricMaterials_papers.csv.gz",
}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def count_rows(path):
    n = 0
    with gzip.open(path, "rb") as f:
        for _ in f:
            n += 1
    return max(n - 1, 0)  # header


audit = {"snapshot": {}, "tables": {}, "thermal_property_values": {}}

for key, fn in FILES.items():
    p = RAW / fn
    audit["snapshot"][key] = {
        "filename": fn,
        "bytes": p.stat().st_size,
        "sha256_actual": sha256(p),
        "rows": count_rows(p),
    }

# full column lists + row counts via header read
for key, fn in FILES.items():
    with gzip.open(RAW / fn, "rt", encoding="utf-8-sig", newline="") as f:
        hdr = f.readline().strip().split(",")
    audit["tables"][key] = {"columns": hdr, "n_columns": len(hdr),
                            "rows": audit["snapshot"][key]["rows"]}

# low-cardinality property/unit columns from curves
crv = pd.read_csv(RAW / FILES["curves"], compression="gzip", encoding="utf-8-sig",
                  usecols=["prop_x", "prop_y", "unit_x", "unit_y"],
                  dtype="string", low_memory=False)

pat = r"(?i)(temp|thermal|lattice)"
sel = pd.DataFrame({c: crv[c] for c in crv.columns})
mask = sel.apply(lambda s: s.fillna("").str.contains(pat, regex=True, na=False))
sub = sel[mask.any(axis=1)]

audit["thermal_property_values"] = {
    "n_curve_rows_total": int(len(crv)),
    "n_rows_matching_temp_thermal_lattice": int(len(sub)),
    "unique_prop_x": sorted(crv["prop_x"].dropna().unique().tolist()),
    "unique_prop_y_matching": sorted(sub["prop_y"].dropna().unique().tolist()),
    "unique_unit_x_matching": sorted(sub["unit_x"].dropna().unique().tolist()),
    "unique_unit_y_matching": sorted(sub["unit_y"].dropna().unique().tolist()),
    "prop_y_value_counts": {k: int(v) for k, v in
                            crv["prop_y"].value_counts().head(60).items()},
    "lattice_prop_y_rows": int((crv["prop_y"].fillna("").str.contains(
        "(?i)lattice", regex=True)).sum()),
    "thermal_prop_y_rows": int((crv["prop_y"].fillna("").str.contains(
        "(?i)thermal", regex=True)).sum()),
}

# exactly which unit_y values occur for lattice thermal conductivity props
lat = crv[crv["prop_y"].fillna("").str.contains("(?i)lattice")]
audit["thermal_property_values"]["lattice_unit_y_counts"] = {
    k: int(v) for k, v in lat["unit_y"].value_counts().items()}
audit["thermal_property_values"]["lattice_unit_x_counts"] = {
    k: int(v) for k, v in lat["unit_x"].value_counts().items()}
audit["thermal_property_values"]["lattice_prop_y_counts"] = {
    k: int(v) for k, v in lat["prop_y"].value_counts().items()}
audit["thermal_property_values"]["lattice_prop_x_counts"] = {
    k: int(v) for k, v in lat["prop_x"].value_counts().items()}

out = LOGS / "schema_audit.json"
out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: audit[k] for k in ("snapshot",)}, indent=2))
print("thermal_property_values keys written to", out)
print("lattice prop_y counts:", audit["thermal_property_values"]["lattice_prop_y_counts"])
print("lattice unit_y counts:", audit["thermal_property_values"]["lattice_unit_y_counts"])
print("lattice unit_x counts:", audit["thermal_property_values"]["lattice_unit_x_counts"])
print("unique prop_y (matching):", audit["thermal_property_values"]["unique_prop_y_matching"])
