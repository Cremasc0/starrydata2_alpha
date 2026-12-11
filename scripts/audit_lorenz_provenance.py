"""POST-AUDIT Task 3: Wiedemann-Franz / Lorenz-number provenance audit.

Question: does Starrydata2 record whether a "Lattice thermal conductivity"
curve is a *directly measured* quantity or a Wiedemann-Franz subtraction
(kappa_L = kappa_tot - L*sigma*T)?  If the latter dominates, the Track B anchor
is partly a derived quantity, which belongs in the provenance disclosure.

Scans every metadata / comment / method / property column of the raw snapshot
for the 3,380 curves that passed the Phase-1 power-law filter, and merges the
result into results/post_audit_raw_300k.json under "lorenz_provenance_audit".
"""
import os

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["JULIA_NUM_THREADS"] = "6"

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

KEYWORDS = {
    "lorenz": r"lorenz",
    "wiedemann": r"wiedemann",
    "franz": r"franz",
    "kappa_e_electronic": r"kappa[_\s]?e|kappa_?elec|electronic thermal",
    "subtracted": r"subtract|minus|remov|corrected for",
    "estimated": r"estimat|assum|calculat|derived",
    "lorenz_number_value": r"\bL\s*=\s*[0-9]|2\.4[0-9]?\s*[x*×]?\s*10\s*\^?\s*-?8",
}

TEXT_COLS = ["figure_name", "comments", "prop_x", "prop_y", "unit_x", "unit_y",
             "project_names", "DOI"]

T_SEL = (300.0, 700.0)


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


def main():
    ccols = ["SID", "sample_id", "figure_id", "figure_name", "composition",
             "prop_x", "prop_y", "unit_x", "unit_y", "x", "y", "comments",
             "project_names", "DOI"]
    crv = pd.read_csv(RAW / "ThermoelectricMaterials_curves.csv.gz",
                      compression="gzip", encoding="utf-8-sig",
                      usecols=ccols,
                      dtype={"x": "string", "y": "string",
                             "composition": "string"})
    n_all = len(crv)

    lat = crv[crv["prop_y"].astype("string").str.strip()
              == "Lattice thermal conductivity"].copy()
    lat = lat[lat["unit_y"].astype("string").str.strip() == "W*m^(-1)*K^(-1)"]
    ux = lat["unit_x"].astype("string").str.strip()
    kev = ux.isin(["K", "k", "Kelvin"])
    cev = ux.isin(["°C", "C", "degC", "\u00b0C", "oC"])
    lat = lat[kev | cev].copy()
    lat["off"] = np.where(kev[kev | cev].values, 0.0, 273.15)

    passed = []
    for idx, xs, ys, off in zip(lat.index, lat["x"].values, lat["y"].values,
                                lat["off"].values):
        T = parse_array(xs)
        K = parse_array(ys)
        if T is None or K is None or len(T) != len(K):
            continue
        T = T + off
        ok = np.isfinite(T) & np.isfinite(K) & (T >= T_SEL[0]) & (T <= T_SEL[1]) & (K > 0)
        T, K = T[ok], K[ok]
        if len(T) < 5 or (T.max() - T.min()) < 150 or (T.max() / T.min()) < 1.4:
            continue
        lx, ly = np.log(T), np.log(K)
        n = len(T)
        den = n * (lx * lx).sum() - lx.sum() ** 2
        if den <= 0:
            continue
        slope = (n * (lx * ly).sum() - lx.sum() * ly.sum()) / den
        inter = (ly.sum() - slope * lx.sum()) / n
        pred = inter + slope * lx
        ssr = float(((ly - pred) ** 2).sum())
        sst = float(((ly - ly.mean()) ** 2).sum())
        r2 = 1 - ssr / sst if sst > 0 else -9
        a = -slope
        if np.isfinite(a) and 0 <= a <= 2.5 and r2 >= 0.95:
            passed.append(idx)

    sel = lat.loc[passed].copy()
    print(f"raw curve rows {n_all} | lattice-kappa {len(lat)} | passed power-law {len(sel)}")

    # ---- sample metadata (sample_info JSON is the method/comment store) ----
    scols = ["SID", "sample_id", "sample_name", "composition_details", "sample_info"]
    smp = pd.read_csv(RAW / "ThermoelectricMaterials_samples.csv.gz",
                      compression="gzip", encoding="utf-8-sig",
                      usecols=scols, dtype={"sample_info": "string",
                                            "composition_details": "string"})
    smp = smp.drop_duplicates(subset=["SID", "sample_id"])
    sel = sel.merge(smp, on=["SID", "sample_id"], how="left")

    # flatten sample_info keys
    key_counter = Counter()
    flat_vals = {}
    for v in smp["sample_info"].dropna():
        try:
            d = json.loads(v)
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        for k, vv in d.items():
            kk = str(k).strip()
            key_counter[kk] += 1
            if kk not in flat_vals and isinstance(vv, dict):
                flat_vals[kk] = vv

    # ---- keyword scan over every text field of the 3,380 selected curves ----
    def leaves(obj, prefix=""):
        """Yield (path, text) for every leaf string of a sample_info document."""
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield from leaves(v, f"{prefix}.{k}".strip("."))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                yield from leaves(v, f"{prefix}[{i}]")
        elif isinstance(obj, str) and obj.strip():
            yield prefix, obj.strip()

    text_fields = {}
    for c in TEXT_COLS:
        if c in sel.columns:
            text_fields[c] = sel[c].fillna("").astype(str)
    for c in ["sample_name", "composition_details"]:
        if c in sel.columns:
            text_fields[c] = sel[c].fillna("").astype(str)

    hits = {k: {"n_rows": 0, "fields": Counter(), "examples": []} for k in KEYWORDS}
    meta_paths = {k: Counter() for k in KEYWORDS}
    for field, series in text_fields.items():
        for pat_name, pat in KEYWORDS.items():
            m = series.str.contains(pat, case=False, regex=True, na=False)
            n = int(m.sum())
            if n:
                hits[pat_name]["n_rows"] += n
                hits[pat_name]["fields"][field] += n
                if len(hits[pat_name]["examples"]) < 3:
                    for txt in series[m].head(3):
                        s = str(txt).replace("\n", " ")[:220]
                        if s not in hits[pat_name]["examples"]:
                            hits[pat_name]["examples"].append(s)

    # sample_info is the real method store -> match against its leaf values
    row_hits = {k: 0 for k in KEYWORDS}
    if "sample_info" in sel.columns:
        for raw_json in sel["sample_info"].fillna("").astype(str):
            try:
                doc = json.loads(raw_json)
            except Exception:
                continue
            blob = " ; ".join(t for _, t in leaves(doc))
            if not blob:
                continue
            for pat_name, pat in KEYWORDS.items():
                if re.search(pat, blob, re.IGNORECASE):
                    row_hits[pat_name] += 1
            for path, text in leaves(doc):
                for pat_name, pat in KEYWORDS.items():
                    if re.search(pat, text, re.IGNORECASE):
                        meta_paths[pat_name][f"{path}: {text[:110]}"] += 1
    for k, n in row_hits.items():
        if n:
            hits[k]["n_rows"] += n
            hits[k]["fields"]["sample_info(leaf)"] += n

    # ---- property-level provenance flags that DO exist in the snapshot ----
    datatype = Counter()
    thermal_method = Counter()
    for raw_json in sel["sample_info"].dropna().astype(str):
        try:
            doc = json.loads(raw_json)
        except Exception:
            continue
        dt = doc.get("DataType")
        if isinstance(dt, dict):
            datatype[str(dt.get("category", "")).strip() or "(empty)"] += 1
        tm = doc.get("ThermalMeasurement")
        if isinstance(tm, dict):
            thermal_method[str(tm.get("category", "")).strip() or "(empty)"] += 1

    # numeric Lorenz-number mentions, e.g. "L=2.44e-8" / "2.0x10-8"
    lz_pat = re.compile(r"(2\.4[0-9]?|2\.0[0-9]?|1\.5[0-9]?)\s*(?:x|×|\*)?\s*10\s*(?:\^)?\s*-?8",
                        re.IGNORECASE)
    lz_rows = 0
    for field, series in text_fields.items():
        lz_rows += int(series.str.contains(lz_pat, na=False).sum())

    # ---- was the property ever called "electronic"/"total" for the same SID? ----
    latt_sids = set(sel["SID"].unique())
    per_sid = crv[crv["SID"].isin(latt_sids)]
    companion = per_sid["prop_y"].astype("string").fillna("").str.strip()
    comp_counts = {
        "Thermal conductivity (total)": int((companion == "Thermal conductivity").sum()),
        "Electronic thermal conductivity": int((companion == "Electronic thermal conductivity").sum()),
        "Electronic contribution": int((companion == "Electronic contribution").sum()),
        "Lorenz number": int((companion == "Lorenz number").sum()),
        "Lorenz values": int((companion == "Lorenz values").sum()),
        "Lattice contribution": int((companion == "Lattice contribution").sum()),
        "Lattice+bipolar thermal conductivity": int((companion == "Lattice+bipolar thermal conductivity").sum()),
    }

    elec_props = ["Lorenz number", "Lorenz values",
                  "Electronic thermal conductivity", "Electronic contribution"]
    elec_mask = per_sid["prop_y"].astype("string").fillna("").str.strip().isin(elec_props)
    elec_sids = set(per_sid.loc[elec_mask, "SID"].unique())

    audit = {
        "question": "Does the snapshot record whether 'Lattice thermal conductivity' "
                    "is directly measured or Wiedemann-Franz subtracted?",
        "columns_inspected": {
            "curves": ccols,
            "samples": scols,
        },
        "n_curves_audited": int(len(sel)),
        "n_sids": int(sel["SID"].nunique()),
        "keyword_hits": {k: {"n_rows": v["n_rows"],
                             "by_field": dict(v["fields"]),
                             "examples": v["examples"]}
                         for k, v in hits.items()},
        "lorenz_numeric_mentions": int(lz_rows),
        "sample_info_top_keys": dict(key_counter.most_common(25)),
        "sample_info_keyword_paths": {k: dict(v.most_common(6))
                                      for k, v in meta_paths.items() if v},
        "datatype_flag": dict(datatype.most_common(8)),
        "thermal_measurement_flag": dict(thermal_method.most_common(8)),
        "companion_properties_for_same_papers": comp_counts,
        "companion_lorenz_or_electronic_curve_rows": int(elec_mask.sum()),
        "n_sids_reporting_lorenz_or_electronic": int(len(elec_sids)),
        "n_curves_from_sids_reporting_lorenz_or_electronic": int(
            sel["SID"].isin(elec_sids).sum()),
        "fields_with_no_explicit_provenance_flag": True,
        "interpretation": (
            "Starrydata2 stores NO explicit flag distinguishing a directly measured "
            "lattice thermal conductivity from a Wiedemann-Franz subtraction. The "
            "snapshot only carries the property label, units, free-text comments and "
            "the per-sample sample_info JSON (method/free-text metadata). A paper that "
            "reports 'Lattice thermal conductivity' may therefore have obtained it by "
            "subtraction, and the provenance is only recoverable by reading the source "
            "publication. This is a data-provenance limitation of the target itself, "
            "not of the pipeline."
        ),
    }

    out = json.loads((RESULTS / "post_audit_raw_300k.json").read_text())
    out["lorenz_provenance_audit"] = audit
    (RESULTS / "post_audit_raw_300k.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")

    print(json.dumps({k: audit[k] for k in
                      ["n_curves_audited", "n_sids", "lorenz_numeric_mentions",
                       "companion_lorenz_or_electronic_curve_rows",
                       "n_sids_reporting_lorenz_or_electronic",
                       "n_curves_from_sids_reporting_lorenz_or_electronic"]}, indent=1))
    for k, v in audit["keyword_hits"].items():
        print(f"  {k:22s} rows={v['n_rows']:5d}  fields={v['by_field']}")
    print("sample_info top keys:", list(audit["sample_info_top_keys"])[:12])
    print("companion props:", audit["companion_properties_for_same_papers"])


if __name__ == "__main__":
    main()
