"""Physics features for the Starrydata2 alpha target (shared by gate check and PySR).

All descriptors are strictly elemental / composition based (no target leakage).
Missing elemental values are left as NaN here; imputation is done *inside* each
training fold by the model pipelines (SimpleImputer for Ridge, native NaN
handling for LightGBM).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "6")
os.environ.setdefault("JULIA_NUM_THREADS", "6")

import json
import numpy as np
import pandas as pd
from pymatgen.core import Element

TRACK_A = ["mean_mass", "gamma_mass", "delta_r", "mean_chi", "delta_chi",
           "VEC", "p_val_frac", "S_mix_R", "n_elements", "T_melt_mix",
           "mass_density_proxy"]
TRACK_B_EXTRA = ["log10_kappa_300K"]
ALL_FEATURES = TRACK_A + TRACK_B_EXTRA


def _valence_profile(el: Element):
    """(n_valence, p_valence) electrons for an element."""
    es = el.full_electronic_structure
    g, row = el.group, el.row
    if g is None:  # f-block: treat as trivalent rare earth / actinide
        return 3.0, 0.0
    if 3 <= g <= 12:  # d-block: (n-1)d + ns
        d_e = sum(c for n, o, c in es if o == "d" and n == row - 1)
        s_e = sum(c for n, o, c in es if o == "s" and n == row)
        return float(s_e + d_e), 0.0
    s_e = sum(c for n, o, c in es if o == "s" and n == row)
    p_e = sum(c for n, o, c in es if o == "p" and n == row)
    return float(s_e + p_e), float(p_e)


_ELEM_CACHE: dict = {}


def element_props(sym: str) -> dict:
    if sym in _ELEM_CACHE:
        return _ELEM_CACHE[sym]
    el = Element(sym)
    nv, pv = _valence_profile(el)
    r = el.atomic_radius
    r = float(r) if r is not None else np.nan
    if not np.isfinite(r) or r <= 0:
        rc = el.atomic_radius_calculated
        r = float(rc) if rc is not None else np.nan
    mean_r_ionic = None
    d = {
        "mass": float(el.atomic_mass),
        "radius": r,
        "chi": float(el.X) if el.X is not None else np.nan,
        "melt": float(el.melting_point) if el.melting_point is not None else np.nan,
        "nval": nv,
        "pval": pv,
    }
    _ELEM_CACHE[sym] = d
    return d


def parse_canonical(cid: str) -> dict:
    """'Pb0.5000|Te0.5000' -> {'Pb':0.5,'Te':0.5}"""
    out = {}
    for part in str(cid).split("|"):
        i = 0
        while i < len(part) and (part[i].isalpha()):
            i += 1
        sym, frac = part[:i], part[i:]
        out[sym] = float(frac)
    return out


def _weighted_mean(c: np.ndarray, vals: np.ndarray) -> float:
    """Composition-weighted mean, renormalizing over finite element values."""
    m = np.isfinite(vals)
    if not m.any():
        return np.nan
    if m.all():
        return float(np.sum(c * vals))
    w = c[m]
    wtot = float(w.sum())
    if wtot <= 0.0:
        return np.nan
    return float(np.sum(w * vals[m]) / wtot)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cid, k300, ncurves in zip(df["canonical_id"].values,
                                  df["kappa_L_300K"].values,
                                  df["n_curves"].values):
        comp = parse_canonical(cid)
        els = list(comp)
        c = np.array([comp[e] for e in els], dtype=float)
        c = c / c.sum()
        props = [element_props(e) for e in els]

        mass = np.array([p["mass"] for p in props])
        rad = np.array([p["radius"] for p in props])
        chi = np.array([p["chi"] for p in props])
        melt = np.array([p["melt"] for p in props])
        nv = np.array([p["nval"] for p in props])
        pv = np.array([p["pval"] for p in props])

        mean_mass = float(np.dot(c, mass))
        mean_r = _weighted_mean(c, rad)
        mean_chi = _weighted_mean(c, chi)
        dr2 = (_weighted_mean(c, (1.0 - rad / mean_r) ** 2)
               if np.isfinite(mean_r) and mean_r > 0 else np.nan)
        dchi2 = (_weighted_mean(c, (chi - mean_chi) ** 2)
                 if np.isfinite(mean_chi) else np.nan)

        feats = {
            "mean_mass": mean_mass,
            "gamma_mass": float(np.sum(c * (1.0 - mass / mean_mass) ** 2)),
            "delta_r": (np.nan if not np.isfinite(dr2) else float(np.sqrt(dr2))),
            "mean_chi": mean_chi,
            "delta_chi": (np.nan if not np.isfinite(dchi2) else float(np.sqrt(dchi2))),
            "VEC": float(np.dot(c, nv)),
            "p_val_frac": (0.0 if np.dot(c, nv) == 0 else
                           float(np.dot(c, pv) / np.dot(c, nv))),
            "S_mix_R": float(-np.sum(c[c > 0] * np.log(c[c > 0]))),
            "n_elements": float(len(els)),
            "T_melt_mix": _weighted_mean(c, melt),
            "mass_density_proxy": (np.nan if not np.isfinite(mean_r) or mean_r <= 0
                                   else float(mean_mass / (mean_r ** 3))),
            "log10_kappa_300K": (np.nan if k300 is None or not np.isfinite(k300)
                                 or k300 <= 0 else float(np.log10(k300))),
        }
        rows.append(feats)
    X = pd.DataFrame.from_records(rows, columns=ALL_FEATURES)
    return X


def load_dev(path_dev="data/dev_starrydata_alpha.parquet"):
    df = pd.read_parquet(path_dev)
    X = build_features(df)
    y = df["alpha"].to_numpy(dtype=float)
    groups = df["alloy_family"].astype(str).to_numpy()
    return df, X, y, groups
