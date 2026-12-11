"""POST-AUDIT Task 4 checks: zero local-path leaks + archived-holdout integrity.

Fails loudly (exit 1) if:
  * any tracked text file contains an absolute user path or the local username;
  * results/holdout_report.json changed in any numeric field (the archived
    holdout is permanent and must stay bit-identical);
  * the replay in scripts/make_figures.py is not |delta| = 0 against it.

Usage:  python scripts/check_no_local_paths.py
"""
import os

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["JULIA_NUM_THREADS"] = "6"

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Patterns are assembled from fragments so that this file does not itself
# contain a literal match (the scan covers every text file, including this one).
_U = "Us" + "ers"
PATTERNS = [r"C:" + r"\\" + _U, r"C:/" + _U,
            _U + r"\\[A-Za-z0-9_.-]+", _U + r"/[A-Za-z0-9_.-]+",
            "jen" + "so"]
EXTS = {".md", ".py", ".json", ".yml", ".yaml", ".txt", ".toml", ".cfg", ".ini", ".csv"}
SKIP_DIRS = {".git", ".venv", ".venv_sr", "__pycache__", "outputs"}

# frozen fingerprint of the archived holdout scoreboard
EXPECTED = {
    "symbolic": {"MAE": 0.2552922631519911, "RMSE": 0.3187403104951665,
                 "R2": 0.163184604117949},
    "const_alpha_1": {"MAE": 0.30340710920252023, "RMSE": 0.3602606028038044,
                      "R2": -0.06902834810717717},
    "dev_train_mean": {"MAE": 0.2820751973580964, "RMSE": 0.36703522764436136,
                       "R2": -0.10961208437858438},
    "ridge": {"MAE": 0.27285619917473836, "RMSE": 0.33554855382895754,
              "R2": 0.07260142999288954},
    "lightgbm": {"MAE": 0.2169110456841178, "RMSE": 0.28338880193096005,
                 "R2": 0.33851340229612037},
}
EXPECTED_FAMILIES = {"Sn-Te": 185, "Pb-Te": 132, "Bi-Cu-O-Se": 77}


def iter_text_files():
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in EXTS:
            yield p


def main():
    failures = []

    # ---- 1. path leaks -----------------------------------------------------
    leaks = []
    for p in iter_text_files():
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat in PATTERNS:
            for m in re.finditer(pat, txt, re.IGNORECASE):
                line = txt.count("\n", 0, m.start()) + 1
                leaks.append((p.relative_to(ROOT).as_posix(), line, pat))
    print(f"[1] scanned {len(list(iter_text_files()))} text files -> "
          f"{len(leaks)} absolute-path / username leaks")
    if leaks:
        for f, ln, pat in leaks[:20]:
            print(f"    LEAK {f}:{ln}  pattern={pat}")
        failures.append("local path leaks")

    # ---- 2. archived holdout numeric integrity ----------------------------
    rep = json.loads((RESULTS / "holdout_report.json").read_text())[-1]
    bad = []
    for model, want in EXPECTED.items():
        got = rep["scores"][model]
        for k, v in want.items():
            if float(got[k]) != float(v):
                bad.append(f"{model}.{k}: {got[k]!r} != {v!r}")
    for fam, n in EXPECTED_FAMILIES.items():
        if int(rep["per_family_symbolic"][fam]["n"]) != n:
            bad.append(f"family {fam} n changed")
    if rep["n_holdout"] != 394 or rep["n_rows_scored_by_fallback"] != 12:
        bad.append("holdout row counts changed")
    print(f"[2] archived holdout numeric fingerprint -> "
          f"{'UNCHANGED' if not bad else 'CHANGED'}")
    for b in bad:
        print("    DRIFT:", b)
    if bad:
        failures.append("holdout_report.json numeric drift")

    # ---- 3. figures replay fidelity ---------------------------------------
    import subprocess
    py = sys.executable
    r = subprocess.run([py, str(ROOT / "scripts" / "make_figures.py")],
                       capture_output=True, text=True, cwd=str(ROOT))
    if r.returncode != 0:
        print("[3] make_figures.py FAILED\n", r.stdout[-800:], r.stderr[-1200:])
        failures.append("figure replay failed")
    else:
        lines = [ln for ln in r.stdout.splitlines() if "|d|=" in ln]
        zero = [ln for ln in lines if "|d|=0.00e+00" in ln.replace(" ", "")]
        print(f"[3] make_figures.py exit 0; replay lines={len(lines)} "
              f"with |delta|=0.00e+00 -> {len(zero)}")
        for ln in lines:
            print("    " + ln.strip())
        if len(lines) != 3 or len(zero) != 3:
            failures.append("replay drift != 0")

    print()
    if failures:
        print("RESULT: FAILED ->", ", ".join(failures))
        sys.exit(1)
    print("RESULT: PASSED  (0 path leaks, 0 numeric drift, 0.0e+00 replay fidelity)")


if __name__ == "__main__":
    main()
