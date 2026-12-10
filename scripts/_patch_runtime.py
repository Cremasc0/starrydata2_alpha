"""Restore the search wall-clock times that the --cv-only re-analysis clobbered.

The values below are the `model.fit` wall-clock times printed by the single
Phase-3B search run (before the fold-mapping fix forced a CV-only re-analysis).
They are recorded here so the provenance is explicit.
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
p = R / "pysr_results_v2.json"
d = json.loads(p.read_text())

SEARCH_RUNTIME = {"A": 72.45443034172058, "B": 63.157124757766724}
for t, v in SEARCH_RUNTIME.items():
    if t in d["tracks"]:
        d["tracks"][t]["runtime_s"] = v
        d["tracks"][t]["runtime_source"] = "search run stdout (model.fit wall clock)"
d["note_runtime"] = ("runtime_s is the PySR model.fit wall-clock time from the "
                     "search run; the cross-fold re-analysis (--cv-only) is "
                     "excluded. Both runs terminated well before the 1200 s cap.")
p.write_text(json.dumps(d, indent=2), encoding="utf-8")
print({t: d["tracks"][t]["runtime_s"] for t in d["tracks"]})
