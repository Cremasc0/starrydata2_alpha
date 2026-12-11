# AUDIT FIX SUMMARY — starrydata2_alpha

Post-audit remediation record, 2026-12-11. Responds to an external technical code review
of the published repository. **The archived holdout was not regenerated, not refitted and
not re-selected on**, and no numeric field of `results/holdout_report.json` changed
(verified bit-for-bit in §5). Everything below is a *post-audit diagnostic*, never a fresh
blind result.

---

## 1. Verdict: Track B is real, with a measurable but small coupling inflation

The review's central objection was correct in principle: `kappa_L_300K` was obtained by
evaluating the 300–700 K OLS line at 300 K, so the Track B feature and the target
`alpha = -slope` shared the same regression noise. The audit replaced it with a
**directly measured, unfitted** anchor (nearest measured point strictly inside
`[290, 315] K`) and re-ran everything on the frozen dev folds.

**Anchor quality.** 4,494 raw curves carry a point in the window; dev coverage **70.4 %**
(1,554 / 2,209 rows), archived-holdout coverage **74.4 %** (293 / 394). The chosen point
sits a median **1.9 K** from 300 K (p95 = 10.4 K). OLS-derived vs raw:
**Pearson r = 0.985, Spearman rho = 0.984, MAE = 0.022 dex, median |Δκ| = 2.5 %.**

| Setting | Anchor | Target | n | Track A gain | Track B gain | Lift over A |
|---|---|---|---|---|---|---|
| Check A | OLS 300 K | α (300–700 K) | 1,554 | +15.00 % | +21.66 % | +6.66 pts |
| **Check A** | **raw 290–315 K** | α (300–700 K) | 1,554 | +15.00 % | **+20.06 %** | **+5.05 pts** |
| **Check B** | **raw 290–315 K** | **α (350–700 K, zero overlap)** | 1,444 | +13.16 % | **+19.59 %** | **+6.43 pts** |

**Verdict: `PARTIAL_COUPLING_INFLATION`.**
The raw anchor retains **75.9 %** of the OLS lift on Check A (5.05 of 6.66 points; the
pre-registered `SIGNAL_SURVIVES` bar was 80 %), so part of the published Track B advantage
was fit-sharing — worth **0.0045 MAE**. Under the strict zero-overlap Check B (anchor
`[290, 315] K`, target `[350, 700 K]`, no shared data points, target–original α
correlation 0.982) the law retains **96.5 %** of its lift, so the decoupled signal is real.

**The symbolic collapse is not a coupling artefact.** On the 293 holdout rows that have a
raw anchor, the frozen formula scores MAE **0.2462** (raw) vs **0.2467** (archived OLS) —
Δ = **−0.0005**. The Sn-Te level error and the 45 % variance compression reported in
`POSTMORTEM.md` are properties of the law, not of the 300 K definition. LightGBM loses
0.0142 MAE on the same rows, split by a same-rows control into **0.0093** anchor effect and
**0.0049** training-set-size effect.

The frozen symbolic formula was also re-fitted (constants only) inside the 5 dev folds on
the raw anchor: Check A MAE 0.2279 (gain +19.14 %, vs 0.2264 / +19.70 % with frozen
constants), Check B MAE 0.2347 (+18.33 % vs 0.2322 / +19.23 %).

Post-hoc holdout scoring (explicitly not blind, no re-selection): raw anchor with a Track A
fallback on the 101 uncovered holdout rows moves the frozen formula from +9.5 % to
**+10.4 %** (+0.95 pts) and LightGBM from +23.1 % to **+21.2 %** (−1.89 pts, MAE 0.2222;
without the Track A fallback, routing 101 uncovered rows through trees trained on 0 `NaN`s
previously gave +17.4 % / −5.71 pts).

## 2. PySR stability: performance is stable, the equation is not

3 seeds (42 / 43 / 44) on the decoupled Track B-Raw dev set, `niterations=600`,
`populations=20`, `population_size=36`, `maxsize=12`, 300 s cap, 100 % OOF coverage
asserted in every run.

| Seed | ops | dev OOF MAE | R² | gain | variables |
|---|---|---|---|---|---|
| 42 | 11 | 0.2362 | 0.240 | +16.20 % | Tm_kK, gamma_M, log10_k300 |
| 43 | 12 | 0.2362 | 0.250 | +16.20 % | Tm_kK, gamma_M, log10_k300 |
| 44 | 12 | 0.2281 | 0.268 | +19.09 % | Tm_kK, M_100, gamma_M, log10_k300 |

**MAE 0.2335 ± 0.0038** (range 0.2281–0.2362; train-mean baseline 0.2819). Three different
algebraic forms, identical variable set `{Tm_kK, gamma_M, log10_k300}` in all seeds, and
identical signs (α rises with κ(300 K), falls with mass disorder and melting temperature).

**Determinism boundary:** the PySR *search* is stochastic across seeds/machines/thread
counts; constant refitting, holdout scoring and figure replay are deterministic. The
published holdout result therefore belongs to the *family* of laws built on
{Tm, γ, κ(300 K)} — not to one exact expression.

## 3. Lorenz-number provenance: no flag exists in the source

Audited all metadata / comment / method / property columns for the 3,380 filtered curves
(775 papers): curves (`prop_x`, `prop_y`, `unit_x`, `unit_y`, `comments`, `figure_name`,
`project_names`, `DOI`) and samples (`sample_name`, `composition_details`,
`sample_info` — the per-sample method JSON).

| Signal | Count | Where |
|---|---|---|
| explicit "Wiedemann" / "Franz" | 20 curves | `sample_info.ThermalMeasurement.comment` |
| "estimated / assumed / calculated" | 76 curves | same free-text field |
| numeric Lorenz number (`L = …`) | 0 | — |
| papers also reporting `Electronic thermal conductivity` | 65 papers (262 audited curves; 347 companion curves) | companion curves |
| `DataType` | Experiment 2,709 · Reference 35 · empty 7 · unknown 1 | `sample_info.DataType` |

**Finding:** Starrydata2 stores no field distinguishing a directly measured lattice
thermal conductivity from a Wiedemann–Franz subtraction. The technique is only recoverable
from free text — e.g. *"κ = Cp·λ·ρ; κe via Wiedemann–Franz (L = (1.5 + e^(−|…)"* — and at
least **262 / 3,380 audited curves** (across **65 / 775 papers**, reporting 347 companion
electronic-conductivity curves) come from papers that had an electronic contribution available
to subtract. This is a provenance limitation of the source data, disclosed in the README
and POSTMORTEM; it cannot be resolved without reading the 775 source papers.

## 4. Path scrub

Three absolute paths were present, all in prose, all replaced with repo-relative paths:

| File | Before | After |
|---|---|---|
| `ACTION_REQUIRED.md` | `Project root: <home>\Documents\…\starrydata2_alpha` | `Project root: the repository root (… cd starrydata2_alpha)` |
| `ACTION_REQUIRED.md` | `cd <home>\Documents\…\starrydata2_alpha` | `cd starrydata2_alpha` |
| `POSTMORTEM.md` | `cd <home>\Documents\…\starrydata2_alpha` | `cd starrydata2_alpha` |

No script wrote absolute paths (all use `Path(__file__).resolve().parents[1]`).

## 5. Integrity verification

`scripts/check_no_local_paths.py` — a CI-style gate, run and **passing**:

```
[1] scanned 47 text files -> 0 absolute-path / username leaks
[2] archived holdout numeric fingerprint -> UNCHANGED
[3] make_figures.py exit 0; replay lines=3 with |delta|=0.00e+00 -> 3
RESULT: PASSED  (0 path leaks, 0 numeric drift, 0.0e+00 replay fidelity)
```

* The holdout fingerprint compares all 5 models × MAE/RMSE/R², the 394 row count, the 12
  fallback rows and the 3 per-family `n` values against the archived values, with exact
  float equality.
* `make_figures.py` replay: symbolic / Ridge / LightGBM against
  `results/holdout_report.json` at **|Δ| = 0.0e+00** for all three.
* `figures/*.png` and `results/postmortem_stats.json` regenerated byte-identically, so they
  do not appear in `git status`.
* No `git push`, `git reset`, `git filter-repo` or history rewrite was performed.

## 6. Files ready for `git status` review

**Modified (3):**

```
ACTION_REQUIRED.md      path scrub only (2 lines)
POSTMORTEM.md           +60 lines: "Post-Audit Sensitivity & Decoupling Checks" section
README.md               +212 lines: scope/caveat block, post-audit section, attribution
```

**Added (6):**

```
scripts/audit_raw_300k_coupling.py     Task 1 — OLS decoupling (Check A / Check B)
scripts/audit_pysr_multiseed.py        Task 2 — 3-seed PySR stability (dev only)
scripts/audit_lorenz_provenance.py     Task 3 — Wiedemann-Franz provenance scan
scripts/check_no_local_paths.py        Task 4 — path-leak + replay-fidelity gate
results/post_audit_raw_300k.json       Task 1 + Task 3 outputs
results/post_audit_multiseed.json      Task 2 outputs
AUDIT_FIX_SUMMARY.md                   this file
```

**Unchanged (verified):** `data/splits.json`, `data/locked_holdout.parquet`,
`data/dev_starrydata_alpha.parquet`, `results/holdout_report.json`, `results/*.npy`,
`figures/*.png`.

## 7. Honest bottom line

The Track B signal survives decoupling: roughly **76 %** of the published lift on the
matched-window check and **96 %** on the strict zero-overlap check, at a cost of
0.0045 MAE. The published `+21.0 %` dev figure should be read as **≈ +20 %** once the
OLS coupling is removed, and the `+9.5 %` blind holdout remains the only honest
out-of-family number. What the audit does **not** rescue is the equation itself: three
seeds give three different algebraic forms at the same accuracy, so the defensible claim
is a *family* of laws on {Tm, γ, κ(300 K)} at OOF MAE ≈ 0.23, not a single closed form.
