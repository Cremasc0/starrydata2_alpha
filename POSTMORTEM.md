# POST-MORTEM — why the symbolic law lost 11 points on the blind holdout

**Experiment frozen 2026-12-11.** The holdout was scored once
(`results/holdout_report.json`, 00:44:22). Nothing in this document refits,
re-tunes or re-selects anything.

> **Replay disclosure.** The unseal run stored aggregate metrics only. To break the
> scores down per family and per row, `scripts/make_figures.py` re-instantiates the
> Track B law from its frozen constants and re-runs Ridge / LightGBM with *exactly*
> the hyper-parameters, seed and feature matrix (`sel["features"]` — the 4 PySR-selected
> features, fit on all 2,209 dev rows, vs. all 9 `COLS_B` features on 2,124 rows in Dev CV)
> used at unseal time. The replay is asserted against the stored report before use and
> matches to **|Δ| = 0.0e+00** on MAE for all three. No model selection follows from it.

---

## 1. Scoreboard: what happened between dev and holdout

| Model | Dev CV MAE | Dev gain | **Holdout MAE** | **Holdout gain** | Δ gain |
|---|---|---|---|---|---|
| α ≡ 1.0 (classical Umklapp) | 0.3349 | −17.5 % | 0.3034 | −7.6 % | — |
| dev train-mean | 0.2851 | 0.0 % | 0.2821 | 0.0 % | — |
| Ridge | 0.2446 | +14.2 % | 0.2729 | +3.3 % | −10.9 pts |
| **PySR symbolic (10 ops)** | **0.2253** | **+21.0 %** | **0.2553** | **+9.5 %** | **−11.5 pts** |
| LightGBM | 0.2116 | +25.8 % | 0.2169 | +23.1 % | −2.7 pts |

Holdout R²: symbolic **0.163**, LightGBM **0.339**, Ridge 0.073.
The symbolic law halved its advantage; the tree barely moved. Everything below is
about *why*.

## 2. Per-family MAE, sorted by worst symbolic error (n = 394)

| Unseen family | n | α ≡ 1.0 | train-mean | Ridge | **PySR symbolic** | **LightGBM** |
|---|---|---|---|---|---|---|
| **Sn-Te** | 185 | 0.2933 | 0.2418 | 0.3310 | **0.2994** | 0.2310 |
| **Pb-Te** | 132 | 0.2870 | 0.3837 | 0.2648 | **0.2580** | 0.2379 |
| **Bi-Cu-O-Se** | 77 | 0.3558 | 0.2046 | 0.1471 | **0.1446** | 0.1470 |

The whole failure lives in one row: **Sn-Te, 47 % of the holdout, where the
symbolic law (0.299) is worse than the constant α ≡ 1 (0.293) and worse than
simply predicting the dev mean (0.242).** On Bi-Cu-O-Se the law is as good as
LightGBM (0.145 vs 0.147). Pb-Te is a modest loss (0.258 vs 0.238).

## 3. Prediction range: no explosion — the opposite

| | min | max | mean | sd |
|---|---|---|---|---|
| **Actual α** (holdout) | 0.264 | **2.029** | 0.908 | 0.348 |
| PySR symbolic | 0.540 | **1.279** | 0.937 | 0.155 |
| LightGBM | 0.538 | 1.346 | 0.855 | 0.166 |

No `NaN`, no `inf`, no negative α, no positive blow-up: the exponential form stayed
inside its trained box (max predicted 1.28 against a training ceiling near 2.5).
The failure mode is **variance collapse, not extrapolation blow-up** — predicted sd
is **45 %** of actual sd (LightGBM: 48 %, so compression is not unique to SR).
Correlation with the truth: symbolic **0.414**, LightGBM **0.618**.

Per family the collapse is total, and the collapsed level is wrong in
*opposite directions*:

| Family | actual mean ± sd | symbolic mean ± sd | bias | symbolic R² | LightGBM bias |
|---|---|---|---|---|---|
| Sn-Te | 0.849 ± 0.314 | 1.028 ± **0.078** | **+0.178** | −0.221 | +0.034 |
| Pb-Te | 1.136 ± 0.330 | 0.973 ± **0.067** | **−0.163** | −0.030 | −0.176 |
| Bi-Cu-O-Se | 0.660 ± 0.197 | 0.658 ± **0.040** | −0.002 | +0.011 | −0.052 |

Within a single family the law has essentially no discriminating power
(sd 0.04–0.08 against an actual sd of 0.20–0.33). It behaves as a constant, and
constants cannot rank.

## 4. Track B formula vs Track A fallback

| Subset | rows | MAE |
|---|---|---|
| Scored with the Track B law (300 K anchor present) | **382** | 0.2550 |
| Scored with the Track A fallback (no anchor) | **12** | 0.2648 |
| All holdout rows | 394 | 0.2553 |

Fallback rows: Sn-Te 6, Pb-Te 4, Bi-Cu-O-Se 2. The fallback is 0.010 MAE worse than
the primary law, so it contributes almost nothing to the 11-point drop — and it
under-predicts the anchor-less rows (mean 0.934 vs actual 1.115).

## 5. Diagnosis, in plain English

**1. Three families means three intercepts, and intercepts dominate MAE.**
The holdout families sit at ᾱ = 0.66, 0.85 and 1.14. Any model that misplaces a
family's *level* by ±0.17 pays ≈ 0.16 MAE for that family no matter how well it
ranks inside it. The symbolic law misplaces its two biggest families by +0.178 and
−0.163. LightGBM nails Sn-Te (+0.034) and only misses Pb-Te (−0.176, as badly as
SR), but ranks far better (corr 0.62 vs 0.41), which is enough to hold +23 %.

**2. Dev did not lie — the pooled metric changed meaning.**
The dev number was measured out-of-group across **80** families. Family-level
offsets were zero-mean over 80 groups and cancelled in the pooled MAE, leaving the
model credit for the trend it does capture. With **3** groups they no longer
cancel; the pooled metric becomes an intercept error. +21 % and +9.5 % are the same
model scored on two very different bets, not evidence of leakage.

**3. The exponential form is a global amplitude with a saturating shape.**
`α = κ(300 K)^0.217 · exp(−0.557 γ) · exp(−0.954 (0.742 T̃ − Δχ)²)`:
inside one chemical family `T̃`, `Δχ` and `γ` vary so little that the Gaussian
factor is pinned near its ridge, leaving only κ(300 K)^0.217 — and a 0.217 power
squashes even a 2× conductivity difference into 1.16×. The law was calibrated to
place the *mean level* of the 80 training families; it has no mechanism to learn a
new family's intercept.

**4. LightGBM paid the same compression but not the same bias — aided by dev telluride neighbors.**
It compresses to 48 % of the actual spread — nearly identical to SR's 45 % — but it
maps composition to level far more flexibly, so its collapsed band lands in the
right place for the family that dominates the holdout. Notably, because `family_of()`
thresholds at 5 at.% and union-find used strict `L1 < 0.02`, `dev` still contains
82 `{Sn, Te}` rows and 80 `{Pb, Te}` rows (such as `Mn-Sn-Te` at ᾱ = 0.768, `Sb-Sn-Te`
at ᾱ = 0.779, `Pb-Se-Te` at ᾱ = 0.925, `Bi-O-Se` at ᾱ = 0.778, and `Te*`), with 5 % of
holdout rows sitting within compositional `L1 <= 0.04` (min `L1 = 0.0200`) of a dev row.
Tree splits can use those dev neighbors to localize `Sn-Te`, whereas the 3-constant
symbolic curve cannot adjust per-family intercepts.

**5. What was *not* the cause.** Not target leakage (y-randomisation R² ≈ −0.05), not
the fallback (12 rows, +0.01 MAE), not overflow (no `inf`/`NaN`), and not a lucky dev
split (the dev folds were grouped by family too — though PySR structure discovery ran on
all 5 dev folds combined before refitting constants per fold, making dev OOF gains mildly
optimistic).

## 6. What survives the holdout

* **The physics claim holds.** α ≡ 1.0 is falsified: holdout MAE 0.303, worse than
  the dev mean (0.282). Across all 2,603 compositions the median is α = 0.77,
  **72 %** lie below α = 1.0 and 20 % even below 0.5. Real lattices decay more
  slowly than classical Umklapp theory predicts.
* **The symbolic law still generalises, weakly.** Blind R² 0.163, MAE 0.255 vs 0.273
  (Ridge) and 0.282 (train mean). It is a real but modest predictor, not a null result.
* **The 300 K anchor is the strongest single input.** Without it the best law reached
  +14.9 % on dev; with it, +21.0 % on dev and +9.5 % blind. The anchor is what keeps
  the law above Ridge at all.
* **The compact-law ceiling is real.** A 10-operator closed form reaches roughly
  **40 %** of the boosted tree's blind skill (9.5/23.1). Reaching the tree's level
  needs either a family-level intercept term (which stops being a compact law) or
  more chemically diverse training families.

## 7. Reproduce this audit

```powershell
cd starrydata2_alpha
.\.venv\Scripts\python.exe scripts\make_figures.py      # stats + 3 figures, ~9 s
.\.venv\Scripts\python.exe scripts\_check_report.py     # report/artefact consistency
```

Artefacts: `results/holdout_report.json` (frozen scores) ·
`results/postmortem_stats.json` (every number above) ·
`results/holdout_predictions.npz` (per-row actual / symbolic / Ridge / LightGBM /
family / fallback flag) · `figures/02_holdout_parity.png` (the collapse, visually).

---

# Post-Audit Sensitivity & Decoupling Checks

Added after an external code review. **These are post-audit diagnostics, not a fresh
blind holdout.** The archived holdout was only *scored post hoc* with already-frozen
models; no split, feature, formula or selection was changed. Full tables and the raw
numbers are in [`README.md`](README.md#post-audit-remediation--sensitivity-checks),
`results/post_audit_raw_300k.json` and `results/post_audit_multiseed.json`.

## A. Does §5's diagnosis survive replacing the OLS-derived anchor with a measured one?

The dev-fit feature `κ_L(300 K)` was an OLS evaluation at T = 300 K, i.e. algebraically
coupled to `α = −slope`. A directly measured anchor (nearest point inside
`[290, 315] K`, unfitted) covers 70.4 % of dev and 74.4 % of the holdout and agrees with
the OLS value at r = 0.985 (median |Δκ| = 2.5 %), so the two are near-interchangeable
numerically.

| Setting | n | Track A gain | Track B gain | Lift |
|---|---|---|---|---|
| Check A, OLS anchor | 1,554 | +15.00 % | +21.66 % | +6.66 pts |
| Check A, **raw anchor** | 1,554 | +15.00 % | **+20.06 %** | **+5.05 pts** |
| Check B, **zero-overlap** (raw 290–315 K → α refit on 350–700 K) | 1,444 | +13.16 % | **+19.59 %** | **+6.43 pts** |

**Verdict `PARTIAL_COUPLING_INFLATION`**: 75.9 % of the OLS lift survives the raw anchor on
Check A (just under the 80 % `SIGNAL_SURVIVES` bar), so ~0.0045 MAE of the published
Track B advantage is fit-sharing. Under the strict zero-overlap Check B the lift is 96.5 %
of the OLS value, so the decoupled signal is real.

Crucially for §5's story, **the symbolic collapse is not an artefact of the coupled
anchor**: on the 293 holdout rows that have a raw measurement, the frozen formula scores
MAE 0.2462 (raw anchor) vs 0.2467 (archived OLS anchor) — Δ = −0.0005, i.e. the raw anchor
is marginally *better*. The Sn-Te level error (+0.178) and the 45 % variance compression
are therefore properties of the law itself, not of the 300 K definition. LightGBM, by
contrast, loses 0.0142 MAE on those rows, split by a same-rows control into 0.0093 (anchor
definition) and 0.0049 (smaller training set) — it was leaning harder on the OLS value.
With a Track A fallback on the 101 uncovered holdout rows, post-hoc `lightgbm_raw_anchor`
holds +21.2 % (MAE 0.2222, −1.89 pts vs archived; vs +17.4 % / −5.71 pts without the
fallback).

## B. Is the discovered structure stable across seeds?

Three seeds on the decoupled Track B-Raw dev set (600 iterations, 20 populations × 36,
`maxsize=12`, 300 s cap): dev OOF MAE **0.2362 / 0.2362 / 0.2281** (mean 0.2335 ± 0.0038,
gains +16.2 / +16.2 / +19.1 %), with three *different* algebraic forms but the same
variable set (`Tm_kK`, `gamma_M`, `log10_k300` in all three) and the same signs.

Consequence for this post-mortem: §5 attributes the holdout drop to the *exponential
form's* saturation. The multi-seed result refines that — the *performance* is stable to
~2 % MAE across seeds, but the *specific equation* is not reproducible. The holdout result
therefore belongs to the family of laws built on {Tm, γ, κ(300 K)}, not to the single
expression quoted in §4 of `ACTION_REQUIRED.md`.

## C. What the post-audit pass does **not** change

* The archived holdout numbers (+9.5 % symbolic / +23.1 % LightGBM, MAE 0.2553 / 0.2169)
  are unchanged and remain the only blind measurement in this repository.
* The per-family diagnosis (Sn-Te drives the loss, R² −0.221 there) stands.
* The variance-compression finding (45 % vs 48 %) stands, and is now shown to be
  independent of the anchor definition.
