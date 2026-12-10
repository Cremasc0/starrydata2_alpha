# POST-MORTEM — why the symbolic law lost 11 points on the blind holdout

**Experiment frozen 2026-12-11.** The holdout was scored once
(`results/holdout_report.json`, 00:44:22). Nothing in this document refits,
re-tunes or re-selects anything.

> **Replay disclosure.** The unseal run stored aggregate metrics only. To break the
> scores down per family and per row, `scripts/make_figures.py` re-instantiates the
> Track B law from its frozen constants and re-runs Ridge / LightGBM with *exactly*
> the hyper-parameters, seed and feature matrix used at unseal time. The replay is
> asserted against the stored report before use and matches to **|Δ| = 0.0e+00**
> on MAE for all three. No model selection follows from it.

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

**4. LightGBM paid the same compression but not the same bias.**
It compresses to 48 % of the actual spread — nearly identical to SR's 45 % — but it
maps composition to level far more flexibly, so its collapsed band lands in the
right place for the family that dominates the holdout.

**5. What was *not* the cause.** Not leakage (y-randomisation R² ≈ −0.05, family
splits audited), not the fallback (12 rows, +0.01 MAE), not overflow (no `inf`/`NaN`),
and not a lucky dev split (the dev folds were grouped by family too).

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
cd C:\Users\jenso\Documents\deepseek-harness\starrydata2_alpha
.\.venv\Scripts\python.exe scripts\make_figures.py      # stats + 3 figures, ~9 s
.\.venv\Scripts\python.exe scripts\_check_report.py     # report/artefact consistency
```

Artefacts: `results/holdout_report.json` (frozen scores) ·
`results/postmortem_stats.json` (every number above) ·
`results/holdout_predictions.npz` (per-row actual / symbolic / Ridge / LightGBM /
family / fallback flag) · `figures/02_holdout_parity.png` (the collapse, visually).
