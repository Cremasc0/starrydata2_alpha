# Starrydata2 α — how real lattices decay above the Debye temperature

Can a **compact closed-form equation** predict the exponent α of the high-temperature
lattice-thermal-conductivity power law `κ_L(T) = A·T^(−α)` across chemical families the
model has never seen? And does a cheap room-temperature measurement unlock the answer?

This repository is the complete, audited record of that experiment: data extraction from
Starrydata2, a leakage-audited family split, a 5-fold grouped cross-validation, a bounded
symbolic-regression search, a single blind holdout evaluation, an honest post-mortem of
where the compact law stopped working, and a post-audit sensitivity pass that decouples
the 300 K feature from the fitted target.

---

## Scope, status and how to read the headline numbers

**The holdout is spent.** `data/locked_holdout.parquet` (394 rows, 3 chemical families)
was unsealed exactly once on 2026-12-11 and is now **archived for reproducibility**. It is
never re-scored, never used for selection, and every number derived from it is frozen in
`results/holdout_report.json`.

**The headline score is a composite, not one equation.** The `+9.5 %` holdout figure is
**Track B + Track A composite**: **382 of 394 rows** are scored by the Track B symbolic
law (measured 300 K anchor present) and **12 rows** fall back to the Track A
composition-only law. It is not a single formula applied to a homogeneous feature set.

**The holdout is tiny at the cluster level.** It contains **n = 3 chemical families**, and
`Sn-Te` alone is **47 % of the rows** (185/394). The `+9.5 %` vs `+23.1 %` gap therefore
carries wide cluster-level uncertainty: with 3 clusters a family bootstrap is not
meaningful (3³ = 27 resamples, and the Sn-Te intercept alone moves the pooled MAE by
~0.04). Read the gap as *directional*, not as a calibrated estimate.

**The target itself is selection-biased.** All 2,603 compositions come from curves that
passed **R²(log-log) ≥ 0.95** over 300–700 K. Curves with a bipolar upturn (rising
electronic contribution near the bipolar transition), a phase transition inside the
window, or any non-power-law shape are excluded by construction. The corpus is the subset
of materials with a *clean* power law, and every exponent below describes that subset.

---

## Headline finding

**Real thermoelectric lattices decay far more slowly than classical Umklapp theory
predicts.** Above the Debye temperature, phonon-phonon scattering theory gives α = 1.
Across 2,603 canonical Starrydata2 compositions the median is **α = 0.77**, 72 % sit
below 1.0, and 20 % below 0.5 — the glass-like, strongly anharmonic regime.

![Distribution of the decay exponent](figures/01_alpha_distribution.png)

**What worked.** A 10-operator closed form built on one cheap extra measurement
(`κ_L` at 300 K) beats a linear model and captures the trend:

```
α = κ_L(300 K)^0.217 · exp(−0.557·γ) · exp(−0.954·(0.7416·T̃ − Δχ)²)
    T̃ = T_melt_mix / 1000 K,   γ = Klemens mass-fluctuation disorder,
    Δχ = spread of Pauling electronegativities
```

It reaches **+21.0 %** MAE gain over the training mean out-of-group on dev (R² 0.274).
The physics reads cleanly: the room-temperature conductivity sets the amplitude, mass
disorder damps the exponent (pushing the lattice toward glass-like behaviour), and a
Gaussian ridge in (melting temperature, electronegativity spread) selects the
strongly-anharmonic bond character.

**Where symbolic regression hit its limit.** On the blind holdout the same law drops to
**+9.5 %** (R² 0.163) — scored as a **Track B + Track A composite over 382 + 12 rows** —
while a shallow LightGBM holds **+23.1 %** (R² 0.339). The
diagnosis is not overfitting — the dev split was grouped by chemical family — but
**variance collapse with a biased level**: predictions from the exponential form span
only 45 % of the actual spread, and within a single unseen family the law returns a
near-constant (sd 0.04–0.08) that is off by +0.18 for Sn-Te (47 % of the holdout) and
−0.16 for Pb-Te. A boosted tree compresses just as hard (48 %) but lands on the right
level and ranks better (corr 0.62 vs 0.41). With only three unseen families, this
difference in *level* dominates the pooled metric, so the gap is directional rather than
a precise measurement.

**Bottom line:** the exponent is predictable in trend, not yet in level, by a compact
law; the honest blind skill of 10 operators is about 40 % of a tree's. Full analysis in
[`POSTMORTEM.md`](POSTMORTEM.md).

---

## Data funnel

Source: [Starrydata2](https://starrydata.nims.go.jp/) `ThermoelectricMaterials` snapshot,
GitHub Releases `latest` (build 2026-12-10), CC BY 4.0.

| Stage | Rows | Dropped |
|---|---|---|
| Raw curve rows | 159,914 | — |
| Property is explicitly **lattice** thermal conductivity (not total, not electronic) | 7,083 | 152,831 |
| Temperature unit recognised (K / °C) and x/y arrays parse | 6,901 | 182 |
| ≥ 5 valid points inside 300–700 K | 5,800 | 1,101 |
| ΔT ≥ 150 K and T_max/T_min ≥ 1.4 | 5,669 | 131 |
| Power-law fit quality: R²(log-log) ≥ 0.95 and 0 ≤ α ≤ 2.5 | 3,380 | 2,289 |
| Formula parseable by pymatgen, real elements only | 3,330 curves | 50 |
| **Unique canonical compositions** (alphabetical, 4-dp atomic fractions, median-aggregated) | **2,603** | — |
| → sealed blind holdout (Sn-Te 185, Pb-Te 132, Bi-Cu-O-Se 77) | 394 (15.1 %) | — |
| → dev set | 2,209 | — |
| **Chemical families** total / dev / holdout | **83 / 80 / 3** | — |

Splits are `GroupKFold(5)` by chemical family, frozen in `data/splits.json`.

## Data-integrity catches (each one would have silently inflated the result)

1. **`DummySpecie` placeholder atoms.** pymatgen happily parses journal placeholders
   (`Zd`, `M`, `Gi`, `A`) as zero-oxidation species, so formulas like
   `SnCd0.03Te(ZdS)0.01` were being canonicalised with a fake element. Fixed by
   validating every species against `Element.is_valid_symbol`; 5 curves dropped.
2. **128 doping-variant boundary leaks.** The original family rule (top-2 elements by
   atomic fraction) flipped family on a 0.5 at.% dopant — `BiCuOSe` variants landed in
   `O-Se` vs `Bi-O` — putting near-identical compositions on both sides of a fold.
   Replaced with the full ≥5 at.% element set plus a union-find merge of compositions
   within L1 < 0.02; residual leaks fell from 128 pairs to **2 boundary pairs** out of
   2,603.
3. **Out-of-fold subset coverage bug.** The first Phase-3B Track B pass reported R² 0.342
   — but only 442 of 2,124 rows had produced a finite out-of-fold prediction, because a
   subset fold-remap used `np.isin` positions instead of subset positions. The CV stage
   now asserts full fold coverage, records `oof.coverage`, and the verdict logic rejects
   any candidate below 99 %. All reported Track B numbers are post-fix at 100 % coverage.

## Scoreboard — dev CV vs blind holdout

Dev column is out-of-group on the 2,124-anchor subset (9 `COLS_B` features for Ridge and
LightGBM); holdout column is the 394 blind rows (where `unseal_holdout.py` fit Ridge and
LightGBM on all 2,209 dev rows using only PySR's 4 selected features `Tm_kK`, `dchi`,
`gamma_M`, `log10_k300`).

| Model | Dev MAE | Dev gain | **Holdout MAE** | **Holdout gain** | Holdout R² |
|---|---|---|---|---|---|
| α ≡ 1.0 (classical Umklapp) | 0.3349 | −17.5 % | 0.3034 | −7.6 % | −0.069 |
| dev train-mean | 0.2851 | 0.0 % | 0.2821 | 0.0 % | −0.110 |
| Ridge | 0.2446 | +14.2 % | 0.2729 | +3.3 % | +0.073 |
| **PySR symbolic (10 ops)** | **0.2253** | **+21.0 %** | **0.2553** | **+9.5 %** | **+0.163** |
| LightGBM (shallow) | 0.2116 | +25.8 % | **0.2169** | **+23.1 %** | **+0.339** |

Y-randomisation audit: R² = −0.05 / −0.06 (no target leakage).

### Blind holdout parity

![Holdout parity](figures/02_holdout_parity.png)

### Where the symbolic law breaks

![Per-family holdout error](figures/03_holdout_per_family.png)

Per-family holdout MAE — the entire loss is concentrated in Sn-Te, where the compact law
is worse than predicting the mean:

| Unseen family | n | α ≡ 1.0 | train-mean | Ridge | PySR | LightGBM |
|---|---|---|---|---|---|---|
| Sn-Te | 185 | 0.293 | 0.242 | 0.331 | **0.299** | 0.231 |
| Pb-Te | 132 | 0.287 | 0.384 | 0.265 | **0.258** | 0.238 |
| Bi-Cu-O-Se | 77 | 0.356 | 0.205 | 0.147 | **0.145** | 0.147 |

---

## Post-Audit Remediation & Sensitivity Checks

Added after an external code review of the published repository. Everything in this
section is a **post-audit diagnostic**, never a fresh blind holdout. Raw results:
[`results/post_audit_raw_300k.json`](results/post_audit_raw_300k.json) and
[`results/post_audit_multiseed.json`](results/post_audit_multiseed.json). The archived
holdout was only *scored post hoc* with already-frozen models; nothing was re-selected.

### 1. Is the Track B signal real, or an artefact of the OLS fit?

`kappa_L_300K` was originally obtained by evaluating the 300–700 K OLS line at 300 K, so
the Track B feature and the target `α = −slope` share the same regression noise. The audit
re-extracts a **directly measured, unfitted** anchor: the measured point closest to 300 K
strictly inside `[290, 315] K`.

Coverage of that raw anchor: **70.4 % of dev** (1,554/2,209) and **74.4 % of the holdout**
(293/394); the selected point sits a median 1.9 K from 300 K (p95 = 10.4 K). The OLS value
tracks the raw measurement closely — Pearson r = 0.985, Spearman ρ = 0.984, MAE = 0.022
dex, median |Δκ| = 2.5 % — so the coupling is real but numerically small.

| Setting | Anchor feature | Target | n | Track A LGB gain | Track B LGB gain | Lift |
|---|---|---|---|---|---|---|
| published subset (context) | OLS 300 K | α (300–700 K) | 2,124 | +15.0 % | +25.8 % | +10.8 pts |
| **Check A** | OLS 300 K | α (300–700 K) | 1,554 | +15.00 % | +21.66 % | +6.66 pts |
| **Check A** | **raw 290–315 K** | α (300–700 K) | 1,554 | +15.00 % | **+20.06 %** | **+5.05 pts** |
| **Check B — zero overlap** | **raw 290–315 K** | **α (350–700 K)** | 1,444 | +13.16 % | **+19.59 %** | **+6.43 pts** |

Check B is the gold standard: the anchor uses only `[290, 315] K`, the target is refitted
only on `[350, 700] K` (≥ 4 points, `R² ≥ 0.95`), and **no data point is shared**. The
disjoint target correlates 0.982 with the original α, confirming it measures the same
physics.

**Verdict: `PARTIAL_COUPLING_INFLATION`.** The raw anchor retains **75.9 %** of the OLS
lift on Check A (5.05 of 6.66 points; the pre-registered `SIGNAL_SURVIVES` bar is 80 %),
so part of the published Track B advantage is fit-sharing. The effect is small
(**0.0045 MAE**), and under the strict zero-overlap Check B the law retains **96.5 %** of
its lift (6.43 of 6.66 points) — the decoupled signal is real.

The frozen symbolic formula is essentially anchor-agnostic: on the 293 holdout rows that
possess a raw anchor its MAE is **0.2462** with the raw anchor vs **0.2467** with the
archived OLS anchor (**Δ = −0.0005**, marginally better). LightGBM loses 0.0142 MAE on the
same rows, decomposed by a control (same 1,554 training rows, OLS anchor) into **0.0093**
from the anchor definition and **0.0049** from the smaller training set.

Post-hoc holdout scoring (explicitly **not blind**, no model re-selected): with the raw
anchor and a Track A fallback on the 101 missing-anchor holdout rows, the frozen formula
moves from the archived +9.5 % to **+10.4 %** (+0.95 pts) and LightGBM moves from +23.1 %
to **+21.2 %** (−1.89 pts, MAE 0.2222; vs +17.4 % / −5.71 pts without the Track A
fallback), reflecting anchor coverage and smaller training-set size rather than a physical
failure.

### 2. Is the discovered structure stable across PySR seeds?

Multithreaded PySR under a wall-clock timeout is stochastic across seeds and machines, so
the single Phase-3B run is a point estimate, not a fixed structure. Three seeds
(42 / 43 / 44) were re-run on the decoupled Track B-Raw dev set: `niterations=600`,
`populations=20`, `population_size=36`, `maxsize=12`, 300 s cap per seed.

| Seed | ops | dev OOF MAE | R² | gain vs train-mean | discovered formula |
|---|---|---|---|---|---|
| 42 | 11 | 0.2362 | 0.240 | +16.20 % | `0.02831·(x8 − x0² − x6 + 6.186)²` |
| 43 | 12 | 0.2362 | 0.250 | +16.20 % | `(2.4197 − x0)/(x6 + exp(−1.2418·x8) + 0.9256)` |
| 44 | 12 | 0.2281 | 0.268 | +19.09 % | `sqrt(exp(x1·x8)/(x0⁴ + exp(x6)))` |

(`x0 = Tm_kK`, `x1 = M_100`, `x6 = gamma_M`, `x8 = log10 κ_raw(300 K)`.)
MAE **0.2335 ± 0.0038** (range 0.2281–0.2362; train-mean baseline 0.2819). All three seeds
agree on the **variables** — `Tm_kK`, `gamma_M`, `log10_k300` in every run (seed 44 adds
`M_100`) — and on the **signs**: α rises with κ(300 K), falls with mass disorder and with
melting temperature. They disagree on the **algebraic structure**: three different forms,
none identical.

**Interpretation:** the *performance* and the *physics* are stable to ≈2 % MAE; the
*equation* is not. A claim of the form "the law is exactly this expression" is not
supported — the defensible statement is "laws built from {Tm, γ, κ(300 K)} reach
OOF MAE ≈ 0.23 on the decoupled dev set".

**Determinism boundary.** The PySR *search* is stochastic (seed/machine/thread-count
sensitive). Everything downstream — constant refitting inside the frozen folds, the
archived holdout scoring, and the figure replay — is deterministic and verified at
**|Δ| = 0.0e+00 MAE** by `scripts/check_no_local_paths.py`.

### 3. Is `κ_L` measured, or Wiedemann–Franz subtracted?

The snapshot carries **no explicit provenance flag**. Inspected: the curves table
(`prop_x`, `prop_y`, `unit_x`, `unit_y`, `comments`, `figure_name`, `project_names`, `DOI`)
and the samples table (`sample_name`, `composition_details`, `sample_info` — the
per-sample method JSON). Across the 3,380 audited curves (775 papers):

| Signal | Count | Where |
|---|---|---|
| explicit "Wiedemann"/"Franz" mention | **20 curves** | `sample_info.ThermalMeasurement.comment` free text |
| "estimated / assumed / calculated" | 76 curves | same free-text field |
| numeric Lorenz number (`L = …`) | 0 | — |
| papers also reporting `Electronic thermal conductivity` | **65 papers (262 audited curves; 347 companion curves)** | companion curves |
| `DataType` flag | Experiment 2,709 · Reference 35 · empty 7 · unknown 1 | `sample_info.DataType` |

Example of the free text found: *"κ = Cp·λ·ρ; κe via Wiedemann–Franz (L = (1.5 + e^(−|…)"*.

**Conclusion:** the snapshot distinguishes *datatype* (experiment vs reference) and records
the thermal-measurement technique, but it does **not** record whether a "Lattice thermal
conductivity" curve was directly measured or obtained by subtracting an electronic
contribution. At least **262 of 3,380 audited curves** (across **65 of 775 papers**, which
report 347 companion electronic-thermal-conductivity curves) come from papers that had an
electronic-thermal-conductivity curve available to subtract, so an unknown fraction of the
target is a derived quantity. This is a provenance limitation of the source data — not
recoverable without reading the 775 source papers — and it bounds how far the exponent can
be read as a pure phonon-anharmonicity observable.

### 4. Known limitations of the published protocol

* **Staged dev iteration (3A → 3B) & in-sample PySR structure discovery.** The upgrade
  changed input normalisation (raw → O(1) dimensionless), added `exp`, set
  `parsimony=0.002` and raised `maxsize` 12 → 14, then selected the ≤12-op form on the
  5 dev folds. Moreover, `src/run_pysr_alpha.py` and `scripts/audit_pysr_multiseed.py`
  searched symbolic structures on the full dev set and refitted only the *free constants*
  inside each fold (not full nested CV), so **dev CV gains are mildly optimistic**. The 15 %
  signal bar itself was pre-registered before Phase 0 and was never moved.
* **Dev vs. holdout baseline asymmetry.** Dev CV benchmarks (`scripts/_bench_subset.py`)
  trained Ridge and LightGBM on all 9 `COLS_B` features over the 2,124-anchor subset, whereas
  `scripts/unseal_holdout.py` trained them on all 2,209 dev rows using only PySR's 4
  selected features (`Tm_kK`, `dchi`, `gamma_M`, `log10_k300`). Even with 4 features,
  LightGBM reached +23.1 % on the holdout.
* **Chemical-family boundary overlap.** Because `family_of()` thresholds at 5 at.% and
  union-find used strict `L1 < 0.02`, the holdout families are not completely isolated
  chemically: `dev` contains 82 `{Sn, Te}` rows and 80 `{Pb, Te}` rows (including
  `Mn-Sn-Te`, `Sb-Sn-Te`, `Pb-Se-Te`, `Bi-O-Se`, and `Te*`), with 5 % of holdout rows
  within compositional `L1 <= 0.04` (min `L1 = 0.0200`) of a dev row.
* **Target selection bias** — only clean 300–700 K power laws enter (see the scope block).
* **Small holdout cluster count** — n = 3 families, Sn-Te = 47 %: the family gap is
  directional, not calibrated.
* **`κ_L` provenance** — see §3: an unknown fraction of targets may be WF-subtracted.
* **PySR structure instability** — see §2: performance is stable, the equation is not.
* **Two-track asymmetry** — Track B requires a room-temperature measurement that 29.6 % of
  dev rows and 25.6 % of holdout rows do not have in the strict `[290, 315] K` window;
  those rows fall back to Track A.

---

## Repository map

```
ACTION_REQUIRED.md   decision-ready log of the experiment (Phase 0-3B)
POSTMORTEM.md        diagnostic deep-dive on the holdout drop + post-audit section
AUDIT_FIX_SUMMARY.md post-audit remediation record (what changed and why)
data/raw/            Starrydata2 snapshot (curves / samples / papers, gzip CSV, CC BY 4.0)
data/dev_*.parquet   audited dev set (2,209 rows)
data/locked_holdout.parquet  archived holdout (394 rows, read-only, SPENT)
data/splits.json     frozen GroupKFold indices (read-only)
scripts/             phase0 audit, phase1 prep, leakage audit, gate check,
                     finalize, unseal, figures, comparison, consistency check,
                     audit_raw_300k_coupling, audit_pysr_multiseed,
                     audit_lorenz_provenance, check_no_local_paths
src/                 feature engineering, PySR driver, protected-expression utils
results/             gate_check, pysr_results_v1/v2, final_formulas_v2,
                     holdout_report, postmortem_stats, holdout_predictions.npz,
                     post_audit_raw_300k.json, post_audit_multiseed.json
figures/             3 x 300 DPI publication figures
logs/                schema audit, prepare report, family leakage audit
```

## Reproduce

```powershell
cd starrydata2_alpha
.\.venv\Scripts\python.exe scripts\phase0_schema_audit.py        # schema audit
.\.venv\Scripts\python.exe scripts\prepare_starrydata_alpha.py   # extraction + splits
.\.venv\Scripts\python.exe scripts\leakage_audit_families.py     # fold-purity audit
.\.venv\Scripts\python.exe scripts\gate_check_alpha.py           # Ridge / LGB / y-rand
.\.venv_sr\Scripts\python.exe src\run_pysr_alpha.py              # bounded SR search
.\.venv\Scripts\python.exe scripts\finalize_formula_v2.py        # freeze constants
.\.venv\Scripts\python.exe scripts\unseal_holdout.py             # one-shot holdout
.\.venv\Scripts\python.exe scripts\make_figures.py               # stats + figures
.\.venv\Scripts\python.exe scripts\_check_report.py              # artefact consistency
```

Post-audit integrity / sensitivity pass (added after external review):

```powershell
.\.venv\Scripts\python.exe scripts\audit_raw_300k_coupling.py    # decouple 300 K from the OLS fit
.\.venv_sr\Scripts\python.exe scripts\audit_pysr_multiseed.py    # 3-seed PySR stability (dev only)
.\.venv\Scripts\python.exe scripts\audit_lorenz_provenance.py    # Wiedemann-Franz provenance
.\.venv\Scripts\python.exe scripts\check_no_local_paths.py       # path-leak + replay-fidelity gate
```

`check_no_local_paths.py` is the CI-style gate: it asserts 0 absolute-path/username
leaks, a bit-identical numeric fingerprint for `results/holdout_report.json`, and a
`|Δ| = 0.0e+00` figure replay.

Two virtualenvs, both capped at 6 threads by the scripts themselves: `.venv`
(`requirements.txt`: pymatgen, LightGBM, scikit-learn, ...) and `.venv_sr`
(`requirements-sr.txt`: PySR 2.7.3 + Julia, run with `parallelism="multithreading"`,
`procs=0`, 1,200 s cap per track).

## Scope and honesty notes

* The holdout was unsealed **once**. All post-unseal work is descriptive
  (`make_figures.py`); no model, split, feature or formula was changed afterwards.
* Per-family holdout breakdowns required per-row predictions that the unseal run did
  not persist, so `make_figures.py` replays Ridge and LightGBM with the identical
  frozen configuration. The replay matches the stored report to |Δ| = 0 on MAE; the
  fidelity gate aborts the script otherwise.
* "Families" are an analytical construct (≥5 at.% element set + near-identical merge),
  not a crystallographic classification.
* The exponents come from OLS fits over 300–700 K only; materials whose power law is not
  clean in that window were discarded, which biases the corpus toward well-behaved
  samples.
* `scripts/prepare_starrydata_alpha.py` and `src/features_alpha.py` include post-audit
  hardening fixes for future snapshots (Celsius offset mask, inclusive `L1 <= 0.02`
  family merging, and NaN-safe element-weight renormalization), while the archived
  `data/*.parquet` and `data/splits.json` remain frozen from the original one-shot run
  (all 2,603 archived rows have finite elemental properties, and `make_figures.py`
  replays the frozen holdout report to `|Δ| = 0.0e+00`).

## Data licence & attribution

**This repository redistributes Starrydata2 data under CC BY 4.0.** The committed snapshot
(`data/raw/*.csv.gz`, 29.3 MB, retrieved 2026-12-10 from the GitHub Releases `latest`
build) and every derived file (`data/*.parquet`, `data/splits.json`, `logs/*.json`,
`results/*.json`) are provided under the **Creative Commons Attribution 4.0 International
(CC BY 4.0)** licence, inherited from Starrydata2. Redistribution of the raw snapshot is
permitted with attribution; the attribution below is that requirement.

Original data: **Starrydata2**, National Institute for Materials Science (NIMS), Japan —
<https://starrydata.nims.go.jp/> · datasets: <https://github.com/starrydata/starrydata_datasets>
(CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>). Snapshot hashes and row
counts are recorded in `logs/schema_audit.json`.

If you use this repository's data or derived results, cite:

1. Y. Katsura, M. Kumagai, T. Mato, et al., *Starrydata: from published plots to shared
   materials data*, Sci. Technol. Adv. Mater. Methods **5**(1), 2506976 (2025).
   <https://doi.org/10.1080/27660400.2025.2506976>
2. The original publications behind each curve — every raw row carries its `SID` and `DOI`;
   `data/raw/ThermoelectricMaterials_papers.csv.gz` resolves them to full bibliographic
   records.

Code in `scripts/`, `src/` and the analysis text are released alongside under the same
CC BY 4.0 terms.
