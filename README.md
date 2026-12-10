# Starrydata2 α — how real lattices decay above the Debye temperature

Can a **compact closed-form equation** predict the exponent α of the high-temperature
lattice-thermal-conductivity power law `κ_L(T) = A·T^(−α)` across chemical families the
model has never seen? And does a cheap room-temperature measurement unlock the answer?

This repository is the complete, audited record of that experiment: data extraction from
Starrydata2, a leakage-audited family split, a 5-fold grouped cross-validation, a bounded
symbolic-regression search, a single blind holdout evaluation, and an honest post-mortem
of where the compact law stopped working.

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
**+9.5 %** (R² 0.163) while a shallow LightGBM holds **+23.1 %** (R² 0.339). The
diagnosis is not overfitting — the dev split was grouped by chemical family — but
**variance collapse with a biased level**: predictions from the exponential form span
only 45 % of the actual spread, and within a single unseen family the law returns a
near-constant (sd 0.04–0.08) that is off by +0.18 for Sn-Te (47 % of the holdout) and
−0.16 for Pb-Te. A boosted tree compresses just as hard (48 %) but lands on the right
level and ranks better (corr 0.62 vs 0.41).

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

Dev column is out-of-group on the 2,124-anchor subset; holdout column is the 394 blind rows.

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

## Repository map

```
ACTION_REQUIRED.md   decision-ready log of the experiment (Phase 0-3B)
POSTMORTEM.md        diagnostic deep-dive on the holdout drop
data/raw/            Starrydata2 snapshot (curves / samples / papers, gzip CSV)
data/dev_*.parquet   audited dev set (2,209 rows)
data/locked_holdout.parquet  blind holdout (394 rows, read-only)
data/splits.json     frozen GroupKFold indices (read-only)
scripts/             phase0 audit, phase1 prep, leakage audit, gate check,
                     finalize, unseal, figures, comparison, consistency check
src/                 feature engineering, PySR driver, protected-expression utils
results/             gate_check, pysr_results_v1/v2, final_formulas_v2,
                     holdout_report, postmortem_stats, holdout_predictions.npz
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

Two virtualenvs, both capped at 6 threads by the scripts themselves: `.venv`
(pymatgen, LightGBM, scikit-learn) and `.venv_sr` (PySR 2.7.3 + Julia, run with
`parallelism="multithreading"`, `procs=0`, 1,200 s cap per track).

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

## Data licence & citation

Starrydata2 data are distributed under **CC BY 4.0**. If you use this repository's
derived data, cite:

1. Y. Katsura, M. Kumagai, T. Mato, et al., *Starrydata: from published plots to shared
   materials data*, Sci. Technol. Adv. Mater. Methods **5**(1), 2506976 (2025).
   <https://doi.org/10.1080/27660400.2025.2506976>
2. The original publications behind each curve (`SID` in the raw snapshot).
