# ACTION REQUIRED — Starrydata2 lattice-thermal-conductivity decay exponent (α)
### Phase 3B — full-budget PySR on the clean, frozen splits

**STATUS BADGE: `GREEN_LIGHT_FOR_HOLDOUT`** — *closed 2026-12-11 00:44:22: the holdout was unsealed once, scoring symbolic +9.5 % vs LightGBM +23.1 %. The result and its diagnosis are in [`POSTMORTEM.md`](POSTMORTEM.md).*
*Track B now clears the 15 % bar decisively (+21.0 % out-of-group MAE gain, 5/5 folds) and comes within 6.5 % of a boosted tree with a 10-operator closed form. The holdout is worth unsealing.*

Project root: `C:\Users\jenso\Documents\deepseek-harness\starrydata2_alpha`
Phase 0/1 were **not** re-run: the audited `data/dev_starrydata_alpha.parquet` (2,209 rows, 80 families) and the frozen `data/splits.json` were reused as-is.

> **Seal status.** `data/locked_holdout.parquet` (394 rows, families Sn-Te / Pb-Te / Bi-Cu-O-Se) was not read, inspected or scored in this round. No model in this report has ever seen it.

---

## 1. What changed in Phase 3B

| | Phase 3A | Phase 3B |
|---|---|---|
| Input units | raw K, amu, fractions | **O(1) dimensionless**: `Tm_kK = T_melt/1000`, `M_100 = mean_mass/100`, `dr_10 = δr·10`, `dchi`, `VEC`, `p_frac`, `gamma_M`, `S_mix` (+ `log10_k300` for Track B) |
| Search budget | 80 iterations × 18 pops × 33 | **1200 iterations × 24 pops × 40, ncycles 550** |
| Complexity cap | 12 | **14** (best ≤12 and best ≤14 both reported) |
| Operators | `+ − * / , sqrt, square, log` | `+ − * / , sqrt, square, log, exp` (all protected: `log|x|`, `sqrt|x|`, `exp` clipped to ±60) |
| Parsimony | default | 0.002 |
| Constants | 1 least-squares start | **8–12 multi-start** `least_squares`, seeded with the fold solutions when freezing |
| Track B rows | all 2,209 (anchor median-imputed) | **2,124 rows that actually have a 300 K anchor**, plus a scored fallback composite |

## 2. Phase 3A vs Phase 3B — head to head (out-of-group, 5 frozen GroupKFold)

| | 3A best | 3B best | Δ |
|---|---|---|---|
| **Track A** runtime / Pareto size | 10.4 s / 9 | 72.5 s / 13 | 7× budget used |
| Track A formula complexity | 12 ops | 11 ops | — |
| Track A **MAE** | 0.2439 | 0.2440 | +0.0 % |
| Track A **R²** | 0.194 | 0.205 | +0.011 |
| Track A **gain vs train-mean** | +14.92 % | **+14.90 %** | plateau (both just under 15 %) |
| **Track B** runtime / Pareto size | 2.0 s / 10 | 63.2 s / 12 | 31× budget used |
| Track B **MAE** | 0.2458 (all 2,209 rows) | **0.2271** composite over all 2,209 rows (0.2253 on the 2,124 anchor rows) | **−7.6 %** like-for-like |
| Track B **R²** | 0.195 | **0.292** composite (0.274 on the anchor rows) | **+0.097** |
| Track B **gain vs train-mean** | +14.28 % | **+20.77 %** composite (+20.96 % on the anchor rows) | **+6.5 pts** |

**Verdict on the upgrade:** the budget alone did *not* rescue Track A — composition-only information is exhausted at α ≈ 0.244 MAE (14.9 % gain) no matter how many operators or iterations are thrown at it. The bottleneck for Track A is information, not compute. The O(1) normalisation plus the anchor interaction is what unlocked Track B: the search now spends its operators on `log10 κ(300 K)`, which Phase 3A never put on the Pareto front at all.

## 3. Benchmark table — like-for-like (same rows, same folds, same features)

**Track A — composition only, n = 2,209, 8 O(1) features**

| Model | MAE | RMSE | R² | gain vs train-mean |
|---|---|---|---|---|
| Umklapp, α ≡ 1.0 | 0.3374 | 0.4045 | −0.354 | −17.7 % |
| train-mean ᾱ | 0.2867 | 0.3521 | −0.026 | — |
| Ridge | 0.2545 | 0.3208 | 0.148 | +11.2 % |
| LightGBM (shallow) | 0.2277 | 0.2986 | 0.262 | +20.6 % |
| Y-randomisation (Phase 2) | 0.2871 | 0.3567 | −0.053 | −0.1 % |
| PySR 3A (12 ops) | 0.2439 | 0.3121 | 0.194 | +14.9 % |
| **PySR 3B (11 ops)** | **0.2440** | 0.3100 | 0.205 | **+14.9 %** |

**Track B — composition + measured 300 K anchor, n = 2,124, 9 O(1) features**

| Model | MAE | RMSE | R² | gain vs train-mean |
|---|---|---|---|---|
| Umklapp, α ≡ 1.0 | 0.3349 | 0.4016 | −0.345 | −17.5 % |
| train-mean ᾱ | 0.2851 | 0.3514 | −0.030 | — |
| Ridge | 0.2446 | 0.3093 | 0.202 | +14.2 % |
| LightGBM (shallow) | 0.2116 | 0.2792 | 0.350 | +25.8 % |
| PySR 3A (11 ops, anchor imputed) | 0.2458 | 0.3119 | 0.195 | +14.3 % |
| **★ PySR 3B (10 ops)** | **0.2253** | 0.2950 | 0.274 | **+21.0 %** |
| PySR 3B (13 ops) | 0.2244 | 0.2900 | 0.299 | +21.3 % |
| PySR 3B composite (all 2,209 rows) | 0.2271 | 0.2924 | 0.292 | +20.8 % |

Every candidate below is evaluated at **100 % out-of-fold coverage** (a coverage check is now enforced; see §6), refits its constants strictly inside each training split, and passes the bounded-behaviour sweep over the [1st, 99th] percentile box of its inputs.

---

## 4. The deliverable

**Track B, 10 operators, 3 fitted constants** (`GREEN_LIGHT`, selected by the rule *best ≤12-op form within 2 % of the best ≤14-op MAE*):

```
α = sqrt( exp( log10 κ_L(300 K)  −  1.1142·γ  −  1.9070·(0.74165·T̃ − Δχ)² ) )

    with T̃ = T_melt_mix / 1000 K
         γ  = Klemens mass-fluctuation disorder = Σ c_i (1 − M_i / M̄)²
         Δχ = std of the Pauling electronegativities = sqrt( Σ c_i (χ_i − χ̄)² )
```

Equivalently, in physics units:

```
α = κ_L(300 K)^0.217 · exp(−0.5571·γ) · exp(−0.9535·(0.7416·T̃ − Δχ)²)
```

**Physical reading of the three factors**

1. **`κ_L(300 K)^0.217` sets the amplitude.** Materials that already conduct heat well at room temperature decay faster above the Debye temperature. This is the single most valuable input in the whole study: adding it lifts a boosted tree from R² 0.26 → 0.35 and lifts the compact law from 0.20 → 0.27.
2. **`exp(−0.557·γ)` is disorder damping.** Mass-fluctuation scattering flattens the κ(T) slope, i.e. pushes a crystal toward glass-like behaviour with a small exponent. This is the "cage/glass-like" branch of the literature, recovered without being told about it.
3. **`exp(−0.954·(0.742·T̃ − Δχ)²)` is a ridge in (bond stiffness, bond ionicity).** The exponent is largest when the electronegativity spread matches the reduced melting temperature, and collapses when the two are mismatched. `T̃` is the cheap proxy for the Debye scale; `Δχ` is the cheap proxy for bond ionicity/anharmonicity.

Robustness: positives R² in **5/5 folds** (per-fold MAE 0.195 / 0.195 / 0.267 / 0.238 / 0.233), largest relative constant drift across folds **0.092**, dev in-sample MAE 0.2231 vs out-of-group 0.2253 (no overfit), predictions over the percentile box stay in **[0.24, 1.68]**.

**Track A formula (used as the fallback when no 300 K datum exists; 11 ops, 2 constants):**

```
α = 2.0918 − 1.1410 · sqrt( T̃ + S_mix · (p_frac² + γ) )
```

Same qualitative story without the anchor: α falls with melting temperature `T̃`, configurational entropy `S_mix`, p-valence fraction `p_frac` and mass disorder `γ` — i.e. chemically complex, high-entropy, p-rich lattices are the low-exponent, glass-like ones.

**Track B fallback rule** (scored, not assumed): use the Track B law when a 300 K point exists, otherwise the Track A law. 85 of 2,209 dev rows (3.8 %) need the fallback; the composite scores **MAE 0.2271, R² 0.292, +20.8 %** over the full dev set — so the fallback costs only 0.3 pts of gain versus Track B alone.

**Extrapolation caveat, stated plainly.** The selected law is exponential; it is bounded and well-behaved inside the training box but grows fast outside it. α predictions above ~2.8 would be outside anything the dev set supports. Check the holdout prediction range before trusting an extreme value — `results/holdout_report.json` reports it.

---

## 5. Holdout outcome

Unsealed **once** on 2026-12-11 00:44:22 — the experiment is now closed and frozen.

```powershell
cd C:\Users\jenso\Documents\deepseek-harness\starrydata2_alpha
.\.venv\Scripts\python.exe scripts\unseal_holdout.py   # already run, do not repeat
```

| Model | Holdout MAE | Holdout gain | Holdout R² |
|---|---|---|---|
| α ≡ 1.0 | 0.3034 | −7.6 % | −0.069 |
| dev train-mean | 0.2821 | 0.0 % | −0.110 |
| Ridge | 0.2729 | +3.3 % | +0.073 |
| **PySR symbolic (10 ops)** | **0.2553** | **+9.5 %** | **+0.163** |
| LightGBM | **0.2169** | **+23.1 %** | **+0.339** |

The compact law kept roughly 40 % of the tree's blind skill: the exponential form
collapses to 45 % of the actual α spread and misplaces the level of the two biggest
unseen families (Sn-Te +0.18, Pb-Te −0.16). Full diagnosis, per-family tables and the
prediction-range audit are in [`POSTMORTEM.md`](POSTMORTEM.md); figures in `figures/`.

---

## 6. Data funnel and quality control

| Stage | Rows |
|---|---|
| Raw curve rows (Starrydata2 ThermoelectricMaterials, GitHub Release `latest`, 2026-12-10) | 159,914 |
| `prop_y == "Lattice thermal conductivity"` | 7,083 |
| Clean power law: 300–700 K, ≥5 pts, ΔT≥150 K, Tmax/Tmin≥1.4, R²≥0.95, 0≤α≤2.5 | 3,380 |
| Parseable formula, real elements only | 3,330 curves |
| **Unique canonical compositions** | **2,603** |
| → sealed holdout (Sn-Te 185, Pb-Te 132, Bi-Cu-O-Se 77) | 394 (15.1 %) |
| → **dev set** (80 families, 5-fold GroupKFold) | **2,209** (2,124 with a 300 K anchor) |

Leakage audit: 0 exact compositions across folds, 0 families spanning folds, 2 near-identical doping pairs at exactly the 2 % threshold (out of 2,603).

**QC finding in this round (fixed).** The first Phase-3B Track B pass reported R² 0.342 — but only 442 of 2,124 rows had produced a finite out-of-fold prediction, because the subset fold-remap used `np.isin(...)` positions instead of subset positions. The cross-fold stage now asserts full fold coverage and reports `oof.coverage`, and the verdict logic refuses any candidate with coverage < 99 %. All Track B numbers above are post-fix at 100 % coverage. Had the check not existed, the holdout would have been unlocked on an inflated number.

**Provenance.** Data hashes are in `logs/schema_audit.json`; the PySR 3B parameters are recorded verbatim in `results/pysr_results_v2.json` (`pysr_params`); search wall-clock times are 72.5 s (A) and 63.2 s (B), both far below the 1,200 s cap — PySR terminated on its own convergence criterion, not on the timeout.

**Artefacts**

```
src/run_pysr_alpha.py            Phase 3B search + strict CV  (v1 archived as src/run_pysr_alpha_v1.py)
src/features_alpha.py            base pymatgen descriptors
src/sr_utils.py                  protected eval, multi-start refit, bounded sanity sweep
scripts/finalize_formula_v2.py   freeze constants -> results/final_formulas_v2.json
scripts/unseal_holdout.py        one-shot holdout scoring (RUN ONCE, 2026-12-11)
scripts/compare_3a_3b.py         the §2 table
scripts/_bench_subset.py         the §3 baselines -> results/baselines_v2.json
results/pysr_results_v2.json     full Pareto fronts, per-fold metrics, verdict
results/pysr_results_v1.json     Phase 3A for comparison
```
