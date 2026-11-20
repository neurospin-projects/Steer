# Trifeature: dataset, protocol, results

Paper-ready material for the controlled benchmark. Everything here is recovered
from `pareto_ssl/results_15shapes_jeanzay/` and `pareto_ssl/results_corr_sweep/`.

---

## 1. Dataset

**trifeatures_15shapes_corr00** — a synthetic tri-modal benchmark with a *known*
PID ground truth, which is what makes it the controlled setting: unlike any real
dataset in the suite, we know by construction how much redundant and how much
modality-unique information exists.

| property | value |
|---|---|
| samples | 50 000 |
| modalities | M1 shape, M2 texture, M3 colour (128×128 RGB) |
| **R** (shared, all modalities) | shape, **15 classes** |
| **U1** (unique to M1) | deformation, 10 classes |
| **U2** (unique to M2) | texture, 10 classes |
| **U3** (unique to M3) | colour, 10 classes |
| corr(U*, R) | 0.0 (independent by construction) |

Experiments use the M1/M2 pair, so the preference simplex is
(λ_R, λ_U1, λ_U2).

### Why this dataset and not a real one

An independent PID estimator run on the representations gives:

| dataset | R | U1 | U2 | Synergy |
|---|---|---|---|---|
| **trifeature 15shapes** | **3.89** | **3.20** | **3.10** | ≈0 |
| MOSI | 0.457 (46 %) | 0.526 (54 %) | **0.0004 (0 %)** | ≈0 |
| UR-FUNNY | 0.098 (11 %) | 0.801 (92 %) | **0.0019 (0 %)** | −0.03 |
| MUSTARD | 0.765 (77 %) | 0.232 (23 %) | **0.0007 (0 %)** | ≈0 |

*(bits; trifeature maxima are log₂15 = 3.91 and log₂10 = 3.32, so the recovered
decomposition is 99.6 % / 96 % / 93 % of the achievable content.)*

All three real affect datasets have an **empty second unique axis** — the
2-simplex degenerates to a 1-D edge and there is nothing for a preference to trade
off. Trifeature is the only setting in which all three axes carry comparable,
independently-verified information.

---

## 2. Protocol and metrics

Three **separate linear probes** are fitted on the frozen representation z(λ):

- `share` — predict R (15-way)
- `unique1` — predict U1 (10-way)
- `unique2` — predict U2 (10-way)

Because there are three metrics rather than one, this is a genuine multi-objective
setting: a Pareto front exists and can be measured. (Single-label benchmarks give
a hill, not a front — one metric cannot express a trade-off.)

**HV** — hypervolume dominated by a method's operating point(s) in
(share, unique1, unique2) space.
**PCG (Pareto Curve Gain)** — hypervolume a λ-method's *curve* adds beyond the
convex hull of the fixed baselines. A fixed method has PCG = 0 by definition.

> **Caveat:** PCG in §4 and §6 use different baseline reference sets and are on
> different scales. Compare within a table, never across.

---

## 3. Fixed baselines (single operating point)

| method | share | unique1 | unique2 | HV |
|---|---|---|---|---|
| FactorCL (4 heads) | 1.0000 | 0.2888 | 0.4326 | 0.3607 |
| SimCLR (both modalities) | 0.6900 | 0.2139 | 0.5477 | 0.2628 |
| CoMM | 0.6983 | 0.1813 | 0.3293 | 0.1783 |
| GMC | 0.8134 | 0.1866 | 0.2078 | 0.1604 |
| CLIP (cross-modal InfoNCE) | 0.9137 | 0.1086 | 0.2226 | 0.1513 |

Every fixed baseline is dominated by at least one point of the λ-curves. The
pattern is the expected one: CLIP maximises shared content (0.914) at the cost of
uniqueness (0.109 / 0.223); SimCLR-both does the reverse (0.690 / 0.548).
**No single fixed method covers the space** — which is the motivation.

---

## 4. λ-methods, ranked by PCG (seed 42)

| method | PCG |
|---|---|
| **simplex6h** (3 heads per modality) | **0.0917** |
| simplex4h_norm | 0.0697 |
| simplex4h | 0.0639 |
| lora_simplex (weight-space) | 0.0607 |
| lora_enc_simplex | 0.0601 |
| FactorCL-warmup | 0.0340 |
| lora_curve + fix8 | 0.0337 |
| lora_enc_linear + fix8 | 0.0333 |
| lora_linear + fix8 | 0.0321 |
| SimCLR single-λ-per-batch | 0.0241 |
| lora_linear | 0.0215 |
| lora_enc_linear | 0.0147 |
| lora_curve | 0.0062 |
| lora_enc_curve | 0.0008 |

Two readings. **2-simplex beats 1-D λ**: every simplex variant (0.060–0.092)
outranks every 1-D variant (0.006–0.034), consistent with the dataset having two
independent unique axes that a scalar λ cannot address. And **output-space mixing
beats weight-space mixing**: simplex6h (0.0917) over lora_simplex (0.0607).

---

## 5. Trade-off structure — the core evidence

Spearman correlation of λ_R against each probe, and the range each probe sweeps.
This is what "the preference controls the representation" has to mean.

**1-D λ, `lora_linear`, 5 seeds:**

| seed | ρ(λ_R, share) | ρ(λ_R, U2) | share range | U2 range |
|---|---|---|---|---|
| 42 | +0.977 | −0.998 | 0.609 → 0.990 | 0.457 → 0.170 |
| 43 | +0.977 | −0.964 | 0.570 → 1.000 | 0.420 → 0.177 |
| 44 | +0.977 | −0.964 | 0.595 → 1.000 | 0.407 → 0.195 |
| 45 | +0.977 | −0.982 | 0.606 → 1.000 | 0.434 → 0.156 |
| 46 | +0.991 | −0.991 | 0.578 → 0.990 | 0.341 → 0.145 |
| **mean** | **+0.980 ± 0.006** | **−0.980 ± 0.016** | max 0.996 ± 0.006 | max 0.412 ± 0.043 |

**2-simplex, `lora_simplex`, 5 seeds:**

| | ρ(λ_R, share) | ρ(λ_R, U2) | max share | max U2 |
|---|---|---|---|---|
| mean ± sd | +0.792 ± 0.040 | −0.702 ± 0.082 | 0.999 ± 0.002 | 0.475 ± 0.030 |

The trade-off is **near-deterministic and reproducible**: ρ = +0.98 ± 0.01 for
shared and −0.98 ± 0.02 for unique, across five seeds, with share sweeping
0.58 → 1.00 and U2 sweeping 0.41 → 0.15 as λ_R goes 0 → 1. This is a textbook
Pareto trade-off and it is what the affect datasets never produced.

The simplex arm shows weaker λ_R correlations (+0.79 / −0.70) precisely because
λ_R is no longer the only free coordinate — with two unique axes, part of the
variation is explained by λ_U1 vs λ_U2 rather than by λ_R. Its **max U2 is higher**
(0.475 vs 0.412), i.e. it reaches operating points the 1-D controller cannot.

---

## 6. Correlation sweep (dataset difficulty)

`corr` is the induced correlation between U2 and R: higher = less genuinely unique
information. PCG, mean ± sd over seeds:

| method | corr00 | corr25 | corr50 |
|---|---|---|---|
| **simplex6h** | **0.3752 ± 0.034** (n=5) | — | **0.3816 ± 0.025** (n=5) |
| lora_simplex | 0.3052 ± 0.015 (n=5) | 0.3090 ± 0.019 (n=5) | 0.3444 ± 0.019 (n=5) |
| decomp_R, λ_club=0 | 0.2327 ± 0.009 (n=3) | 0.2018 (n=1) | 0.2307 ± 0.022 (n=3) |
| decomp_R, λ_club=1 | 0.2269 ± 0.001 (n=3) | 0.2354 (n=1) | 0.2583 ± 0.006 (n=3) |

**Welch tests:**

| comparison | corr | Δ PCG | t | p |
|---|---|---|---|---|
| simplex6h vs lora_simplex | 00 | +0.0700 | +4.15 | **0.0071** |
| simplex6h vs lora_simplex | 50 | +0.0373 | +2.64 | **0.0313** |
| simplex6h vs decomp_R (λ_club=0) | 00 | +0.1425 | +8.81 | **0.0004** |
| simplex6h vs decomp_R (λ_club=0) | 50 | +0.1509 | +9.01 | **0.0003** |

simplex6h is significantly ahead of both alternatives at both correlation levels.
The ordering is stable across dataset difficulty, and the CLUB-based decomposition
is *worse* here than the simpler 6-head arm — consistent with what we later found
on MOSEI, where CLUB bought a preference axis at a cost in raw performance.

---

## 7. What is and is not established

**Established.**
- A reproducible, near-deterministic trade-off: ρ = +0.98 / −0.98, 5 seeds.
- Every fixed baseline is dominated by some point on the λ-curve.
- 2-simplex > 1-D λ, consistently and by a wide margin in PCG.
- simplex6h > lora_simplex > decomp_R, significant at both correlation levels.
- The dataset's PID ground truth is recovered to 93–99.6 % of its ceiling.

**Not established / needed.**
- Most PCG values in §4 are **single-seed**; only `lora_linear`, `lora_simplex`
  (§5) and the §6 sweep carry ≥3 seeds. simplex6h's headline 0.0917 is n=1 in that
  table — its multi-seed evidence is in §6, on a different PCG scale.
- No corr75 arm, and corr25 has n=1 for decomp_R.
- The generator refuses corr>0 at 15 shapes (an index-table mismatch documented in
  `generate_corr_variant.py:16`), so the §6 sweep runs at 10 shapes and is a
  *different dataset* from §1–§5. This should be stated in the paper, or the sweep
  regenerated at |R| = 10 throughout for consistency.
