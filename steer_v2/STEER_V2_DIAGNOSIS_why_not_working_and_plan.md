# STEER V2 diagnosis: why preferences do not steer information, and what to do

2026-12-22. Trifeature V2 only. No benchmark model was trained for this document.

**Provenance.** Independent AI-assisted investigation requested by the user. The session started on Claude Fable 5.2 and switched to Claude Opus 5.6 early on; the analyses and this text were produced on Opus 5.6. Reviewed in the main session, which corrected the wording of §3.3 and the Step A definition in §5.

Numbers are held-out 3,000 [test 200 in brackets where available], 3 seeds unless stated. Chance is 6.7 % for shape and 10 % for deformation and texture. Full information is H(R) = 3.91 bits and H(U) = 3.32 bits.

Path prefixes: `JZ/` = `icml_outputs/jeanzay/`; `LOC/` = `icml_outputs/analysis/20261222_diagnosis/` (scripts and outputs of the new analyses).

## 0. Verdict

1. **The preference has nothing to allocate.** With enough capacity, one encoder satisfies L_R, L_U1 and L_U2 at once, so every interior λ has the same optimum. λ then changes how much *energy* (variance share) each factor gets, not whether it can be decoded.
2. **The disentangled solution is not the optimum of our unique objectives.** L_U2 (NT-Xent) rewards shape. L_U1 rewards it twice: through the own-view positive, and through the mined partners, which carry 1.4–1.5 bits about the anchor's shape.
3. **The shared head already does what its loss asks.** At one label per class, fusedR gives shape 100, deformation 11, texture 10. The "leak" (deformation 68 at full supervision) is low-energy content that no term penalises. The same holds in a model with no preference at all.
4. **CLUB and HSIC attack a symptom.** They penalise a dependence that the main loss keeps rewarding (u heads) or does not see (r heads).
5. **Fix:** (i) give each unique objective positives that share only its factor; (ii) add a fixed-noise channel at the encoder output, so that capacity is binding. The λ-weighted optimum then depends on λ *in bits*, with no adversary.

This is a diagnosis plus a derivation checked on a toy problem. It has not been shown on the image benchmark. Experiment A below can refute it cheaply.

## 1. What each objective's optimum is

The optimal InfoNCE critic is log p(x⁺|x)/p(x⁺) + c(x). A loss therefore rewards exactly the information shared by its positive pair, S(x, x⁺). It never penalises extra information as such.

| objective | content S rewarded by its positives | is "own factor only" an optimum? |
|---|---|---|
| L_R (r1 vs r2) | R | Yes, but not the only one. The critic constrains r1 only through its inner products with r2, so an extra component δ1 orthogonal to span(r2) costs only norm. |
| L_U2 (NT-Xent) | everything the augmentations keep: R, texture, position, size | **No.** Dropping shape raises the loss. |
| L_U1 (unified) | own view: as NT-Xent; mined partner: U1 (1.5–2.0 bits) **and R (1.4–1.5 bits)** | **No.** |
| L_U with partners that share only U, independent R, one symmetric head | U | **Yes.** Same-U pairs must all have equal inner products, so image-specific parts must be mutually orthogonal. With N images ≫ d dimensions their mean energy is at most about d/N. |

**Proposition 1 (no conflict, no steering).** If some θ* minimises every L_k, then for every λ with all λ_k > 0, argmin Σ λ_k L_k = ∩ argmin L_k, which does not depend on λ. Proof: Σ λ_k L_k ≥ Σ λ_k min L_k, with equality only if every term is minimal. ∎

**Proposition 2 (what λ does with and without noise; linear-Gaussian case).** Factor F uses d_F dimensions and power p_F, with Σ p_F = 1 and channel noise σ² per dimension. Maximising Σ λ_F (d_F/2) log2(1 + p_F/(d_F σ²)) gives water-filling:

    p_F / d_F = [ λ_F / ν − σ² ]₊

- **σ → 0:** p_F ∝ λ_F d_F and every factor's information diverges. λ moves energy, not information.
- **σ > 0:** a factor with λ_F/ν ≤ σ² gets *exactly zero* power and zero bits. λ steers information.

Limits: this is proved for Gaussian sources with orthogonal codes. For InfoNCE with discrete factors it is a prediction, checked on the toy problem in §3.4.

## 2. Answers to the three questions

### (a) Why unique heads keep shared information

- **Objective (main cause).** See §1. Changing what the objective rewards is what lowered shape in a trained U1 specialist. Removing the own-view positive does it (table). So did shape-weighted negatives in Exp13: shape from h1 fell to 67.1 [67.1], but deformation also fell, to 40.3 [38.2].

| fixed U1 specialist | shape←u1 | deformation←u1 | shape←h1 |
|---|---|---|---|
| own view + partner (`unified`) | 82.3 ± 2.9 | 75.4 ± 3.2 | 88.9 [87.5] |
| partner only (`mineonly`) | **54.1 ± 1.7** | 58.6 ± 9.8 | 77.5 [77.2] |

  Source: `JZ/exp26_unified_u1/20261214_probes`. Cost: deformation drops and becomes unstable across seeds. At the *centroid*, `mineonly` still leaves shape←u1 at 93.1, so this fix alone is not enough.
- **Even perfect labels did not remove shape.** With oracle partners plus the own view, u1 still has 3.05–3.16 bits of shape (`JZ/exp22_mined_positives/20261213_summary/EXP22_information_*.md`, row or1_U1).
- **Benchmark floor.** A random encoder already gives shape 78 from M1, and 97 at one shot from M2 (Exp07). Shape must be actively removed; it is never merely "not learned".
- **Estimator (secondary).** Exp36/42/43/44: the online critic is blind, HSIC sees only its kernel's scale, and CLUB is evaded. All of them also fight an SSL term that pays for shape.

### (b) Why shared heads keep unique information

- L_R does not reward unique information, but nothing removes it.
- It sits at low energy: near chance at one shot, readable at full supervision (§3.1), and the first thing lost under noise (§3.3).
- The plain R specialist shows L_R alone is enough to drop most of it from the encoder: deformation←h1 40, texture←h2 13 (`exp29_off_unifull_R`). In mixtures, L_U keeps it in the shared h, and r1 is an MLP of that h.

### (c) Why preference acts through accessibility

- **The unique axes of the Pareto front are degenerate.** One uniform model equals both specialists (EXP29 report, B):

| | centroid model | own specialist |
|---|---|---|
| U1 | 79.6 | 79.6 |
| U2 | 70.4 | 71.3 |
| shape from M1, one shot | 44.2 | **93.0** |

  Only the shape *geometry* is in conflict, and that is an accessibility quantity. This agrees with Exp10 (no gradient conflict).
- **Exp27 D's information steering for U is real but comes from elsewhere.** U1 goes 1.73 → 2.71 bits and U2 0.02 → 2.14 bits (R vertex → own vertex). It comes from the R vertex, where λ_U = 0 and routed R adapters are free to erase U. It is suppression, not allocation: U at its own vertex is no better than in the uniform model.
- **Architecture** decides whether an optimum can be reached (Exp11: conv adapters are needed), not whether the optimum depends on λ.

## 3. New local analyses

### 3.1 Heads are selective at low label budgets, with or without preference

Centroid, one shot (`JZ/exp43_disentangle/ckscan`, `JZ/exp40_41/20261221/eval`):

| model | fusedR: shape / deform / texture | u1: shape / deform | u2: shape / texture | fusedR, full labels |
|---|---|---|---|---|
| Exp27 D | 100 / 11 / 10 | 19 / 38 | 32 / 21 | 100 / 68 / 45 |
| plain uniform, no preference (`exp29_off_unifull_C`) | 100 / 11 / 11 | 18 / 39 | 28 / 21 | 100 / 63 / 50 |

- Test-200 values agree within 2 points.
- r and u1 are selective, and **u2 is not**. u2 is the head that still uses plain NT-Xent, as §1 predicts.
- fusedR averages r1 and r2, so M2's easy shape helps it.

### 3.2 Decodable bits stay high until a factor's energy is almost zero

Energy = between-class share of variance in h; 84 model × preference points per factor (`LOC/energy_vs_bits.txt`, from the Exp29 diagnostics).

| energy share | U1 bits (one-shot acc.) | U2 bits (one-shot acc.) |
|---|---|---|
| < 0.005 | 0.88 (11) | 0.30 (10) |
| 0.005–0.05 | 1.25 (12) | 0.33 (11) |
| 0.05–0.15 | 2.32 (21) | 1.37 (16) |
| 0.15–0.30 | 2.67 (30) | 2.03 (22) |

- Shape from M1 keeps 3.5–3.8 bits while its energy goes from 0.15–0.30 to above 0.6 and one-shot accuracy goes from 31 to 85.
- This is the σ → 0 regime of Proposition 2. The data are observational and pooled over different models.

### 3.3 Under noise, r1 and r2 lose the unique factor before shape; u1 does not lose shape before deformation

Fixed isotropic noise on the unit-norm heads of the local Exp07 checkpoints; linear probe on one noisy draw (`LOC/nullnoise.txt`):

| head | factor | σ = 0 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|
| r1 (STEER objective, preference off) | shape | 95.3 | 94.6 | **92.9** | 79.4 |
| | deformation | 51.9 | 28.8 | **21.1** | 14.1 |
| r2 | shape | 100 | 100 | **99.6** | 86.9 |
| | texture | 54.5 | 34.8 | **24.4** | 16.8 |
| u1 (NT-Xent) | shape | 93.1 | 84.7 | **68.4** | 38.4 |
| | deformation | 52.3 | 34.0 | **25.6** | 18.7 |

- **Shared heads:** the unwanted factor becomes hard to read before shape deteriorates.
- **Unique heads:** it does not; shape is the more robust factor in u1. Their positives must change. Hence two ingredients.
- **Update after Exp47 (2026-12-23).** The shared-head result holds on Exp27 D. The u1 result does not: with mined positives, u1 loses shape faster than deformation. u2 still keeps shape at least as well as texture. The Step B gate was not passed, by one seed on the u2 condition.
- **Limit of this test.** Noise sensitivity ranks factors by how strongly they are encoded for these probes. It does not show that they occupy separate subspaces, nor that the heads are disentangled. The probes here are linear, refitted on one noisy draw; frozen and nonlinear probes are added in Exp47.
- **Inconclusive test, reported for completeness.** I checked whether r1's deformation lies outside span(r2). In the pure L_R model it is at chance inside that span (11.7) and 31.4 outside, but random subspaces of the same size give 13 (`LOC/nullctl.txt`). The span is too small to decide. In the STEER-objective model it is readable inside the span as well (48.5). The localisation claim is *not* supported.

### 3.4 Toy check of the mechanism

Free unit-norm embeddings of 15 × 10 latent states, L_R plus partner-only L_U, 3 seeds, exact posterior bits at σ = 0.35 (`LOC/toy_budget.txt`). Cells are R / U bits.

| λ_R | trained without noise | trained with noise 0.35 |
|---|---|---|
| 0 | 0.67 / 2.71 | **0.03 / 2.84** |
| 0.25 | 0.72 / 2.70 | 0.17 / 2.81 |
| 0.50 | 0.85 / 2.66 | 2.30 / 2.00 |
| 0.75 | 1.18 / 2.55 | **3.27 / 0.03** |
| 1 | 2.68 / 1.25 | 3.28 / 0.02 |

- Trained without noise and read almost without noise (σ = 0.02), the encoder has 3.91 / 3.32 bits at **every** λ. This reproduces our problem.
- Trained with noise, λ moves about 3 bits each way.
- **Two warnings.** (i) The transition is steep, close to a switch; σ = 0.25 is more gradual. (ii) Read at σ = 0.02, even the noise-trained embeddings still show 2.7–3.9 bits of the suppressed factor. The claim holds for the noisy representation, which must be the one that is used and released.

### 3.5 Partners that carry only the unique factor can be mined without labels

Labels are used only for scoring (`LOC/mined_positive_information.txt`, `LOC/balmine.txt`; 9,600 training pairs; ranges over seeds 42–44).

| partner rule | precision | I(U; U⁺) bits | I(R; R⁺) bits | distinct partners used |
|---|---|---|---|---|
| U1, current asset | 0.64–0.77 | 1.52–2.03 | **1.42–1.52** | 2,463–3,477 |
| U1, nearest partner in a uniformly drawn other cluster | 0.50–0.59 | 0.99–1.30 | **0.06–0.08** | 7,334–7,614 |
| U2 texture, nearest in another cluster (new descriptor) | 0.78 | 2.48–2.49 | 0.07–0.10 | 5,246–5,264 |
| U2 texture, cluster-balanced | 0.68–0.69 | 2.11–2.15 | 0.05–0.08 | 9,301–9,414 |

- The current U1 partner is always a different shape, but *which* shape is predictable from the anchor. That is a direct reward for shape.
- Cluster balancing removes it at the cost of 0.5–0.8 bits of U1.
- The hub-heavy partner graph is a plausible cause of the `mineonly` instability (hypothesis, not tested).
- The texture descriptor (masked autocorrelation + LBP) is a first attempt, not tuned. Like the U1 descriptor, it uses domain knowledge.

## 4. What the paper should claim

**Bits or accessibility?** For a deterministic continuous encoder, "bits" are only what a given decoder extracts from finite data, and they saturate. "Accessibility" is real but reviewers will call it a read-out effect. The clean quantity is **information through a fixed-rate channel**, I(F; h̃) with h̃ = h(λ) + σε, ‖h‖ = 1 and the same σ for every λ. It is well defined, bounded for every decoder, and measures allocation.

**Is removing shape from u1 required?** Not for unique *quality*: a uniform model already reaches it. Only for *selectivity*. Deformation is read relative to shape inside the encoder (Exp13), but the output need not carry shape: the oracle u1 generalises across shapes at 79 %. Require a low shape *rate* in u1, not probe accuracy at chance.

| statement | status |
|---|---|
| Shared and unique objectives give heads with different low-label content | supported for r and u1; not for u2 |
| Preference + routing give one model with controllable selectivity | supported (Exp27–29) |
| The conditional model gives better unique information than a uniform model | **refuted** (Exp29) |
| u1 contains no shared information | **refuted** by every method tried |
| λ allocates a fixed information budget between shared and unique factors | **proposed claim**, tested by A–C |

**Prior work to read before claiming novelty:** DisentangledSSL (arXiv 2410.23996) learns shared and modality-specific representations with information-bottleneck ideas. I confirmed only its topic and abstract-level claims, not its losses. The possible novelty is one preference-conditioned encoder under a common budget, not the bottleneck itself.

## 5. Plan (smallest first; each step gates the next)

Common definitions: h̃ = h + σε with ε ~ N(0, I₅₁₂), fresh for every view and preference, applied before all four heads, in training and evaluation. Bits are decoder lower bounds on h̃, with noise redrawn during decoder fitting. Always report clean h and both test sets.

### A. Rate-limited re-evaluation of existing checkpoints (no training)

- **Change:** none. Implemented as **Exp47** (`steer_v2/exp47_noise_sweep/`, protocol frozen before results). Noise is calibrated as ρ = noise norm / representation norm (σ = ρ·RMS‖z‖/√d), with ρ from 0 to 4.8 (σ from 0 to 0.30 on the 256-d heads). Frozen and refitted, linear and MLP probes at every level.
- **Checkpoints (Jean-Zay):** Exp27 D, `exp29_cond_unifull_uniform`, `exp29_off_unifull_{C,R,U1,U2}`; 3 seeds = 18 checkpoints.
- **Why:** tests §3.1–3.3 on the reference model instead of the older Exp07 one.
- **Success:** at one noise level, for both refitted probes and all three seeds, D's r1 at the centroid loses ≥ 75 % of its above-chance deformation and ≤ 10 % of its above-chance shape accuracy, *and* u2 keeps more shape than texture. This supports low energy of the leak, not subspace separation.
- **Kill:** no such σ. Then the leak is not low-energy and B–C lose their basis.
- **Compute:** about 1 GPU-h (measured 1.3 min per checkpoint and preference).

### B. Fixed-preference models with factor-only positives and a budget

- **Objective:**
  - L_R unchanged.
  - L_U1 and L_U2 = `unified_u1(form="mineonly")`, with cluster-balanced partners redrawn at every step. U2 uses the texture descriptor, so it needs one extra M2 forward pass.
  - No CLUB, no HSIC.
- **Noise level:** σ ∈ {0, 0.25, 0.35}, ramped from 0 over the first 60 of 200 epochs. The channel capacity (d/2) log2(1 + 1/(dσ²)) at d = 512 is 5.8 bits for σ = 0.35. That is above one factor (3.3–3.9 bits) and below both (7.2 bits), so the budget binds. For σ = 0.25 it is 11.4 bits, which binds only because real codes are inefficient.
- **Runs:** plain encoder (`--arm off`) at R, U1, U2 and C; seed 42 first = 12 runs.
- **Why:** checks that a λ-dependent optimum *exists* before asking a conditional model to reach it.
- **Success (at one σ > 0):** for shape from M1, deformation and texture, own specialist minus centroid ≥ 0.5 bits; and each unique specialist keeps ≥ 80 % of the own-factor bits of its σ = 0 version.
- **Kill:** centroid within 0.2 bits of both unique specialists at both σ (still no conflict), or deformation or texture < 1 bit in its own specialist (positives too weak).
- **Compute:** about 11 GPU-h for the pilot (specialists took 45 min; +20 % assumed for the extra pass). Extending the chosen σ and σ = 0 to 3 seeds adds about 15 GPU-h.

### C. Conditional STEER under the budget (only if B passes)

- **Change:** the Exp27 D recipe (conv1–5 adapters, exclusive routing, PaLoRA schedule, 15 preferences) with B's unique objectives and σ*, without CLUB. Use the validated F5 trainer.
- **Arms:** (1) σ*; (2) σ = 0, *evaluated* at σ*; (3) σ* with uniform loss weights.
- **Why:** σ is the same at every λ, so noise alone cannot create a preference effect. Arm 2 isolates what training under the budget adds. Arm 3 isolates the preference weighting.
- **Success:**
  - own vertex minus opposite vertex ≥ 1 bit for shape from M1, deformation and texture, in 3/3 seeds;
  - Spearman(λ_F, bits) ≥ 0.9 on the 15-point grid;
  - own-vertex bits ≥ 90 % of B's specialist;
  - range at least 0.5 bits larger than arm 2.
- **Kill:** range not larger than arm 2, or equal to arm 3. Then claim selectivity only, as in Exp29.
- **Compute:** about 1.5 h per run, so 4.5 GPU-h for seed 42 and 13.5 GPU-h for 3 seeds, plus evaluation.

**If A or B fails,** write the paper on controllable selectivity (Exp27–29) with the negative result on information steering. Do not start another adversarial-penalty experiment.

## 6. Risks

- **"The noise does the work."** Arms 2 and 3 of C are the answer. They must be in the paper.
- **Switch-like steering.** The toy transition is steep. If C jumps instead of grading, σ = 0.25 is the fallback, and the claim becomes "selects" rather than "grades".
- **Weaker U1 partners.** Balancing lowers precision to 0.50–0.59, and Exp19/22 showed that U1 quality follows partner quality.
- **Dropping CLUB.** In D it was worth 10.6 points of texture (Exp29 C1). B replaces its role through the positives; this is untested.
- **M2 shape is nearly free** (97 at one shot from a random encoder). Use shape from M1 as the primary R measure, and report M2 separately.
- **Domain knowledge.** Both descriptors know what the unique factor looks like. Real data would need another source of factor-only positives. This is the largest gap between this plan and a general method.
- **Exp45 prediction, written before its results:** refitted probes on the perturbed u1 will recover most of the 30.8-point shape drop, because a 5.6° step moves energy and does not remove it. If refitted probes also lose more than 10 points, §2(a)'s ranking of objective over estimator is wrong and should be revised.
