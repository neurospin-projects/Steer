# Why it works on trifeature and not on MOSEI
## Hypotheses → tests → operating conditions

*Status doc. Every hypothesis is stated so it can be falsified, paired with a
concrete test, and marked with what the data on disk already says.*

---

## 0. The observation to explain

| | trifeature (corr00) | MOSEI / MOSI / humor |
|---|---|---|
| λ⋆ separates by task | **yes** — between 0.4714, within **0.0000** (5 seeds) | **no** — R² 0.146 vs null 0.167, blocked perm **p = 0.394** |
| curve-shape test | **p = 0.0007** (diff 1.27–1.38) | 0.17 (p = 0.047, post-hoc) |
| frontier span (share) | 0.32 – 0.49 | collapsed |
| beats baselines | HV 0.32–0.40 vs 0.304 | **yes on MOSEI** (+3 to +7), parity elsewhere |
| adjacent-λ CKA | **never measured** | 0.92 – 0.97 |

Same code, same analysis scripts, opposite outcome. Something about the *data*
differs. Below are the candidates.

---

## H1 — The uniqueness has to actually exist

**Statement.** λ selects along a redundancy↔uniqueness axis. If one modality
carries no unique information, that coordinate has nothing to select.

**Prediction.** Datasets where a modality's residual (after regressing out the
other) is at chance will show a dead coordinate and a flat frontier.

**Evidence already in hand — MOSEI, from `encsuff_simplex6h.json`:**

```
vision only   63.85        concat        74.56   <- equals text
text only     74.57        vision ⊥ text 54.03   <- chance
                           text ⊥ vision 69.69
```

And independently, from the λ-curve itself:

```
corr(global λ-profile, λ_U_vision) = +0.118   <- dead coordinate
corr(global λ-profile, λ_U_text)   = -0.794   <- live coordinate
corr(global λ-profile, λ_R)        = +0.676
```

Two unrelated analyses agree: **on MOSEI, 1 of 3 simplex coordinates is live.**

**Status: strongly supported, but confounded with H2 and H3** — MOSEI fails all
three conditions at once, so this single dataset cannot separate them.

**Test to close it.** Rewrite `encoder_sufficiency.py` (currently 0 bytes) and
run it on trifeature, MOSI, humor. Prediction: trifeature shows *both* residuals
well above chance; MOSI and humor look like MOSEI.

---

## H2 — Uniqueness has to be separable from redundancy

**Statement.** It is not enough for unique information to exist; it must be
*disentanglable* from the shared component. If U is strongly correlated with R,
then no λ can isolate it and the frontier degenerates to a point.

**Prediction.** Performance should degrade smoothly as corr(U, R) rises — not
fall off a cliff at some architecture boundary.

**Status: SUPPORTED (2026-08-24) — the strongest result in the project.**

Four |R|=15 datasets generated at corr = 0.00 / 0.25 / 0.50 / 0.75, with a
compensating draw holding U2's class marginal exactly uniform so imbalance cannot
masquerade as the effect. `simclr_lora_simplex`, 5 seeds per level, 3 levels run:

```
corr:          0.00      0.25      0.50
u2 span      0.2511 -> 0.1979 -> 0.1488    r = -0.723  t = -3.78   MONOTONE
u1 span      0.0499 -> 0.0622 -> 0.0913    r = +0.670  t = +3.26   MONOTONE
share span   0.3183 -> 0.3119 -> 0.3061    flat
```

Contaminating an axis destroys lambda's control OF THAT AXIS, in proportion to the
dose, leaving the shared axis intact. Not a label tautology: r(share, unique2)
goes 0.053 -> 0.104 -> -0.230, i.e. AWAY from +1.

Secondary, architecture-specific: the frontier ROTATES rather than shrinks in
`lora_simplex` (u2/u1 ratio 6.11 -> 1.74, 10/10 seeds separate) but NOT in
`simplex6h` (2.82 -> 2.18, t = -1.62). simplex6h starts already balanced, so it
has no slack to rotate into. Its u2 decline is the same direction at d = -1.00 but
only 24% powered at n=5 -- unresolved, not absent.

STILL OPEN: corr75 never ran; the sweep is 3 levels, not 4.

`trifeature_lupi_corr50/metadata.json` carries exactly this knob:

```json
{"R": 1, "U1": 0, "U2": 4, "U3": 1,
 "corr_U2_with_R": 0.5, "corr_U3_with_R": 0.5}
```

The benchmark has only ever been run on `trifeatures_corr00` (corr = 0). A
**corr sweep (0.0 → 0.5 → higher)** turns "works on synthetic, fails on real"
from a binary anecdote into a **dose–response curve**, with the architecture,
the tasks and the probe all held fixed. That is the strongest experiment
available and it needs no new data.

---

## H3 — The downstream label has to depend on both modalities

**Statement.** MOSEI sentiment is, empirically, a text task. A model asked to
trade off vision-uniqueness against redundancy is optimising a dimension the
label does not use.

**Prediction.** `concat − max(single modality) ≈ 0` marks a dataset where λ
cannot help.

**Evidence.** MOSEI: `concat 74.56` vs `text 74.57` → **−0.01**. Trifeature: the
three targets are distinct attributes (shape / texture / colour), each tied to a
modality by construction.

**Status: supported, confounded with H1.** Same single-dataset problem.

**Test.** The `concat − best-single` gap is one number per dataset. Compute it
for all five datasets. It is the cheapest screening statistic in the whole
project and should go in the paper as a **pre-registration criterion**: *do not
expect λ-conditioning to help where this gap is ~0.*

---

## H4 — There must be several genuinely different evaluation targets

**Statement.** "Different tasks pick different λ" needs tasks that differ *in
their modality basis*, not merely in their labels.

**Evidence.**

| setting | targets | λ⋆ separation |
|---|---|---|
| trifeature | 3 (share / u1 / u2 — different modality bases) | within **0.0000**, between 0.4714 |
| mosei_multitask | 5 emotion labels, same inputs | R² 0.146 (**below** the 0.167 null), p = 0.394 |
| MOSEI single-label | 1 label, 3 readouts | diff 0.114 / −0.008, null |

**Status: supported.** But confounded with H1/H3 again: trifeature's targets
differ *because* their modality bases differ. We cannot yet say whether "several
targets" or "several live modality bases" is the operative condition.

**Test.** On trifeature, add targets that share a modality basis (e.g. two
different shape attributes, both from M1). If those *fail* to separate while
share/u1/u2 succeed, the condition is modality basis, not target count.

---

## H5 — The preference dimension must match the number of live components

**Statement.** A 3-coordinate simplex on data with 1 live component wastes 2
coordinates and dilutes the training signal.

**Prediction (quantitative).** Benefit should scale with the number of live
coordinates: 3 on trifeature, 1 on MOSEI.

**Status: NULL (2026-08-24) — tested directly, no effect.**

Built `duo_txt`: a 1-D controller over (redundancy, text-uniqueness) with the
vision-uniqueness axis deleted. Structurally identical to `simplex4h_norm` -- same
four heads, same output mixing, same save/load -- so the ONLY difference is the
preference set.

```
duo_txt (1-D, n=12)   67.42 +- 0.78
vs simplex4h_norm     -0.31   t = +0.73    no difference
vs pooled 3-coord     -0.17   t = -0.68    no difference
```

Deleting the dead coordinate changes neither accuracy nor lambda* stability. The
coordinate was INERT, not harmful. Supports H1 over H5.

**Test.** Run a **1-D λ** and a **2-coordinate** variant on MOSEI. If the
1-D version matches or beats the 3-simplex there, H5 is supported. Partial
evidence exists and points the *other* way — `palora_enc` (1-D λ) scores
67.44 ± 0.86 and `simplex6h` (3-way) 68.18 ± 0.84, not separable. Worth
resolving.

---

## H6 — Objective conflict `cos(g_R, g_U) < 0`

**Statement.** λ becomes identifiable only when the two objectives genuinely
compete.

**Status: REFUTED as a performance driver; retained as a mechanism for
separation.**

From the MOSEI encoder-width sweep — the one place conflict was *manipulated*
rather than observed:

```
r(cos_head, endpoint CKA) = +0.824   (within-arm +0.995 / +1.000)   CAUSAL
r(cos_head, Acc2)         = -0.217                                  NOTHING
adjacent-λ CKA            0.947 at max conflict vs 0.959 at default UNMOVED
```

**And it cannot be tested on trifeature at all:**
`grep -c "cos_sim" pareto_ssl/benchmark.py` → **0**. Gradient cosine was never
logged there. Any claim linking conflict to the trifeature success would be
unsupported.

---

## H7 — The probe and the metric are blind to what λ changes

**Statement.** Linear CKA is invariant to **orthogonal** transformations and
isotropic scaling — *not* to arbitrary invertible linear maps (that is CCA;
verified numerically: `CKA(X, X@Q) = 1.0000` for orthogonal Q, but
`CKA(X, X@A) = 0.7238` for general invertible A). A **linear probe** is
invariant to all invertible linear maps, a strictly larger class.

**Therefore probe-blindness contains CKA-blindness.** Anything CKA cannot
distinguish, the probe certainly cannot. High adjacent-λ CKA implies
probe-invisibility by containment — a stronger and cleaner argument than the
"blind to the same class" version used in Reports I–III, which was wrong.

**Status: REFUTED (2026-08-24).**

Adjacent-lambda CKA finally measured on trifeature, same 5-point R->U edge and the
same formula as multibench:

```
TRIFEATURE  lora_simplex      0.9866    <- HIGHEST CKA of all five
            simplex6h         0.9781
            simplex4h         0.9636
            single_per_batch  0.9316
MOSEI band                    0.917 - 0.968
```

Trifeature sits INSIDE and at the TOP of the MOSEI band -- and `lora_simplex`,
the arm whose lambda* has within-seed variance of exactly 0.0000, has the highest
CKA of all. By the code's own threshold (>= 0.85 = "lambda sweep will be
cosmetic") every trifeature arm is cosmetic, including the one where lambda works
perfectly.

Across the five arms, r(adjacent CKA, HV) = +0.801: higher CKA goes with BETTER
quality, the opposite of the assumption.

CONSEQUENCE: drop the `_interpret_cka` verdicts from the paper -- the 0.85
threshold has no empirical support. Third independent decoupling:
CKA<->accuracy, CKA<->lambda-selectability, CKA<->frontier quality.

Also corrected here: linear CKA is invariant to ORTHOGONAL maps and isotropic
scaling, NOT to all invertible linear maps (verified: X@Q = 1.0000 but
X@A = 0.7238). The probe is invariant to the larger class, so probe-blindness
CONTAINS CKA-blindness -- a containment argument, not an equivalence.

Adjacent-λ CKA is 0.92–0.97 on **every** MOSEI arm. It has **never been computed
on trifeature.** This is the single cheapest and most informative missing number
in the project:

- if trifeature's adjacent-λ CKA is also ~0.95 **and it still works**, then H7 is
  refuted as the discriminator and the difference lies in the data (H1–H3);
- if trifeature's is much lower (say 0.6–0.8), H7 becomes the primary mechanism
  and everything else is downstream of it.

**Either answer is publishable. Not having it is the weakest point in the
current story.**

---

## H8 — Trifeature's evaluation sits closer to its training objective

**Statement.** On trifeature the probes measure share / unique1 / unique2 — the
very quantities the R and U losses optimise. On MOSEI the target is sentiment, a
label downstream of the PID structure. Trifeature may be an easy positive
control rather than a fair one.

**Partial defence.** The trifeature probes are genuine k-shot classification on
separate attribute labels loaded via `_loader(task, split)`, not a readout of the
loss. So it is not tautological — but the alignment is far tighter than on MOSEI.

**Status: open, and the most uncomfortable hypothesis on this list.**

**Test.** Evaluate trifeature on a label that is *not* one of R / U1 / U2 — e.g.
a conjunction like (shape AND colour). If λ⋆ separation collapses there, the
trifeature success is partly an artifact of evaluation alignment and must be
reported as such.

---

## H9 — Label noise / SNR

**Statement.** Trifeature is synthetic and noiseless; MOSEI labels are noisy
human annotations. A real but small λ effect would sit below noise.

**Evidence.** MOSEI curve amplitude vs d₂-scaled seed noise: excess **0.32–1.36**
(only disgust exceeds 1). Trifeature within-seed λ⋆ variance: **0.0000**.

**Status: plausible, untested, and confounded with everything.** It also does
not explain the *direction* of the failure — noise flattens curves but does not
kill one specific coordinate while sparing another (which is what MOSEI shows:
λ_U_text r = −0.794, λ_U_vision r = +0.118).

**Test.** Inject label noise into trifeature at 0 / 10 / 20 / 30 % and watch the
between/within ratio fall. Cheap, and it calibrates how much of MOSEI's failure
noise alone could account for.

---

## Summary: what is settled and what is not

| H | hypothesis | status (2026-08-25) | evidence |
|---|---|---|---|
| H1 | uniqueness must exist | supported, confounded | `vision ⊥ text = 54.03` (chance) |
| **H2** | **uniqueness must be separable from R** | **SUPPORTED** | monotone dose–response, r = −0.723, t = −3.78 |
| H3 | label must use both modalities | supported, confounded | `concat 74.56` = `text 74.57` |
| H4 | targets must differ in modality basis | supported, confounded | trifeature separates, emotions do not |
| **H5** | preference dim must match live dim | **NULL** | duo_txt −0.31, t = +0.73 (n = 12) |
| **H6** | gradient conflict | **REFUTED** | r(cos, Acc2) = −0.217 |
| **H7** | probe/metric blindness | **REFUTED** | trifeature CKA 0.93–0.99, same band as MOSEI |
| H8 | evaluation-objective alignment | open | conjunction task on trifeature |
| H9 | label noise | open | noise injection sweep |

**Done: H7 (refuted), H2 (supported), H5 (null).**

Remaining, in order: corr75 to complete the dose–response curve; H1 and H3
together via the rewritten `encoder_sufficiency.py` on MOSI/humor/trifeature;
then H8, which is the one that would let the MOSEI link be measured rather than
inferred.

---

## Provisional statement of the operating conditions

*To be re-checked after H7 and H2. Written now so the tests have something to
falsify.*

> Preference-conditioned multimodal SSL yields a **usable, selectable family** of
> representations when:
>
> 1. **each modality carries unique predictive information** — the residual of
>    one modality after regressing out the other beats chance on the target;
> 2. **that uniqueness is not collinear with the shared component** — low
>    corr(U, R), so some λ can isolate it *(H2, untested)*;
> 3. **the downstream targets differ in which modality they draw on** — not
>    merely in their labels;
> 4. **the label actually uses more than one modality** — `concat − best-single`
>    is materially above zero;
> 5. **the evaluation is sensitive to the change λ induces** — a linear probe is
>    blind to linear reparameterisation, so if λ moves the representation only
>    that much, nothing downstream will register it *(H7, untested)*.
>
> On MOSEI, conditions 1, 3 and 4 fail outright (`vision ⊥ text = 54.03`;
> `concat 74.56 = text 74.57`; 1 of 3 coordinates live). The frontier collapses,
> λ⋆ is at chance, and per-run selection loses to a fixed λ.
>
> On trifeature all conditions hold by construction, and λ⋆ is not merely
> selectable but **perfectly reproducible** (within-seed variance 0.0000 across
> 5 seeds) while separating the three targets (between 0.4714).
>
> **What survives regardless:** even where the family is not selectable,
> λ-conditioning still buys a better *architecture* — +3 to +7 over FactorCL and
> CoMM on MOSEI at a single fixed operating point, and on trifeature the
> simplex-trained model is better even at the operating points a 1-D λ can
> already express (best_U1 0.208 vs 0.172, evaluated on the shared diagonal).
> The benefit is a richer training distribution, not run-time adaptivity.
