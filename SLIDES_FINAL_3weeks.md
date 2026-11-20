# λ-Conditioned Multimodal SSL
### Three weeks: from a negative result to a mechanism

*Complete slide deck. Every table is final and paste-ready; every number traces to
a file on disk. 16 slides + 4 backup.*

---
---

# SLIDE 1 — Title

## Preference-Conditioned Multimodal SSL
### When does a λ-family actually give you something to choose between?

**The arc, stated up front:**

> Three weeks ago we had a negative result — λ* is at chance on real data.
> Today we have an explanation for it, with a controlled experiment behind it:
> **λ only steers along axes where genuinely unique information exists**, and we
> can switch that on and off on demand.

---
---

# SLIDE 2 — Where we started

| | |
|---|---|
| **Method** | one model emits a family `z(λ)` across the redundancy↔uniqueness trade-off |
| **Promise** | choose the operating point at inference, per task |
| **Status 3 weeks ago** | λ* at chance on all real data; a fixed λ beats per-run selection |

**Prior evidence that the negative was real, not a measurement failure:**

| test | result |
|---|---|
| LOSO − FIXED, 3 arms | −0.86 / −0.91 / −0.64 (selection is *worse* than not selecting) |
| LOSO − RANDOM | −0.08 / +0.32 / +1.19 (p = 0.57 / 0.29 / 0.09) |
| ORACLE − LOSO | +2.04 / +1.61 / +1.13 — pure selection bias |
| λ* clustering, `mosei_multitask` | R² = 0.146 vs null 0.167; perm p = 0.394 |

**The question that drove the last three weeks:** *why does this work on synthetic
data and fail on real data?*

---
---

# SLIDE 3 — Method

```
preference   p = (λ_R, λ_U_vision, λ_U_text),   Σ p = 1
routing      vision head ← (λ_R, λ_U_vis)      text head ← (λ_R, λ_U_txt)
loss         L = λ_R·L_R + λ_U_vis·L_U_vis + λ_U_txt·L_U_txt
grid         side-5 triangular simplex = 15 preferences
```

**Architectures built and evaluated**

| arm | λ acts on | heads | blending |
|---|---|---|---|
| `simplex` (ap4) | projection heads | 2 shared-base LoRA | **weight** space |
| `simplex` (ap5) | + encoder | 2 shared-base LoRA | weight space |
| `palora_enc` | encoder | 4 plain | output, 1-D λ |
| `palora_enc_4h` | heads | 4 plain | output, 1-D λ |
| `simplex4h` | heads | 4 plain | `norm(w_R·ẑ_R + w_U·ẑ_U)` |
| `simplex4h_norm` | heads | 4 plain | `norm(w_R·z_R + w_U·z_U)` |
| `simplex6h` | heads | **6 plain** | **true 3-way blend** |
| `duo_txt` (new) | heads | 4 plain | **1-D**, vision axis deleted |

---
---

# SLIDE 4 — The result that survives everything

**MOSEI — matched protocol, `factorcl_based` backbone throughout**

| method | n | Acc2 zero-incl | Acc2 non-neutral |
|---|---|---|---|
| **simplex6h** | 3 | **68.18 ± 0.84** | 74.73 ± 0.29 |
| simplex4h_norm | 3 | 67.73 ± 0.61 | 73.82 ± 1.26 |
| palora_enc (ap5) | 5 | 67.44 ± 0.89 | **76.05 ± 1.28** |
| **duo_txt** | **12** | 67.42 ± 0.78 | 74.52 ± 0.90 |
| simplex4h | 3 | 67.32 ± 0.37 | 73.60 ± 1.14 |
| palora_enc_4h (ap4) | 5 | 66.81 ± 0.26 | 74.72 ± 1.07 |
| simplex (ap5) | 5 | 66.57 ± 0.73 | 75.62 ± 1.46 |
| simplex (ap4) | 5 | 66.53 ± 0.41 | 75.22 ± 1.59 |
| **CoMM** (matched) | 5 | 64.51 ± 1.06 | 68.95 ± 0.86 |
| **FactorCL** (matched) | 5 | 63.37 ± 0.65 | 70.15 ± 0.71 |

| comparison | Δ | t |
|---|---|---|
| simplex6h vs FactorCL | **+4.82** | +8.56 |
| simplex6h vs CoMM | **+3.67** | +5.42 |
| duo_txt vs FactorCL | +4.06 | +11.06 |
| duo_txt vs CoMM | +2.91 | +5.53 |
| simplex ap4 vs FactorCL | +3.17 | +9.28 |
| simplex ap4 vs CoMM | +2.02 | +3.97 |

**Claim it as *the LoRA-conditioned family beats the baselines*** — never a single
best arm (they are not separable), and never "λ-conditioning gives +4" (Slide 14).

---
---

# SLIDE 5 — Not universal: MOSI and HUMOR

**Balanced accuracy, 5 seeds, same backbone**

| MOSI | mean ± sd | Δ vs ours | t (paired) | | HUMOR | mean ± sd | Δ vs ours |
|---|---|---|---|---|---|---|---|
| GMC | **59.60 ± 3.41** | −1.35 | −0.85 | | **Ours** | **59.57 ± 0.49** | — |
| CoMM | 58.92 ± 1.97 | −0.68 | −0.69 | | FactorCL | 59.33 ± 0.89 | +0.24 |
| **Ours** | 58.24 ± 1.39 | — | — | | CoMM | 58.86 ± 1.15 | +0.70 |
| FactorCL | 55.98 ± 1.07 | **+2.26** | **+4.09 (5/5)** | | GMC | 58.77 ± 1.31 | +0.79 |

**Why MOSEI is the outlier**

| dataset | train rows | signal over chance | method spread |
|---|---|---|---|
| MOSEI | 16,265 | **+16.53** | 3.16 |
| HUMOR | 8,074 | +9.57 | **0.79** |
| MOSI | 1,284 | +8.24 | 2.94 |

On MOSI every method sits ~8 pts over chance and **plain accuracy (59.07) is below
the majority baseline (59.62)** — a floor effect, not a method failure. HUMOR's
entire four-method spread is 0.79 pts.

**Conclusion:** the gain is concentrated on MOSEI. On MOSI we beat FactorCL
(+2.26, 5/5 seeds) but neither CoMM nor GMC. On HUMOR nothing separates.

---
---

# SLIDE 6 — The hypotheses *(the spine of the talk)*

Nine falsifiable hypotheses for why real data fails.

| H | hypothesis | verdict | evidence |
|---|---|---|---|
| H1 | uniqueness must **exist** | supported, confounded | `vision ⊥ text = 54.03` (chance) |
| **H2** | uniqueness must be **separable** from redundancy | **SUPPORTED** | monotone dose–response, t = −3.78 |
| H3 | the label must **use both** modalities | supported, confounded | `concat 74.56` = `text 74.57` |
| H4 | targets must differ in **modality basis** | supported, confounded | trifeature separates, emotions don't |
| **H5** | controller dim must match live dim | **NULL** | duo_txt −0.59, t = −1.37 |
| **H6** | **gradient conflict** drives it | **REFUTED** | r(cos, Acc2) = −0.217 |
| **H7** | the **probe/metric** is blind to λ | **REFUTED** | trifeature CKA 0.93–0.99 |
| H8 | trifeature's probes sit too close to its objective | open | — |
| H9 | label noise / SNR | open | — |

**Three killed, one supported, one null.** That is the three weeks.

---
---

# SLIDE 7 — H6 REFUTED: gradient conflict is not the driver

Encoder-width sweep — the one place conflict was **manipulated**, not observed.

| arm | width | Acc2 | endpoint CKA | adj-CKA | cos_head |
|---|---|---|---|---|---|
| ap4 simplex6h | 20 | 67.71 | **0.551** | 0.947 | **−0.035** |
| ap4 simplex6h | **40** | **69.14** | 0.606 | 0.959 | +0.089 |
| ap4 simplex6h | 60 | 68.08 | 0.700 | 0.971 | +0.201 |
| ap4 simplex6h | 80 | 67.15 | 0.714 | 0.973 | +0.274 |
| ap5 palora_enc | 20 | 66.85 | **0.382** | 0.900 | **−0.084** |
| ap5 palora_enc | **40** | **68.15** | 0.494 | 0.933 | — |
| ap5 palora_enc | 60 | 67.18 | 0.559 | 0.929 | +0.217 |
| ap5 palora_enc | 80 | 66.14 | 0.586 | 0.940 | +0.264 |

```
r(cos_head, endpoint CKA) = +0.824   within-arm +0.995 / +1.000   CAUSAL
r(cos_head, Acc2)         = -0.217                                NOTHING
adjacent-λ CKA  0.947 at max conflict vs 0.959 at default         UNMOVED
```

Conflict is **controllable** and predicts separation almost perfectly. It predicts
**accuracy at nothing**, and does not touch the local flatness that makes λ*
arbitrary. Accuracy peaks at the *default* width in both arms.

*Also: `grep -c "cos_sim" pareto_ssl/benchmark.py` → **0**. Conflict was never
logged on trifeature, so no claim linking it to the trifeature success is
supportable.*

---
---

# SLIDE 8 — H7 REFUTED: it is not the probe's fault

**The hypothesis:** linear CKA and a linear probe are blind to the same class of
transformation, so λ's effect is invisible by construction.

**We finally measured trifeature — same grid, same formula as MOSEI:**

| dataset / arm | adj CKA | endpoint CKA |
|---|---|---|
| TRIFEATURE `lora_simplex` | **0.9866** | 0.8127 |
| TRIFEATURE `simplex6h` | 0.9781 | 0.7324 |
| TRIFEATURE `simplex4h_norm` | 0.9739 | 0.6838 |
| TRIFEATURE `simplex4h` | 0.9636 | 0.6178 |
| TRIFEATURE `single_per_batch` | 0.9316 | 0.3669 |
| — | | |
| MOSEI `simplex ap4` | 0.9677 | 0.6411 |
| MOSEI `simplex6h` | 0.9587 | 0.5705 |
| MOSEI `palora_enc` | 0.9366 | 0.4585 |
| MOSEI `simplex ap5` | 0.9175 | 0.4496 |

**Trifeature is inside — and at the top of — the MOSEI band.**

And the killer: `lora_simplex`, the arm with λ* within-seed variance of **exactly
0.0000**, has the **highest CKA of all five**. By the codebase's own threshold
(`≥ 0.85` = *"heads are NOT differentiating; λ sweep will be cosmetic"*), every
trifeature arm is cosmetic — including the one where λ works perfectly.

| correlation across the 5 trifeature arms | value |
|---|---|
| r(adjacent CKA, HV_λ) | **+0.801** |
| r(endpoint CKA, HV_λ) | +0.779 |
| r(adjacent CKA, best_U) | +0.723 |

Higher CKA goes with **better** quality — the opposite of the assumption.

**Two actions: (1) drop `_interpret_cka` verdicts from the paper — the threshold
has no empirical support. (2) This is the third independent CKA decoupling:
CKA↔accuracy, CKA↔λ-selectability, CKA↔frontier quality.**

---
---

# SLIDE 9 — H5 NULL: matching the controller to the data changes nothing

**MOSEI's own diagnostics say which coordinate is dead** (`encoder_sufficiency.py`,
probing encoder outputs *before* the heads):

| probe | AUC |
|---|---|
| vision only | 63.85 |
| text only | 74.57 |
| **concat** | **74.56** ← vision adds nothing |
| **vision ⊥ text** | **54.03** ← chance |
| text ⊥ vision | 69.69 |
| eff_rank vision / text | 14.87 / 10.56 of 40 |
| CKA(h_v, h_t) | 0.148 |

| λ-profile correlation | value |
|---|---|
| `λ_U_vision` | **+0.118** — dead axis |
| `λ_U_text` | **−0.794** — live axis |
| `λ_R` | +0.676 |

**So we built `duo_txt`:** a 1-D controller over (redundancy, text-uniqueness),
vision-uniqueness deleted. Structurally identical to `simplex4h_norm` — same
heads, same output mixing, same save/load — **only the preference set differs.**

```
preference  (λ, 0, 1−λ)
loss        λ·L_R + 0·L_U_vision + (1−λ)·L_U_text
```

| | Acc2 | Δ vs matched control | t |
|---|---|---|---|
| duo_txt (1-D, n=12) | 67.42 ± 0.78 | −0.59 | −1.37 |

**No difference.** The dead coordinate was **inert, not harmful**. Supports H1 over
H5: MOSEI has nothing for the third axis to select, but it costs nothing either.

---
---

# SLIDE 10 — λ* stability: a pre-registered negative

**Registered before the data existed** (in the script docstring):
H0 = λ* uniform over 15 grid points · statistic = largest cluster within 2 grid
steps · n = 12 for 94 % power · critical value 8 of 12.

| seed | % redundancy | % text-uniqueness |
|---|---|---|
| 42 | 0 | 100 |
| 43 | **100** | 0 |
| 44 | 14 | 86 |
| 45 | 7 | 93 |
| 46 | 14 | 86 |
| 47 | **100** | 0 |
| 48 | 7 | 93 |
| 49 | **100** | 0 |
| 50 | 0 | 100 |
| 51 | 14 | 86 |
| 52 | **79** | 21 |
| 53 | **100** | 0 |

```
largest cluster : 7 of 12        expected under uniform null : 6.17
p = 0.3433                       VERDICT: NOT ESTABLISHED
```

**Even with the controller restricted to the one live axis, λ* is not
reproducible.** At 94 % power this is a real negative, not an underpowered null.

**Secondary observation (post-hoc):** the values are *bimodal*, not uniform —
11 of 12 at one extreme or the other, the interior essentially never chosen.
The two attractors are not distinguishable in accuracy (67.18 ± 0.43 vs
67.77 ± 1.08, t = +1.17).

---
---

# SLIDE 11 — H2 SUPPORTED: the headline experiment

**The only experiment in the project that varies a single condition.**
Architecture, tasks, probe, grid, epochs, seeds all fixed — only `corr(U2, R)`.

**Design.** Four synthetic datasets, |R| = 15 (H(R) = 3.91 bits, harder than the
10-shape 3.32). A compensating draw holds U2's class marginal **exactly uniform**
at every level, so class imbalance cannot masquerade as the effect.

```
g(R) = R mod 10
with prob c :  U2 = g(R)              all the R-dependence lives here
otherwise   :  U2 ~ q_c               q_c(u) = (1/10 − c·P(g(R)=u)) / (1−c)
```

### First define SPAN — *say this slowly, it is the whole result*

At each of the 15 preferences we probe three accuracies.
**Span = max − min across preferences.**
Not how *good* the model is (that is max) — how much λ can **move** it.
Span ≈ 0 means λ is a knob connected to nothing.

### The result — `simclr_lora_simplex`, 5 seeds per level

| corr | u1 span | u2 span | share span | u2/u1 ratio |
|---|---|---|---|---|
| 0.00 | 0.0499 ± 0.0215 | **0.2511 ± 0.0426** | 0.3183 ± 0.0264 | 6.11 |
| 0.25 | 0.0622 ± 0.0145 | **0.1979 ± 0.0325** | 0.3119 ± 0.0320 | 3.36 |
| 0.50 | 0.0913 ± 0.0241 | **0.1488 ± 0.0555** | 0.3061 ± 0.0643 | 1.74 |

```
u2 span    r(corr, span) = -0.723   t = -3.78   n = 15   MONOTONE
u1 span    r(corr, span) = +0.670   t = +3.26   n = 15   MONOTONE
share span flat (-0.012, t = -0.39)
```

**Contaminate an axis and λ loses its grip on that axis — smoothly, in proportion
to the dose. The shared axis is untouched.**

---
---

# SLIDE 12 — Two checks that make Slide 11 believable

### Check 1 — it is NOT a label tautology

If u2 collapsed merely because "U2 became R, and share is near-ceiling at every
preference", the `unique2` curve would start **tracking** the `share` curve.

| corr | r(share, unique2) | r(share, unique1) |
|---|---|---|
| 0.00 | 0.053 | −0.441 |
| 0.25 | 0.104 | −0.646 |
| 0.50 | **−0.230** | −0.587 |

Goes the **wrong way**. `unique2` still measures something distinct from `share`;
λ genuinely lost grip rather than the two tasks merging.

### Check 2 — the frontier ROTATES, but only in one architecture

| arm | u2 span Δ | t | u1 span Δ | t | u2/u1 ratio |
|---|---|---|---|---|---|
| `lora_simplex` | **−0.1023** | **−3.27** | **+0.0414** | **+2.86** | 6.11 → 1.74 (10/10 seeds separate) |
| `simplex6h` | −0.0540 | −1.58 | −0.0020 | −0.10 | 2.82 → 2.18 |

| arm / metric | Δ | Cohen d | power at n=5 |
|---|---|---|---|
| lora_simplex / u2 | −0.1023 | −2.07 | 0.83 |
| lora_simplex / u1 | +0.0414 | +1.81 | 0.71 |
| simplex6h / u2 | −0.0540 | **−1.00** | **0.24** ← underpowered, not absent |
| simplex6h / u1 | −0.0020 | −0.06 | 0.01 ← genuinely zero |

**`simplex6h` starts already balanced** (u2/u1 = 2.82 vs 6.11; double the u1 span),
so it has no slack to rotate into.

**Report rotation as specific to `lora_simplex`.** Its u2 decline is the same
direction at d = −1.00 — *unresolved at n = 5*, not refuted.

---
---

# SLIDE 13 — Connecting to MOSEI, honestly

MOSEI shows exactly the end state the sweep produces:

| | trifeature corr→0.5 | MOSEI |
|---|---|---|
| contamination | **we imposed it** | natural, and total |
| `vision/U2 ⊥ other` | rising toward R | **54.03 = chance** |
| the affected axis | u2 span 0.2511 → 0.1488 | `λ_U_vision` = **+0.118** (dead) |
| the clean axis | u1 span 0.0499 → 0.0913 | `λ_U_text` = **−0.794** (live) |

### State the limits of the analogy on the slide

1. In trifeature we changed the **labels**; MOSEI's target (sentiment) is untouched.
2. MOSEI has **no ground-truth "vision-unique" label**, so u2-span has no
   counterpart there — the two are measured with different instruments.
3. `vision ⊥ text = 54.03` strictly means *"no vision-unique information **about
   sentiment**"*, which is weaker than "no vision-unique information".

**So the claim is: a demonstrated mechanism, plus a symptom consistent with it —
not the same quantity measured twice.** Saying this yourself is far stronger than
being asked.

**The experiment that would close it:** add a trifeature task that needs both
modalities and is *not* one of R/U1/U2 (as sentiment relates to MOSEI's streams),
then ask whether *that* task stops responding to λ_U2 as corr rises. Also answers H8.

---
---

# SLIDE 14 — Where the +4 comes from (we don't fully know)

Every λ-variant lands in **66.5–68.2 regardless of controller dimension, where λ
acts, or head count.** Baselines sit at 63.4–64.5. That is a **family-vs-family
gap, not a λ gap.**

### Two explanations tested and eliminated

| hypothesis | test | result |
|---|---|---|
| we get more probe features | FactorCL 40-d vs 80-d, same checkpoints | **−0.05** |
| | ours 128-d vs 64-d, 13 runs | **−0.69** (smaller is *better*) |

### The asymmetry that must be disclosed

| method | heads at evaluation | params | probe dim |
|---|---|---|---|
| simplex6h (ours) | 6 × ProjectionHead(40→64) | 25,584 | 128 |
| duo_txt (ours) | 4 × ProjectionHead(40→64) | 17,056 | 128 |
| FactorCL | 4 × ProjectionHead(40→40) | 13,120 | 80 |
| simplex ap4 (ours) | 2 × LoRADual(40→64) | 8,528 | 128 |
| CoMM / GMC | 1 × FusionEncoder(80→40) | 3,240 | 40 |

**Parameter count does not order the results** — FactorCL has 4× CoMM's head
budget and scores a point *below* it. A capacity-matched CoMM
(`FusionEncoder(40,128,hidden=122)` = 25,626 params, 128-d) is implemented to
close the objection outright.

**The λ-free SimCLR control was never run**, so we cannot separate "our objective
and head structure" from "λ". **Say so on the slide.**

---
---

# SLIDE 15 — Ledger

**SOLID**
- MOSEI **+3 to +7** over FactorCL and CoMM, 5 seeds, matched protocol, t = 4–11
- λ-selection negative on real data, with **calibrated and pre-registered** tests
- **H2: contaminating an axis destroys λ's control of it, monotonically**
- **H6 (conflict) and H7 (probe blindness) both REFUTED**
- **H5 (controller dimension) makes no difference**
- CKA predicts nothing downstream — three independent decouplings

**OPEN**
- Why the +4 exists (λ-free control never run)
- Whether the rotation generalises beyond `lora_simplex`
- corr75 never ran — the sweep is 3 levels, not 4
- H8 (evaluation/objective alignment), H9 (label noise)

**DEAD**
- Per-run λ selection · argmax λ* as a measurement · "different tasks pick
  different λ" · CKA thresholds as a diagnostic

---
---

# SLIDE 16 — The story in one paragraph

> Preference-conditioned multimodal SSL produces a usable, selectable family only
> when each modality carries unique predictive information that is **separable**
> from what the modalities share. We demonstrate this causally: contaminating a
> synthetic uniqueness axis destroys λ's control over that axis monotonically and
> in proportion to the contamination (r = −0.72, t = −3.78), while leaving the
> shared axis intact. Three real multimodal affect benchmarks sit at the
> degenerate end of that spectrum — MOSEI's vision stream carries nothing beyond
> text (`vision ⊥ text = 54.03`, chance) — and there λ* is at chance and a fixed
> operating point beats per-run selection. Along the way we refute two standing
> explanations: gradient conflict predicts representational separation causally
> but not accuracy, and probe blindness cannot be the cause because synthetic data
> where λ works perfectly sits in the same CKA band as real data where it fails.
> The architecture is still worth having: at a single fixed operating point it
> beats FactorCL and CoMM by 3–7 points on MOSEI. **λ-conditioning buys a better
> architecture, not run-time adaptivity.**

---
---

# BACKUP B1 — Span, with real rows

`corr00` seed 44 vs `corr50` seed 44 — the `unique2` column is the whole story.

| # | λ_R | corr00 share | corr00 **unique2** | corr50 share | corr50 **unique2** |
|---|---|---|---|---|---|
| 0 | 0.00 | 0.9673 | **0.4272** | 0.9673 | **0.4103** |
| 4 | 0.00 | 0.6786 | 0.2537 | 0.7530 | 0.3068 |
| 9 | 0.50 | 0.9673 | 0.3757 | 0.9795 | 0.4142 |
| 14 | 1.00 | 0.9913 | **0.1644** | 0.9913 | **0.3230** |
| | **span** | 0.3127 | **0.2628** | 0.2383 | **0.1094** |

Left: the knob works — 0.4272 down to 0.1644. Right: it is stuck — 0.4162 to 0.3068.

---

# BACKUP B2 — Pre-registration text

Fixed in the script docstring **before** seeds 47–53 were run:
TOL = 2 grid steps · statistic = largest tight cluster · n = 12 · α = 0.05 ·
critical value 8 of 12 · all seeds included, outliers not excluded.

---

# BACKUP B3 — Things we got wrong and caught

| # | believed | actual | caught by |
|---|---|---|---|
| 1 | linear CKA is invariant to all invertible maps | only **orthogonal + isotropic** (X@A → 0.72). The correct argument is *containment*: probe-blindness ⊇ CKA-blindness | unit test |
| 2 | 128-vs-40 probe dim is an unfair advantage | FactorCL 40→80: −0.05; ours 128→64: −0.69 | two natural experiments already in the data |
| 3 | H2 refuted (HV went *up*) | read off `best_U` instead of **span**; span shows the predicted collapse | pulling the CSVs |
| 4 | duo_txt stabilised λ* | p = 0.197 at n=5, p = 0.343 at n=12 | pre-registered null |
| 5 | `simplex4h_norm` is the best arm | single-seed artifact; `simplex6h` leads at n=3 | 2 more seeds |
| 6 | `simplex6h` fails to replicate H2 | d = −1.00 with **24 % power** — unresolved, not absent | power analysis |

**Include this slide.** It is what makes the negatives credible.

---

# BACKUP B4 — Reference constants

| quantity | value |
|---|---|
| InfoNCE chance floor (batch 64) | ln 64 = 4.16 |
| expected range of 15 i.i.d. normals (d₂) | 3.47 sd |
| E[R²] under null, 5 tasks × 5 seeds | 0.167 |
| H(R), 15 shapes vs 10 | 3.91 vs 3.32 bits |
| CKA "collapse" threshold in the code | 0.85 — **shown to be meaningless** |
| trifeature curve-shape diff (positive control) | 1.27–1.38, p = 0.0007 |
| `mosei_multitask` join coverage | 22,777 / 22,777 = 100 % |
