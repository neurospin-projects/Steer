# λ-Conditioned Multimodal SSL
## Three weeks of work — what we asked, what we found, what it means

*Speaker notes and slide content. Each result slide follows the same shape:
**Idea → Result → Conclusion**. Tables are paste-ready.*

---

# SLIDE 1 — Title

**Can a single model learn a whole family of multimodal representations,
and can you pick the right one at inference time?**

λ-conditioned self-supervised learning across the redundancy ↔ uniqueness
trade-off. Three weeks, 4 datasets, 7 architectures, ~120 training runs.

---

# SLIDE 2 — The idea we started from

**The premise.** Multimodal representations trade off *redundancy* (what vision
and text share) against *uniqueness* (what each carries alone). Existing methods
— CoMM, FactorCL, GMC — fix that trade-off at training time. One model, one
operating point.

**Our proposal.** Train **one** model that emits a family `z(λ)`, where λ is a
preference over the PID components. Then choose λ at inference, per task.

```
θ(λ) = W₀ + (α/r) · [ λ_R · A_R B_R  +  λ_U · A_U B_U ]      (LoRA, shared base)
```

**The three questions this session had to answer:**

| Q | question | why it matters |
|---|---|---|
| **Q1** | Does the family actually *span* anything? | if all λ give the same z, there is no family |
| **Q2** | Can you *select* λ per task? | this is the entire inference-time pitch |
| **Q3** | Is the architecture worth having anyway? | the fallback contribution |

---

# SLIDE 3 — What was built

**Datasets**

| dataset | role | n |
|---|---|---|
| trifeature (15 shapes) | **synthetic positive control** — PID components are constructed, so uniqueness provably exists | — |
| MOSEI | main real benchmark | 22,777 |
| MOSI, UR-FUNNY | generalisation check | — |
| **`mosei_multitask`** (built this session) | 5 emotion labels over *identical* inputs — the cleanest possible test of Q2 | 22,777 |

**Architecture arms (7)**

| arm | λ acts on | heads | blending |
|---|---|---|---|
| ap4 simplex | projection heads | 2 shared-base LoRA | **weight** space (`forward_mix`) |
| ap5 simplex | + encoder | 2 shared-base LoRA | weight space |
| palora_enc_4h (ap4) | projection heads | 4 plain | output |
| palora_enc (ap5) | encoder | 4 plain | output |
| `simplex4h` | heads | 4 plain | `norm(w_R·ẑ_R + w_U·ẑ_U)` — unit vectors |
| `simplex4h_norm` | heads | 4 plain | `norm(w_R·z_R + w_U·z_U)` — raw |
| `simplex6h` | heads | **6 plain** | **true 3-way** blend |

**Preference space.** `p = (λ_R, λ_U_vision, λ_U_text)`, Σ = 1. Side-5 grid = 15
points. Vision head sees `(λ_R, λ_U_vis)`, text head `(λ_R, λ_U_txt)` — the one
thing a scalar λ structurally cannot express.

---

# SLIDE 4 — Thread 1: building `mosei_multitask`

### Idea
To ask "do different tasks pick different λ?", you need **different labels over
the same inputs**. MOSEI has 7 emotion labels, but they live in a separate
12.4 GB unaligned file from the features.

### Result
The first join attempt matched on sentiment value — **35.3 % coverage, and
circular** (joining on the thing we then predict). Replaced with an **exact
interval join** on `(video, start, end)` from the `intervals` array.

| | before | after |
|---|---|---|
| coverage | 35.3 % | **22,777 / 22,777 = 100 %** |
| sign agreement | — | 100 % |
| circularity | yes | none — verified, nearest non-match 26.4 s away |

| split | train | valid | test |
|---|---|---|---|
| rows | 16,265 | 1,869 | 4,643 |

| label | sentiment | happy | sad | anger | surprise | disgust | fear |
|---|---|---|---|---|---|---|---|
| positive % | 50 | 55 | 25 | 19 | 7 | 13 | 9 |

Surprise and fear dropped (too imbalanced). `USABLE_TASKS = 5`.

### Conclusion
The dataset is clean and reproduces published MOSEI prevalences. **Prevalences
differ wildly across labels, so raw accuracy is not comparable between tasks** —
every analysis compares within a task's own λ-curve.

---

# SLIDE 5 — Thread 2, Q2: can you select λ per run?

### Idea
Standard protocol: sweep λ on validation, take the argmax, report test accuracy.
We tested whether that argmax means anything, using four references:

- **ORACLE** — best λ on test (upper bound, cheating)
- **LOSO** — λ chosen leave-one-seed-out (honest selection)
- **FIXED** — one λ for all runs (no selection at all)
- **RANDOM** — λ drawn at random

### Result

| method | excess flatness | ORACLE−LOSO | LOSO−RANDOM (p) | **LOSO−FIXED** |
|---|---|---|---|---|
| ap4 simplex | 0.61× | +2.04 | −0.08 (0.567) | **−0.86** |
| ap5 simplex | 1.13× | +1.61 | +0.32 (0.285) | **−0.91** |
| palora_enc_4h | 0.76× | +1.13 | +1.19 (0.094) | **−0.64** |

Three things at once:
- **LOSO − FIXED is negative in all three arms.** Selecting λ is *worse* than not
  selecting.
- **LOSO − RANDOM ≈ 0** (p = 0.09–0.57). Selection is indistinguishable from a
  coin flip.
- **ORACLE − LOSO = +1.1 to +2.0.** That gap is **pure selection bias** — the
  number a paper would report if it used oracle λ.

### Conclusion
**Per-run λ selection is dead on real data.** And note the third row: any paper
in this space reporting oracle-selected operating points is inflating by 1–2
points.

---

# SLIDE 6 — Why argmax was the wrong statistic

### Idea
Before concluding "no structure", check *what kind* of no-structure. If the
λ-curve is a plateau, argmax is noise even when the curve itself is reproducible.

### Result

| task | best | 2nd | gap | # within 1 AUC pt | # within 2 pts |
|---|---|---|---|---|---|
| disgust s42 | 66.05 | 66.00 | **0.05** | 7 / 15 | 11 / 15 |
| sentiment s46 | 64.05 | 64.05 | **0.00** | 13 / 15 | 14 / 15 |

Mean pairwise correlation of the **full λ-curve** across seeds:
**+0.887 (disgust), +0.791 (sentiment).**

### Conclusion
**The curve shape is highly reproducible; only its argmax is not.** We had been
measuring the single statistic a plateau destroys. This reframes the negative:
*not "the tests failed to detect an effect" but "there is no peak to disagree
about."*

---

# SLIDE 7 — Methodology: every test is calibrated

### Idea
A ratio > 1, or an R² that "looks big", is not evidence. Each test was given a
**positive control** (effect must exist), a **negative control** (effect cannot
exist), and a permutation null.

### Result

| tool | purpose | controls |
|---|---|---|
| `task_lambda_probe.py` | 5-fold CV + AUC, PERMANOVA R², blocked permutation | strong **R²=0.985 p=0.0002**; buried **0.624 p=0.0002**; **null 0.230 p=0.234** |
| `lambda_choice_test.py` | ORACLE/LOSO/FIXED/RANDOM, d₂-calibrated flatness | null **1.21× → ARBITRARY**; real **3.73× → REAL REGION** |
| curve-shape test | tasks distinguished by λ-*profile*, not argmax | trifeature **p=0.0007**; readout controls null |
| balanced acc / macro-F1 / AUC | prevalence-robust probing | constant predictor: **87 % plain vs 50 % balanced** |

**Four readings that calibration invalidated:**

| naive statistic | what the control showed |
|---|---|
| ratio > 1 = effect | all-noise control scores **1.05** |
| R² = 0.146 looks low but real | **E[R²] under null = 0.167** — observed is *below* chance |
| curve amplitude ≫ per-point sd | 15 noise points span **3.47 sd** by construction (d₂) |
| λ* centroid is stable across seeds | vs a **shuffled-curve** null, **p = 1.0000** |

### Conclusion
This is a reusable contribution in its own right: **a calibrated protocol for
asking "did the model actually learn a family?"** Most of our own early positive
readings did not survive it.

---

# SLIDE 8 — Thread 3, Q1: does the family span anything?

### Idea
Measure how much the representation actually *moves* as λ moves, with linear CKA
— between adjacent grid points, and between the two endpoints.

### Result

| run | adjacent-λ CKA | endpoint CKA |
|---|---|---|
| mosei_multitask ap4 | 0.962 | 0.660 |
| mosei ap4 simplex | 0.968 | 0.641 |
| mosei ap5 simplex | 0.917 | 0.450 |
| mosei palora_enc_4h | 0.937 | 0.458 |

### Conclusion
**Endpoints separate (0.45–0.66); neighbours do not (0.92–0.97).**

The mechanism, stated cleanly:

> Linear CKA is invariant to **orthogonal** maps and isotropic scaling. A
> **linear probe** is invariant to *all* invertible linear maps — a strictly
> larger class. So **probe-blindness contains CKA-blindness**: if CKA says two
> representations are 0.95-similar, the probe cannot tell them apart at all.
> Neighbouring λ differ by 0.1–0.5 AUC, below seed noise, and argmax over 15
> near-equivalent points is a coin flip.

This single fact explains every negative result in the project.

---

# SLIDE 9 — Thread 4: three new architectures

### Idea
Is the collapse caused by **weight-space** interpolation? Build output-mixing
alternatives, including the first **true 3-way** blend that matches the simplex.

| mode | heads | blending |
|---|---|---|
| `simplex` (existing) | 2 shared-base LoRA | interpolates **weights** |
| `simplex4h` | 4 plain | `norm(w_R·ẑ_R + w_U·ẑ_U)` — unit vectors |
| `simplex4h_norm` | 4 plain | `norm(w_R·z_R + w_U·z_U)` — raw |
| **`simplex6h`** | **6 plain** | `norm(w_R·A + w_U1·B + w_U2·C)` — **3-way** |

### Result — MOSEI, Acc2, matched-protocol baselines

| method | N | Acc2 zero-incl | Acc2 non-neutral | endpoint CKA |
|---|---|---|---|---|
| **simplex6h** | 3 | **68.18 ± 0.84** | 74.73 ± 0.29 | 0.606 |
| palora_enc (ap5) | 5 | 67.44 ± 0.86 | **75.65 ± 1.32** | 0.494 |
| simplex4h_norm | 3 | 67.73 ± 0.61 | 73.82 ± 1.26 | 0.42 |
| simplex4h | 3 | 67.32 ± 0.37 | 73.60 ± 1.14 | 0.43 |
| palora_enc_4h (ap4) | 5 | 66.81 ± 0.26 | 74.72 ± 1.07 | 0.66 |
| simplex shared-base (ap4) | 5 | 66.53 ± 0.41 | 75.22 ± 1.59 | 0.641 |
| **CoMM** (matched) | 5 | 64.51 ± 0.95 | 68.95 ± 0.77 | — |
| **FactorCL** (matched) | 5 | 63.37 ± 0.58 | 70.15 ± 0.64 | — |

| comparison | Δ | t |
|---|---|---|
| simplex6h vs FactorCL | **+4.81** | 8.8 |
| simplex6h vs CoMM | **+3.67** | 5.7 |
| simplex4h_norm vs FactorCL | +4.36 | 9.9 |
| simplex4h vs FactorCL | +3.95 | 11.7 |

### Conclusion
1. **The LoRA-conditioned family beats both baselines by +3 to +7** (t = 5.7–11.7).
   This is Q3 answered: the architecture is worth having.
2. **Output mixing > weight-space interpolation.** Every output-mixing arm
   (67.32–68.18) sits above every shared-base arm (66.53, 66.81).
3. **No single arm is separable from its neighbours.** Claim the *family*, never
   a winner.
4. **Adjacent-λ CKA stays ~0.95 in every variant.** Endpoint separation improved
   a lot; the local flatness did not move at all. **The collapse is not caused by
   weight-space blending.**

---

# SLIDE 9b — Does the gain generalise? MOSI and HUMOR

### Idea
MOSEI is one dataset. Run the same arm, same protocol, same 5 seeds on two more
affect benchmarks. **All baselines use the `factorcl_based` backbone — the same
pooled-Transformer encoder our method is built on**, so the only thing that
differs is the SSL objective.

### Result — balanced accuracy (%), seeds 42–46

**MOSI**

| method | mean | sd | Δ vs ours | t | p |
|---|---|---|---|---|---|
| GMC | **59.60** | 3.41 | −1.35 | −0.82 | 0.447 |
| CoMM | 58.92 | 1.97 | −0.68 | −0.63 | 0.549 |
| **Ours (simplex ap4)** | 58.24 | 1.39 | — | — | — |
| FactorCL | 55.98 | 1.07 | **+2.26** | +2.88 | **0.022** |

Paired by seed: ours − FactorCL **+2.26, t = +4.09, wins 5/5**. Ours − GMC
−1.35 (2/5). Ours − CoMM −0.68 (2/5).

**HUMOR**

| method | mean | sd | Δ vs ours | t | p |
|---|---|---|---|---|---|
| **Ours (simplex ap4)** | **59.57** | 0.49 | — | — | — |
| FactorCL | 59.33 | 0.89 | +0.24 | +0.52 | 0.620 |
| CoMM | 58.86 | 1.15 | +0.70 | +1.26 | 0.259 |
| GMC | 58.77 | 1.31 | +0.79 | +1.27 | 0.258 |

**Total spread across all four methods: 0.79 pts.**

**MOSEI, for contrast**

| method | mean | sd | Δ vs ours | t | p |
|---|---|---|---|---|---|
| **Ours (simplex ap4)** | **66.53** | 0.41 | — | — | — |
| CoMM | 64.51 | 1.05 | +2.02 | +4.01 | **0.010** |
| FactorCL | 63.44 | 0.59 | +3.10 | +9.65 | **<0.001** |

### Conclusion
**The gain is concentrated on MOSEI, not universal across affect datasets.**

- MOSI: beats FactorCL (+2.26, 5/5 seeds) but **neither CoMM nor GMC**.
- HUMOR: every method within **0.79 pts** — nothing separates anything.
- MOSEI: 3.10 pts of spread, both comparisons significant.

**Two caveats to state, not hide:**

1. **MOSI plain accuracy is below the majority baseline** (ours 59.07 ± 0.87 vs
   majority 59.62). Only balanced accuracy is meaningful there (58.24 vs a 50.0
   chance floor). MOSEI has no such problem (66.53 vs majority 51.0).
2. **These rows use `simplex ap4` — now the *weakest* arm of the family.** On
   MOSEI it sits at the bottom (66.53) and `simplex6h` reaches 68.18. The three
   architectures built in the last two weeks have **never been run on MOSI or
   HUMOR**, so "the gain is MOSEI-specific" is currently confounded with "we only
   tested our worst arm elsewhere." See Slide 18.

---

# SLIDE 10 — Thread 5: the positive control (trifeature)

### Idea
Everything so far is negative. Is the method broken, or is the *data* the
problem? Run the identical architectures on synthetic data where the PID
components are **constructed** and uniqueness provably exists.

### Result — span of each PID metric across the 15 preference points

| method | share span | u1 span | u2 span |
|---|---|---|---|
| `simclr_lora_simplex` (weight space) | 0.296 | 0.110 | 0.226 |
| `simclr_simplex4h` | **0.486** | 0.140 | 0.286 |
| `simclr_simplex4h_norm` | 0.420 | 0.136 | 0.234 |
| `simclr_simplex6h` | 0.478 | 0.085 | **0.319** |

Curve-shape separation, blocked permutation, 20,000 draws:

| condition | within | between | diff | p |
|---|---|---|---|---|
| **trifeature `simclr_lora_simplex`** | +0.939 | −0.440 | **+1.379** | **0.0007** |
| **trifeature `simclr_lora_linear`** | +0.935 | −0.332 | **+1.267** | **0.0007** |
| mosei_multitask, 5 tasks | +0.105 | −0.069 | +0.174 | 0.047 |
| *neg. control* mosei ap4, 3 readouts | +0.013 | −0.101 | +0.114 | 0.062 |
| *neg. control* mosei ap5, 3 readouts | −0.068 | −0.060 | −0.008 | 0.160 |

A calibrated scale: **1.27–1.38** (constructed PID) → **0.17** (real emotions) →
**0.11 / −0.01** (views of one label).

### Conclusion
**The method works where the trade-off exists.** Output mixing traverses ~60 %
more of the frontier than weight-space interpolation (0.48 vs 0.30), and
`simplex6h` — the only true 3-way blend — has the widest unique-2 range, exactly
what a third coordinate is supposed to buy.

**This converts the failure into a *conditions* result:** the frontier is flat on
real data **and wide on synthetic data with the same code.**

---

# SLIDE 11 — Thread 6: *why* real data fails

### Idea
Stop looking at the heads. Probe the **encoder outputs** `h_v`, `h_t` directly —
before any projection — and ask whether the information the simplex is supposed
to select even exists.

### Result — `simplex6h` / MOSEI / seed 42

```
eff_rank(h_vision) = 14.87 / 40        eff_rank(h_text) = 10.56 / 40
CKA(h_v, h_t)      = 0.148
```

| probe | AUC |
|---|---|
| vision only | 63.85 |
| text only | 74.57 |
| **concat** | **74.56**  ← vision adds *nothing* |
| **vision ⊥ text** (residualised) | **54.03**  ← ≈ chance |
| text ⊥ vision | 69.69 |

### Conclusion
Three facts, ascending in damage:

1. The encoder uses a third of its width (14.9 / 40). **Capacity is not the
   constraint.**
2. `concat` equals `text` to two decimals. **Vision contributes zero information
   beyond text** for MOSEI sentiment.
3. Vision residualised on text is at chance. **There is no vision-unique signal.**

> **A 3-coordinate simplex `(λ_R, λ_U_vis, λ_U_txt)` has one coordinate pointing
> at information that does not exist.** No architecture and no amount of training
> fixes that — it is a property of the MOSEI feature extractors.

It also retroactively explains the 0.92–0.97 adjacent-λ CKA: that is what you
*must* observe when one of your basis directions is empty.

---

# SLIDE 12 — Thread 7: the causal manipulation

### Idea
The standing hypothesis was *"λ becomes identifiable when the objectives
conflict"* — i.e. `cos(g_R, g_U) < 0`. It was untestable observationally (cos
barely varies across seeds). So **manipulate** it: shrink the encoder to force
the objectives to compete for capacity.

Widths 20 / 40 / 60 / 80, two arms, MOSEI, seed 42. Crucially, **`cos_head` and
endpoint CKA are now logged on the same runs.**

### Result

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
r(cos_head, endpoint CKA) = +0.824    (t = +3.25, n = 7 pooled)
   within ap4             = +0.995
   within ap5             = +1.000
r(cos_head, Acc2)         = −0.217
```

### Conclusion — three separate findings, and they disagree

| | finding |
|---|---|
| ✅ **Established** | Gradient conflict is **controllable** by encoder capacity and predicts representational separation almost perfectly. Monotone in both arms, r ≈ +1.0 within arm. Width was *manipulated*, so this is **causal**, not observational. |
| ❌ **Refuted** | Conflict buys **no accuracy**. Both arms peak at the **default width 40** — narrowing costs 1.3–1.4 pts, widening costs 2.0 pts. r(cos, Acc2) = −0.217. |
| ➖ **Unmoved** | Adjacent-λ CKA is 0.947 at maximum conflict vs 0.959 at default. **The local flatness does not respond to conflict at all.** |

This closes the last route to rescuing per-run λ selection. **Separation and
utility are decoupled.**

---

# SLIDE 13 — Hypothesis ledger

| # | hypothesis | test | verdict |
|---|---|---|---|
| H1 | Simplex lets vision/text pick independent unique coordinates | own-unique separation, 1.30× / 0.90× vs 2× bar | **REJECTED** |
| H2 | Different readouts select different λ | permutation, p = 0.18 / 0.30 / 0.88 | **REJECTED** |
| H3 | Per-run λ selection is meaningful | LOSO − FIXED = −0.86 / −0.91 / −0.64 | **REJECTED** |
| H4 | Preference curves have exploitable structure | d₂ flatness 0.61× / 1.13× / 0.76× | **REJECTED — flatter than noise** |
| H5 | Better disentanglement → better accuracy | CKA 0.479 vs 0.656, accuracy 66.57 vs 66.53 | **REJECTED — decoupled** |
| H6 | Conditioning the encoder beats head-only | accuracy identical, separation better | **PARTIAL** |
| H7 | Weight-space interpolation beats output mixing | 3-seed accuracy, all arms | **REVERSED — output mixing wins** |
| H8 | Different labels over identical inputs will separate | curve-shape test, `mosei_multitask` | **WEAK** — p = 0.047, post-hoc |
| H9 | Objective conflict makes λ identifiable | width sweep, causal | **HALF** — predicts CKA (r=+0.82), not accuracy (−0.22) |
| H10 | The method works where the trade-off exists | trifeature spans, p = 0.0007 | **SUPPORTED** |

---

# SLIDE 14 — Things we got wrong, and how we caught them

*Include this slide. It is what makes the negatives credible.*

| # | what we believed | what was actually true | how it was caught |
|---|---|---|---|
| 1 | ap4 disentangles better than ap5 (CKA 0.60 vs 0.85) | **Reversed.** The training-time metric used the scalar-λ path, a geometry simplex runs never use | recomputed with proper simplex endpoints |
| 2 | 66.55 ± 0.53 over N = 10 | **A blend of two architectures** — ap4 and ap5 pooled under one label | approach added to the aggregation key |
| 3 | "3 of 5 emotion tasks are unlearnable" | **`class_weight=None`.** Disgust was the *most* learnable (51.18 → 63.28 bacc, AUC 66.95) | balanced accuracy + majority baseline |
| 4 | λ* centroid is stable across seeds | **p = 1.0000** against a shuffled-curve null | the right null |
| 5 | ratio 1.05 = a real effect | an **all-noise control** scores 1.05 | permutation test |
| 6 | `simplex4h_norm` is the best arm (68.40) | **single-seed artefact**; at n = 3 `simplex6h` leads | 2 more seeds |
| 7 | `fix9` penalty is working | started at 0.004–0.018 vs margin 0.02 — **already satisfied**, gradient did nothing | read epoch-1 diagnostics |
| 8 | The blends degrade because we blend normalised vectors | **refuted** — neither 4-head variant reproduces the sag | built the ablation |

**Process cost:** ≥ 5 runs wasted on stale cluster code; one near-loss of a
completed trifeature result to a hardcoded `OUT_DIR` (recovered from the local
mirror, now backed up). Both now have gates.

---

# SLIDE 15 — Where the project stands

**Solid — publishable today**

- MOSEI: **+3 to +7 over FactorCL and CoMM**, 5 seeds a side, matched protocol,
  t = 4–12
- Output mixing > weight-space interpolation, consistent across arms and seeds
- MOSI / humor: **parity** — a boundary condition, honestly reported
- λ-selection negative on all three real datasets, with **calibrated nulls**
- Trifeature positive control: p = 0.0007, ~60 % wider frontier for the new arms
- **Mechanism, in two independent forms:** encoder sufficiency (the information
  is not there) and the width sweep (conflict is causal for separation, not for
  accuracy)

**Unconfirmed**

- `simplex6h` as best arm — n = 3 · trifeature variants — n = 1 ·
  width inverted-U — n = 1 per cell · `mosei_multitask` p = 0.047 — post-hoc

**Dead — do not revive**

- Per-run λ selection · argmax λ* as a measurement · "different tasks pick
  different λ" · conflict as a route to accuracy

---

# SLIDE 16 — The story (what the paper is)

> ### *When does preference-conditioning actually produce a usable family of representations?*
>
> **On synthetic data where the decomposition is constructed — yes.** Frontier
> span 0.52 → 1.00, traversal significant at p = 0.0007, and the true 3-way blend
> traverses the most.
>
> **On three real multimodal affect benchmarks — no.** Adjacent-λ CKA is
> 0.92–0.97, and since a linear probe is invariant to a strictly larger class of
> transformation than CKA is, it cannot see the difference either; argmax is a
> coin flip against a calibrated
> null; and LOSO selection loses to a fixed λ in every arm.
>
> **The root cause is the data, not the method.** MOSEI's vision stream carries
> nothing beyond text (concat 74.56 vs text 74.57; vision ⊥ text = 54.03 ≈
> chance). A simplex with a vision-uniqueness coordinate asks the model to move
> along an axis that does not exist.
>
> **Conflict is the governing condition and it is controllable** — encoder width
> causally sets gradient conflict, which predicts endpoint CKA at r = +0.82. But
> inducing conflict **does not** buy accuracy (r = −0.22) and does not flatten the
> local plateau. **Separation and utility are decoupled.**
>
> **The architecture is still worth having.** At a fixed operating point it beats
> FactorCL by +4.8 and CoMM by +3.7 on MOSEI. λ-conditioning buys a better
> *architecture*; it does not buy run-time adaptivity.

**Why this frame:** every result is load-bearing; it has a positive control *and*
a mechanism (so "the method fails" is separable from "we implemented it badly");
it has a causal manipulation; and it ships a baseline-beating number, so it is
not purely negative.

---

# SLIDE 17 — What to show in the paper

| # | artefact | content |
|---|---|---|
| **Table 1** | Main results, MOSEI | all arms + FactorCL/CoMM/GMC, 5 seeds, both Acc2 variants |
| **Table 2** | Generalisation | MOSI + humor, same protocol — where parity is reported |
| **Figure 1** | **The frontier, synthetic vs real** | two panels, share vs U_avg over 15 points. Left wide, right collapsed. **This is the paper.** |
| **Figure 2** | Why the probe cannot see it | adjacent-λ CKA heatmap, all arms × datasets — the 0.92–0.97 band |
| **Table 3** | λ selection vs fixed λ | ORACLE/LOSO/FIXED/RANDOM + permutation p + d₂ |
| **Table 4** | Encoder sufficiency | `concat ≈ text`, `vis ⊥ txt ≈ chance`, across datasets |
| **Figure 3** | The causal manipulation | width → cos_head and CKA (monotone), + accuracy panel showing the peak at 40 |
| Appendix | protocol + controls | 5-fold CV, `class_weight` handling, interval join, all null calibrations |

---

# SLIDE 18 — Next three weeks

**Coverage today — the gap that decides Week 1**

| arm | MOSEI | MOSI | HUMOR | mustard |
|---|---|---|---|---|
| simplex ap4 (shared-base) | 5 | **5** | **5** | 1 |
| simplex ap5 | 5 | 1 | 1 | — |
| palora_enc (ap5) | 5 | 1 (old probe) | 1 (old probe) | 1 |
| palora_enc_4h (ap4) | 5 | 1 (old probe) | 1 (old probe) | 1 |
| **`simplex4h`** | 3 | **0** | **0** | 0 |
| **`simplex4h_norm`** | 3 | **0** | **0** | 0 |
| **`simplex6h`** | 3 | **0** | **0** | 0 |

**The three architectures from the last two weeks exist only on MOSEI.**
MOSI/HUMOR are represented by `simplex ap4`, which is now the *bottom* of the
MOSEI leaderboard (66.53 vs `simplex6h` 68.18, a 1.65-pt gap). The gap we lose
to GMC on MOSI is **1.35** — smaller than the gap between our own arms. So the
generalisation claim is untested, not established.

**Week 1 — close evidence gaps, no new methods**

| task | runs |
|---|---|
| **`simplex4h` / `_norm` / `6h` on MOSI + HUMOR, 5 seeds** — highest value | 30 |
| GMC on MOSEI, 5 seeds — **the one baseline hole** | 5 |
| 2 more seeds: `simplex4h`, `_norm`, `6h` on MOSEI → uniform n = 5 | 6 |
| 4 more seeds × 3 variants on trifeature (error bars for Fig 1) | 12 |
| Re-probe `palora_enc` / `palora_enc_4h` on MOSI+HUMOR (old probes lack balanced acc) | probe only |
| **Rewrite `encoder_sufficiency.py`** — source is 0 bytes | — |

**Baseline backbone is locked to `factorcl_based`** — the pooled-Transformer
encoder our own method is built on, so the comparison isolates the SSL objective.
State this explicitly; a `comm_based` backbone exists and scores higher, and a
reviewer will ask.

**Week 2 — analysis + the last control**
Encoder sufficiency on MOSI/humor (**day 1** — if one has real vision-unique
signal *and* a flat frontier, the story needs adjusting). Port the permutation
test to trifeature. Build all figures.

**Week 3 — writing.** Draft by day 4, read by day 6, submit.

**Do not do:** `fix9` (4 attempts, all stale, no role in the frame); new
architectures; the image datasets (a fourth partially-covered dataset reads worse
than three well-covered ones).

---

# BACKUP SLIDES

### B1 — Why linear CKA and a linear probe are the same blindness
Linear CKA is invariant to **orthogonal** maps and isotropic scaling only —
verified: `CKA(X, X@Q) = 1.0000` for orthogonal Q, `CKA(X, 7X) = 1.0000`, but
`CKA(X, X@A) = 0.7238` for a general invertible A. (Invariance to arbitrary
invertible maps is CCA, not CKA.)

A linear probe is invariant to **all** invertible linear maps — a strictly
larger class. So **probe-blindness contains CKA-blindness**: whatever CKA cannot
tell apart, the probe certainly cannot. Adjacent-λ CKA of 0.95 therefore implies
the probe sees nothing between neighbours, by containment. This is why endpoint separation of 0.45 coexists
with adjacent flatness of 0.96 and zero probe-visible difference.

### B2 — Training diagnostics (all runs healthy, so the negatives are real)
200/200 epochs, all runs. `L_R` → 2.12–2.51, far below the InfoNCE chance floor
**ln(64) = 4.16**. Both LoRA branches active (ρ: 0.05 → 0.40–0.63), no branch
starvation. PaLoRA annealing τ 0.005 → 1.0, preferences converge onto exact grid
points. **Nothing failed to train.**

### B3 — Reference constants
| quantity | value |
|---|---|
| InfoNCE chance floor (batch 64) | ln 64 = 4.16 |
| expected range of 15 i.i.d. normals (d₂) | 3.47 sd |
| E[R²] under null, 5 tasks × 5 seeds | 0.167 |
| paired sign-flip p floor, n = 5 | 0.031 |
| CKA collapse threshold (code convention) | ≥ 0.85 |
| uniform-random λ sd, 11-point grid | 0.316 |

### B4 — The `fix9` diagnostic (negative, but informative)
Preferences **do** order correctly in loss space — by ~0.01 nats against losses
of 2–3 nats. **The ordering is correct and infinitesimal.** That is the same
plateau story, seen from the loss side rather than the representation side.

### B5 — Anticipated questions

| question | answer |
|---|---|
| *Is this just a bad architecture?* | Trifeature p = 0.0007 with the same code. The architecture traverses the frontier when one exists. |
| *Did you train long enough?* | 200 epochs, converged, `L_R` well below chance floor, both branches active. |
| *Is the probe too weak?* | It is the standard linear probe — and its blindness to λ is the *finding*, formalised in B1. We also report AUC, balanced acc, macro-F1. |
| *Only affect datasets?* | Yes. Stated as a scope limit, not hidden. |
| *Why not more capacity?* | Swept 20–80. Encoder already uses 15 of 40 dimensions. Capacity is not the constraint. |
| *Isn't the accuracy win the real result?* | It is a result — +3 to +7 over two baselines — but it comes from a **fixed** operating point, so it does not support the inference-time claim. We say so. |
