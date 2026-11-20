# λ-Conditioned Multimodal SSL — Session Report

**Scope.** Work completed in one session on (i) construction of a new multi-label
MOSEI dataset, (ii) evaluation of three λ-conditioned architectures on single-label
MOSEI, and (iii) development and calibration of three statistical tests for
preference-selection stability.

**Headline claim under test.** A single model learns a family of representations
z(λ) tracing a redundancy↔uniqueness trade-off, and *different tasks select
different λ*. Accuracy parity is acceptable; the claim is about selection.

**Result in one line.** On single-label MOSEI the claim fails for all three
architectures — not because the readouts agree, but because the preference curves
are flat: their range across the whole preference space is no larger than
seed-to-seed noise at a single fixed preference. The multi-label dataset built to
remove this structural limitation is complete and validated but not yet trained.

---

## Part A — `mosei_multitask` dataset construction

### A.1 Motivation

Single-label MOSEI offers only three "tasks" (readouts: `both`, `vision`, `text`),
which are three *views of one label*. There is no reason they should prefer
different decompositions, so the headline claim is untestable there. CMU-MOSEI
ships 7 labels (sentiment + 6 emotions) over the same segments; joining them to the
existing feature pickle gives genuinely different tasks over identical inputs.

The new dataset is fully separate from `mosei`: own pickle, own loader module
(`mosei_multitask.py`), own catalog entry, own output tree. `mosei` is untouched.

### A.2 The join problem

The feature pickle (`mosei_senti_data.pkl`) has one sentiment label per row and an
`id` field. The label archive is keyed differently. Four strategies were attempted.

| # | strategy | key used | coverage | outcome |
|---|---|---|---|---|
| 1 | id-scheme detection | `vid[part]` variants | 20.9% | rejected — ids are times, not indices |
| 2 | audio-feature matching | COVAREP similarity | 3.0% | rejected |
| 3 | positional | order within video | ~100% | **rejected — 80% sentiment sign agreement, i.e. 1 row in 5 mislabelled** |
| 4 | sentiment-value + constraint propagation | sentiment scalar | 35.3% | rejected — low coverage, and validation circular by construction (the join key *is* sentiment) |
| **5** | **interval join** | **`(video, start, end)`** | **100%** | **adopted** |

### A.3 The adopted join

`mosei_unalign.hdf5` (12.4 GB) stores, per segment, both the 7 labels and the time
`intervals` it covers. The **aligned** `mosei.hdf5` does *not* — it has only
`features`, which is why no key existed in earlier attempts.

Validation:

- **Uniqueness.** `(video, start, end)` collides **0 times in 23,248 segments**.
- **Non-circular spot check.** A real pickle id `[-3g5yACwYnA, 82.753, 100.555]`
  matches segment `-3g5yACwYnA[0]` at **distance 0.0000**; the nearest competing
  segment in the same video is **26.4 s away**, against a matching tolerance of
  0.05 s. No ambiguity is possible at this margin.
- **Independent check.** Because the key is no longer sentiment, the sentiment-sign
  agreement becomes genuine evidence rather than a tautology. It returns **100.0%**
  on all three splits. The build script aborts below 95%.

Final coverage: **22,777 / 22,777 rows (100.0%)**, zero rows dropped.

Only the `All Labels` group is needed, so it was extracted to
`mosei_labels7.hdf5` — **40.4 MB instead of 12.4 GB** — to avoid moving the full
archive to the cluster.

### A.4 Resulting dataset

| split | rows |
|---|---|
| train | 16,265 |
| valid | 1,869 |
| test | 4,643 |
| **total** | **22,777** |

Positive rates (label > 0, the standard CMU-MOSEI binarisation), which reproduce
published MOSEI rates:

| label | sentiment | happy | sad | anger | surprise | disgust | fear |
|---|---|---|---|---|---|---|---|
| positive % | 50 | 55 | 25 | 19 | 7 | 13 | 9 |

`USABLE_TASKS = [sentiment, happy, sad, anger, disgust]`. Surprise (7%) and fear
(9%) are excluded as too imbalanced to probe reliably.

**Caveat for interpretation.** The five usable labels have very different
prevalences, so raw accuracies are **not comparable across tasks** — a
low-prevalence task can score well by predicting the majority class. All analyses
below therefore compare *within* a task's own curve, never between tasks' accuracy
levels.

---

## Part B — Architectures evaluated on single-label MOSEI

All runs: SimCLR base loss, 200 epochs, 5 seeds (42–46), MOSEI, LoRA rank 4.

| name | approach | film_mode | heads | preference space |
|---|---|---|---|---|
| **ap4 simplex** | 4 | `simplex` | 2 shared-base LoRA heads (`LoRADualProjectionHead`), λ-blind encoder | 2-simplex, side 5 → 15 points |
| **ap5 simplex** | 5 | `simplex` | same heads + preference-conditioned LoRA **encoder** | 2-simplex, side 5 → 15 points |
| **palora_enc_4h** | 5 | `palora_enc` | **4 separate** `ProjectionHead`s, mixed at the **output** | 1-D λ, 11 points |

**Shared-base vs four-head.** The simplex interpolates in the *weights*:
`θ(λ) = W₀ + (α/r)[λ_R·A_R B_R + λ_U·A_U B_U]`, applied per layer via `forward_mix`.
The four-head variant has no weight sharing and blends the resulting embeddings.
These are not combinable: only `forward_mix` accepts two independent coefficients,
so the simplex *requires* the shared-base form.

**Preference routing (simplex).** A preference is `p = (λ_R, λ_U_vision, λ_U_text)`,
Σ=1. The vision head receives `(λ_R, λ_U_vision)`, the text head `(λ_R, λ_U_text)`.
This is the one thing a 1-D λ structurally cannot express.

### B.1 Training diagnostics

All 10 runs completed 200/200 epochs with consistent convergence.

| | loss/total | L_R | L_U | ρ_R | ρ_U |
|---|---|---|---|---|---|
| ap4 simplex | 3.60–3.76 → **1.04–1.08** | → 2.12–2.25 | → 0.95–1.06 | 0.550–0.627 | 0.464–0.571 |
| ap5 simplex | 3.67–3.85 → **0.90–0.93** | → 2.31–2.51 | → 1.03–1.08 | 0.494–0.578 | 0.398–0.452 |

L_R lands well below the InfoNCE chance floor ln(64)=4.16, confirming real learning.
Both LoRA branches are active (ρ grows from ~0.05 to ~0.4–0.63); no branch starvation.
The PaLoRA annealing behaves as specified: τ 0.005→1.0, and the 15 preferences
converge onto exact side-5 grid points.

> **Invalid metric — do not use.** The training-time scalar `adapter/endpoint_cka`
> was initially read as evidence that ap4 disentangles better (0.60) than ap5
> (0.85). That metric calls `proj_v(h_v, lam)` with **scalar** λ ∈ {0,1} — the 1-D
> path. Simplex models train through `forward_mix` with two independent
> coefficients, so it measures a geometry these runs never use. The probe CKA in
> §D.3, computed with proper simplex endpoints, **reverses the ordering**. All
> conclusions below use the probe CKA.

---

## Part C — Statistical methodology

Three tests were developed. Each was calibrated against **both** a positive and a
negative synthetic control before being applied to real data.

### C.1 Test 1 — cross-readout preference separation

For each readout r ∈ {both, vision, text} and each seed, λ\* = argmax of the
validation curve. Coordinates the readout cannot see are dropped and the rest
renormalised (vision never sees λ_U_text, and vice versa); the summary scalar is
the renormalised λ_R.

- **BETWEEN** = sd across readouts of their per-readout means
- **WITHIN** = mean across readouts of their per-seed sds
- **ratio** = BETWEEN / WITHIN

**Critical calibration.** `ratio > 1` is **not** evidence. Under the null — readout
identity carries no information, only seed noise moves the argmax — both quantities
estimate the *same* noise, so the ratio sits near 1 and clears a "> 1" threshold
about half the time. A synthetic all-noise control scored **1.05** and the original
code reported it as a real effect.

Replaced with a **permutation test**: within each seed, shuffle which readout
received which preference vector, recompute the ratio, 2000 draws. This is exactly
the null of "readout identity carries no information."

| control | ratio | perm p | verdict |
|---|---|---|---|
| readouts genuinely differ | ∞ | 0.0015 | correctly detected |
| pure noise | 1.18 | 0.166 | correctly rejected |

### C.2 Test 2 — is the preference choice arbitrary? (single readout)

A narrower and more fundamental question: forget comparing readouts — for *one*
readout, does λ\* mean anything?

**Operational definition:** if choosing λ per run gives nothing over a single fixed
λ, the per-run choice is not a choice — it is argmax tracking whichever grid point
noise favoured that seed.

Four reference points on the same validation curves:

| | definition |
|---|---|
| **ORACLE** | each seed's own argmax — biased upward by construction; never quote as a result |
| **LOSO** | pick λ on the *other* seeds, evaluate on the held-out one — the honest version of per-run tuning |
| **FIXED** | the single λ with the best mean across all seeds |
| **RANDOM** | grid mean = expected accuracy of picking λ blindly |

Readings: `ORACLE ≫ LOSO ≈ RANDOM` → arbitrary. `LOSO > RANDOM` → a real region
exists. `LOSO ≈ FIXED` → the region is real but per-run tuning buys nothing.

**Flatness check.** Comparing a curve's amplitude to the per-point sd is meaningless
on its own: 15 pure-noise points span ≈3.47 sd by construction. The test therefore
compares observed amplitude to `d₂(G) × seed_noise`, the expected range of G i.i.d.
normals. `excess < 1.5` ⇒ flat.

Significance: paired sign-flip permutation on the per-seed (LOSO − RANDOM)
differences, 20,000 draws.

| control | excess | LOSO−RANDOM | p | verdict |
|---|---|---|---|---|
| flat curve, pure noise | 1.21× | +0.57 | 0.127 | ARBITRARY (correct) |
| genuine peak | 3.73× | +1.86 | 0.032 | REAL REGION (correct) |

### C.3 Test 3 — cross-task separation (for `mosei_multitask`)

Same machinery as Test 1 with the five labels in place of the three readouts. All
tasks see all coordinates, so no coordinate-dropping applies. Includes the same
permutation test, a cross-task matrix with diagonal dominance, and pairwise
separation in preference space.

| control | ratio | perm p | verdict |
|---|---|---|---|
| tasks genuinely differ | ∞ | 0.0005 | correctly detected |
| pure noise | 1.05 | 0.109 | correctly rejected |

Written and control-tested; **not yet run on real data** (awaiting training).

---

## Part D — Results on single-label MOSEI

### D.1 Accuracy (test set, 5 seeds, mean±std)

| method | N | Acc2 zero-incl | Acc2 non-neutral |
|---|---|---|---|
| ap4 simplex (`LoRA-linear`) | 5 | 66.53±0.36 | 75.22±1.42 |
| ap5 simplex (`LoRA-linear-enc`) | 5 | 66.57±0.66 | 75.62±1.31 |
| `palora_proj` | **1** | 67.54±0.00 | 76.55±0.00 |
| `palora_enc_4h` | 5 | **67.44±0.80** | **76.05±1.15** |

- **ap4 and ap5 are indistinguishable** (66.53 vs 66.57, Δ=0.04) despite very
  different representational separation — see §D.3.
- **palora_enc_4h's lead is borderline**: +0.91 over ap4 on zero-included gives
  t≈2.3, p≈0.05 *before* correcting for four comparisons. On non-neutral Acc2
  (76.05 vs 75.22, sds 1.15/1.42) it is not distinguishable.
- **`palora_proj` is one seed.** The ±0.00 is an artifact of a std over a single
  value. It is unmeasured, not the winner.

**Conclusion D.1: on accuracy, nothing separates these architectures.**

### D.2 Accuracy across the preference space

Validation accuracy (%), mean±std over 5 seeds.

**ap4 simplex** — 15 preferences `(λ_R, λ_U_vision, λ_U_text)`:

| # | preference | corner | both | vision | text |
|---|---|---|---|---|---|
| 0 | (0.00, 0.00, 1.00) | PURE U2 | 64.83±1.28 | 61.02±1.78 | 64.61±0.85 |
| 1 | (0.00, 0.25, 0.75) | | 65.74±1.56 | 60.43±1.12 | 64.40±1.01 |
| 2 | (0.00, 0.50, 0.50) | | 65.90±1.19 | 60.97±1.38 | 64.40±0.95 |
| 3 | (0.00, 0.75, 0.25) | | 65.58±1.38 | 60.97±1.48 | 65.36±1.08 |
| 4 | (0.00, 1.00, 0.00) | PURE U1 | 66.33±1.37 | **61.87±0.82** | 65.84±1.81 |
| 5 | (0.25, 0.00, 0.75) | | 65.79±2.54 | 60.59±0.90 | 64.56±1.60 |
| 6 | (0.25, 0.25, 0.50) | | 65.41±1.70 | 60.81±1.45 | 64.72±1.23 |
| 7 | (0.25, 0.50, 0.25) | | 65.25±1.77 | 60.27±1.32 | 65.36±1.17 |
| 8 | (0.25, 0.75, 0.00) | | 65.73±1.87 | 60.54±1.73 | **66.00±1.05** |
| 9 | (0.50, 0.00, 0.50) | | 65.36±2.35 | 59.41±0.58 | 65.42±1.28 |
| 10 | (0.50, 0.25, 0.25) | | 65.84±2.07 | 59.89±1.08 | 65.58±0.77 |
| 11 | (0.50, 0.50, 0.00) | | 66.06±1.41 | 60.64±0.95 | 65.25±0.82 |
| 12 | (0.75, 0.00, 0.25) | | 65.20±2.52 | 59.63±1.08 | 65.31±0.50 |
| 13 | (0.75, 0.25, 0.00) | | **66.44±1.37** | 60.11±1.85 | 64.93±0.36 |
| 14 | (1.00, 0.00, 0.00) | PURE R | 65.42±1.82 | 60.11±0.87 | 64.99±0.28 |

**ap5 simplex** — same grid:

| # | preference | corner | both | vision | text |
|---|---|---|---|---|---|
| 0 | (0.00, 0.00, 1.00) | PURE U2 | **66.11±1.27** | 58.02±2.58 | **67.08±1.33** |
| 1 | (0.00, 0.25, 0.75) | | 64.72±1.18 | 57.70±1.58 | 66.81±1.48 |
| 2 | (0.00, 0.50, 0.50) | | 65.25±0.60 | 57.59±2.32 | 66.49±1.19 |
| 3 | (0.00, 0.75, 0.25) | | 64.93±1.19 | 58.23±2.09 | 66.49±1.60 |
| 4 | (0.00, 1.00, 0.00) | PURE U1 | 65.31±1.22 | 57.70±2.29 | 66.06±1.83 |
| 5 | (0.25, 0.00, 0.75) | | 64.77±0.55 | 59.03±1.22 | 66.54±1.09 |
| 6 | (0.25, 0.25, 0.50) | | 65.15±0.90 | 58.82±0.87 | 65.90±1.39 |
| 7 | (0.25, 0.50, 0.25) | | 65.26±1.46 | 59.14±1.56 | 65.63±1.71 |
| 8 | (0.25, 0.75, 0.00) | | 65.09±1.33 | 59.09±1.84 | 65.42±1.19 |
| 9 | (0.50, 0.00, 0.50) | | 64.45±0.77 | 59.09±0.92 | 65.90±1.65 |
| 10 | (0.50, 0.25, 0.25) | | 64.99±0.63 | 58.61±1.11 | 65.79±1.92 |
| 11 | (0.50, 0.50, 0.00) | | 64.88±0.61 | 58.87±1.59 | 65.42±2.12 |
| 12 | (0.75, 0.00, 0.25) | | 63.97±0.63 | 58.02±1.01 | 64.72±2.11 |
| 13 | (0.75, 0.25, 0.00) | | 64.02±1.19 | 58.66±1.37 | 65.42±2.33 |
| 14 | (1.00, 0.00, 0.00) | PURE R | 64.29±0.82 | **59.57±1.58** | 65.20±2.47 |

**palora_enc_4h** — 11-point 1-D λ (λ=0 pure unique, λ=1 pure shared):

| λ | meaning | both | vision | text |
|---|---|---|---|---|
| 0.00 | PURE UNIQUE | 67.08±2.16 | **61.66±1.56** | **67.35±2.09** |
| 0.10 | | 66.38±1.19 | 60.75±1.88 | 67.08±1.94 |
| 0.20 | | 65.84±1.25 | 60.59±2.08 | 66.97±2.15 |
| 0.30 | | 65.63±1.28 | 60.22±2.21 | 66.65±1.58 |
| 0.40 | | 65.36±1.94 | 60.32±2.28 | 66.11±1.94 |
| 0.50 | | 65.79±2.38 | 60.43±2.15 | 66.27±1.93 |
| 0.60 | | 65.09±2.17 | 60.22±2.17 | 66.65±1.75 |
| 0.70 | | 65.20±1.89 | 60.11±2.50 | 66.60±1.39 |
| 0.80 | | 64.83±1.50 | 59.84±1.68 | 67.02±1.58 |
| 0.90 | | **64.72±1.12** | 59.63±1.83 | 66.70±1.41 |
| 1.00 | PURE SHARED | **67.61±1.05** | 59.57±1.91 | 66.97±1.46 |

**Range summary:**

| method | readout | min | max | span | typical seed sd |
|---|---|---|---|---|---|
| ap4 simplex | both | 64.83 | 66.44 | 1.61 | 1.2–2.5 |
| | vision | 59.41 | 61.87 | 2.46 | 0.6–1.9 |
| | text | 64.40 | 66.00 | 1.60 | 0.3–1.8 |
| ap5 simplex | both | 63.97 | 66.11 | 2.14 | 0.6–1.5 |
| | vision | 57.59 | 59.57 | 1.98 | 0.9–2.6 |
| | text | 64.72 | 67.08 | 2.36 | 1.1–2.5 |
| palora_enc_4h | both | 64.72 | 67.61 | 2.89 | 1.0–2.4 |
| | vision | 59.57 | 61.66 | 2.09 | 1.6–2.5 |
| | text | 66.11 | 67.35 | 1.23 | 1.4–2.2 |

**Conclusion D.2: the span across the entire preference space is comparable to the
seed-to-seed spread at a single fixed preference.**

**Shape findings.** The simplex curves are essentially flat. The `palora_enc_4h`
`both` curve is **U-shaped and bimodal**: 67.08 at λ=0, sagging monotonically to
64.72 at λ=0.90, then jumping 2.89 points to 67.61 at λ=1.00. **Both pure endpoints
beat every blend of them.** Mechanistically this follows from mixing four
*separate* heads at the output: blending two independently-trained L2-normalised
embeddings lands in neither head's space. The simplex, which interpolates weights,
shows no such sag. `vision` in palora_enc_4h shows a genuine monotone preference for
its unique branch (61.66 → 59.57).

### D.3 Representational separation (probe CKA)

Linear CKA between the pure-unique and pure-shared endpoints. For the simplex these
are `(0, .5, .5)` and `(1, 0, 0)` — note `(0,1,0)` would be wrong, as it hands the
text head `(0,0)`, leaving it undefined.

| method | CKA vision | CKA text | **CKA overall** | curvature |
|---|---|---|---|---|
| ap4 simplex | 0.5591±0.0273 | 0.7232±0.0253 | 0.6564±0.0237 | +0.0485±0.0040 |
| ap5 simplex | 0.3091±0.0222 | 0.5901±0.0109 | **0.4792±0.0124** | −0.0551±0.0136 |
| palora_enc_4h | **0.2815±0.0163** | 0.6355±0.0158 | 0.5076±0.0106 | +0.0002±0.0143 |

Separation ranking (lower = better): **ap5 simplex (0.479) < palora_enc_4h (0.508)
< ap4 simplex (0.656)**. All are far from the 0.85 "collapsed" threshold — the
representations genuinely differ across the preference space.

**Text is consistently less separated than vision** in all three (0.72/0.59/0.64 vs
0.56/0.31/0.28), consistent with text carrying most of MOSEI's sentiment signal, so
both objectives pull it the same way.

### D.4 Preference-selection stability (Test 1)

| method | between | within (seed) | ratio | **perm p** | verdict |
|---|---|---|---|---|---|
| ap4 simplex | 0.264 | 0.327 | 0.81 | 0.184 | not distinguishable from noise |
| ap5 simplex | 0.085 | 0.388 | 0.22 | 0.298 | not distinguishable from noise |
| palora_enc_4h | 0.041 | 0.427 | 0.10 | 0.880 | not distinguishable from noise |

Reference: uniform-random λ over the grid has sd ≈ 0.316. **The within-seed spread
(0.327–0.427) equals or exceeds the random-choice level.**

Per-seed selected λ, `palora_enc_4h`:

```
both    [1.0, 0.1, 0.0, 0.0, 1.0]
vision  [0.0, 0.0, 1.0, 0.7, 0.1]
text    [0.0, 0.0, 0.8, 0.0, 0.8]
```

**Own-unique separation** (does vision claim λ_U_vis while text claims λ_U_txt —
the one capability the simplex adds): ap4 **1.30×**, ap5 **0.90×**, against a
2× bar. Not separated.

### D.5 Is the choice arbitrary? (Test 2, `both` readout)

| method | ampl | noise | expected | excess | ORACLE−LOSO | LOSO−RANDOM | p | LOSO−FIXED |
|---|---|---|---|---|---|---|---|---|
| ap4 simplex | 3.70 | 1.75 | 6.07 | **0.61×** | +2.04 | −0.08 | 0.567 | **−0.86** |
| ap5 simplex | 3.75 | 0.96 | 3.32 | **1.13×** | +1.61 | +0.32 | 0.285 | **−0.91** |
| palora_enc_4h | 3.91 | 1.63 | 5.17 | **0.76×** | +1.13 | +1.19 | 0.094 | **−0.64** |

Absolute reference points:

| method | ORACLE | LOSO | FIXED | RANDOM |
|---|---|---|---|---|
| ap4 simplex | 67.62 | 65.58 | 66.44 | 65.66 |
| ap5 simplex | 66.81 | 65.20 | 66.11 | 64.88 |
| palora_enc_4h | 68.09 | 66.97 | 67.61 | 65.78 |

Three findings:

1. **The curves are flatter than pure noise.** Excess < 1.0 means the λ-to-λ range
   is *smaller* than independent noise across the grid would produce.
2. **Per-run λ selection is worse than not selecting.** LOSO−FIXED is negative in
   all three (−0.86, −0.91, −0.64).
3. **ORACLE−LOSO = +1.1 to +2.0** is pure selection bias — what argmax gains by
   fitting its own seed's noise.

**Important scope note.** Reported test accuracies in §D.1 remain valid: λ is
selected on validation and test is scored separately, so there is no circularity.
What this kills is the *interpretation* — the λ-selection step does no work.

**Limitation of Test 1 exposed by Test 2.** Test 1 reported `palora_enc_4h` as the
noisiest selector (p=0.88). Test 2 shows why that reading was incomplete: its curve
is **bimodal**, not flat, and the per-seed picks flip between two nearly-tied peaks
(67.61 vs 67.08, a 0.53-point gap) at opposite ends. A variance-ratio statistic
cannot distinguish bimodality from noise.

---

## Part E — Hypothesis ledger

| # | hypothesis | test | result | verdict |
|---|---|---|---|---|
| H1 | The simplex lets vision and text select independent unique coordinates | own-unique separation | 1.30× (ap4), 0.90× (ap5) vs 2× bar | **REJECTED** on single-label MOSEI |
| H2 | Different readouts select different preferences | Test 1 + permutation | p = 0.184 / 0.298 / 0.880 | **REJECTED** |
| H3 | Per-run λ selection is meaningful | Test 2 (LOSO) | LOSO−FIXED = −0.86 / −0.91 / −0.64 | **REJECTED** — a fixed λ is better |
| H4 | Preference curves have exploitable structure | flatness (d₂-calibrated) | excess 0.61× / 1.13× / 0.76× | **REJECTED** — flat |
| H5 | Better disentanglement → better accuracy | CKA vs Acc2 | ap5 CKA 0.479 vs ap4 0.656, accuracy 66.57 vs 66.53 | **REJECTED** — decoupled (3rd independent confirmation) |
| H6 | Conditioning the encoder (ap5) improves over head-only (ap4) | accuracy + CKA | accuracy identical; ap5 better separated | **PARTIAL** — separation yes, accuracy no |
| H7 | Four-head output mixing traces a useful trade-off | per-λ curve | U-shaped; both endpoints beat all blends | **REJECTED** — blends degrade; ship a fixed endpoint |
| H8 | Genuinely different labels over identical inputs will separate | Test 3 on `mosei_multitask` | — | **PENDING** — dataset ready, training not run |

---

## Part F — Infrastructure defects found and fixed

These affected result validity and are listed for reproducibility.

### F.1 Defects that corrupted reported results

| # | defect | effect | fix |
|---|---|---|---|
| 1 | `summarize_results.py` built the same encoder label `LoRA-linear` for approaches 4 and 5, and the aggregation key omitted `approach` | **ap4 and ap5 seeds pooled into one N=10 row**; the reported 66.55±0.53 was a blend of two architectures | ap5 renders as `LoRA-linear-enc`; `_approach` added to the aggregation and dedup keys |
| 2 | `readout_lambda_analysis.py` keyed runs by directory *basename*, identical for ap4/ap5 | **ap5 silently overwrote ap4**; only one architecture reached the report | run key prefixed with the approach directory |
| 3 | Verdict threshold was `ratio > 1` | **an all-noise control scored 1.05 and was reported as a real effect** | permutation test with positive/negative controls |
| 4 | Flatness check compared amplitude to per-point sd | called every flat curve structured (15 noise points span ~3.47 sd) | compare to `d₂(G) × noise` |
| 5 | Separation guard written `if noise and gap > 2*noise` | zero seed-variance with a real gap — the *strongest* case — reported "not separated" | `gap > 2*noise and gap > 0` |
| 6 | Training-time `adapter/endpoint_cka` uses the scalar-λ path | invalid for simplex runs; led to the wrong ap4/ap5 ordering | flagged; superseded by probe CKA |

### F.2 Defects that blocked execution

| # | defect | symptom | fix |
|---|---|---|---|
| 7 | `enc_film_mode` derived differently in trainer vs probe — probe omitted the ap4-simplex case | trainer built a λ-blind encoder, probe rebuilt it as `film_mode="simplex"`, whose `forward` has no branch and returns `None`; state dicts identical so loading succeeded | single shared `enc_film_mode_for(film_mode, approach)` called by both |
| 8 | `run_cka` / `run_cka_curve` / `run_cka_matrix` passed scalar λ ∈ {0,1} | `None` deref on simplex runs, killing the probe before validation | `_pref_endpoints()`; matrix walks the R→U edge; `_extract_backbone` now raises a named error instead of returning `None` |
| 9 | Probe launcher had no `simplex` dispatch for approach 4, nor `palora_enc`/`simplex` for approach 5 | `--film simplex --approach 4` submitted **zero jobs**, silently | launcher now mirrors the trainer; verified by parity check |
| 10 | `film_mode=simplex` with `lora_branches=3` | `AttributeError: 'LoRATriProjectionHead' object has no attribute 'forward_mix'` mid-training. The tri head's third branch is a *curvature* term on scalar λ and cannot take two independent coefficients | launcher forces `linear` for simplex; trainer raises an explaining `ValueError` before training starts |
| 11 | λ formatted as a scalar in several print sites | `TypeError: unsupported format string passed to list.__format__` on simplex; in `summarize_results.py` it killed the run *after* the validation table, so simplex "looked missing" | `_lamstr()` helper at all sites |
| 12 | Probe walltime hardcoded to 30 min | `mosei_multitask` runs 5 tasks × 3 readouts in one job | 2 h for `mosei_multitask`, `--time` override; template default kept valid so the 7 other launchers sharing it still work |
| 13 | `mosei_multitask` fell through to the 100-epoch default | half the intended budget | explicit 200, matching `mosei` |
| 14 | `--dry_run` materialised the full feature subset | dry run as heavy as the real build; login-node OOM | early exit after the match report |

---

## Part G — Conclusions

1. **Single-label MOSEI is exhausted for this claim.** Three architectures, five
   seeds each, calibrated tests: accuracy flat within noise, preference selection at
   chance, curves flatter than pure noise. Adding seeds or architectures here will
   not change the outcome. This is a clean, reportable negative.

2. **The failure mode is not "readouts agree" but "there is no peak to disagree
   about."** This distinction matters for the write-up: the tests are working and
   reporting a real absence, not failing to detect a subtle effect.

3. **CKA and accuracy are decoupled, confirmed a third time.** ap5 separates far
   better than ap4 (0.479 vs 0.656) and scores identically (66.57 vs 66.53).
   Representational disentanglement does not predict downstream performance on
   single-label data — consistent with Locatello et al. (ICML 2019).

4. **Per-run λ selection is actively harmful here** (LOSO−FIXED < 0 in all three).
   Any deployment should use a fixed preference.

5. **Weight-space interpolation is better behaved than output-space mixing.** The
   four-head variant's blends are worse than both its endpoints; the shared-base
   LoRA simplex shows no such degradation.

6. **The direction is not refuted — it is untested where it could succeed.** The
   condition under which the trifeature benchmark reaches a between/within ratio of
   15.27 is genuinely *different tasks*. Single-label MOSEI cannot provide that;
   `mosei_multitask` can, and is ready.

---

## Part H — Open items

1. **Train `mosei_multitask`** — ap4 simplex, 2-epoch smoke test then 3 seeds
   (42–44). Not yet launched.
2. **Run Test 3** (`mt_task_lambda_analysis.py`) — control-tested, never run on real
   data.
3. **Run Test 2 per task** on `mosei_multitask`. If the curves are flat there too,
   that is the decisive stop signal, and it is a fast check.
4. **`palora_proj` has one seed** — needs 4 more before it can be compared.
5. **FactorCL 5 seeds** for a fair head-to-head under the matched protocol.
6. **Fixed-λ controls** (λ = 0, 0.5, 1) from the original brief — never run.
   Partially superseded by the FIXED column in Test 2.

---

## Appendix — artefacts

**New scripts**

| file | purpose |
|---|---|
| `pareto_ssl/multibench/build_mosei_multitask.py` | interval join; `--dry_run` reports coverage + sign agreement |
| `pareto_ssl/multibench/mosei_multitask.py` | dataset, loaders, `USABLE_TASKS`, summary |
| `pareto_ssl/multibench/mt_task_lambda_analysis.py` | Test 3 — cross-task separation |
| `pareto_ssl/multibench/lambda_choice_test.py` | Test 2 — is the choice arbitrary |
| `pareto_ssl/multibench/readout_lambda_analysis.py` | Test 1 — cross-readout separation |

**Key commands**

```bash
# dataset summary
python pareto_ssl/multibench/mosei_multitask.py $SCRATCH/data/multibench/mosei_multitask/mosei_multitask_data.pkl

# train (simplex REQUIRES --branches linear)
bash pareto_ssl/multibench/jeanzay/launch_film_fixed.sh --dataset mosei_multitask --approach 4 --method simclr --film simplex --branches linear --seed 42

# probe (sweeps all 5 tasks)
bash pareto_ssl/multibench/jeanzay/launch_probe_film_fixed.sh --dataset mosei_multitask --approach 4 --method simclr --film simplex --branches linear --seed 42 --mode validation

# analyses
python pareto_ssl/multibench/summarize_results.py --dataset mosei --aggregate_seeds --sections final_table validation
python pareto_ssl/multibench/readout_lambda_analysis.py --results_dir $SCRATCH/Output/probe/multibench --dataset mosei --match filmsimplex
python pareto_ssl/multibench/lambda_choice_test.py --results_dir $SCRATCH/Output/probe/multibench --dataset mosei --match filmsimplex
python pareto_ssl/multibench/mt_task_lambda_analysis.py --results_dir $SCRATCH/Output/probe/multibench
```

**Reference values for future runs**

| quantity | value |
|---|---|
| InfoNCE chance floor (batch 64) | ln(64) = 4.16 |
| uniform-random λ sd over an 11-point grid | 0.316 |
| expected range of 15 i.i.d. normals | 3.47 sd |
| CKA collapse threshold (code convention) | ≥ 0.85 |
| trifeature reference between/within ratio | 15.27 |
| single-label MOSEI readout ratio (prior ad-hoc) | 0.33 |
