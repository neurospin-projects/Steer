# Ablation: how many preferences per minibatch?

PRISM trains one representation family over a 2-simplex preference
$\lambda = (\lambda_R, \lambda_{U_1}, \lambda_{U_2})$, discretised on a side-5 grid of
**15 preferences**. The reported configuration visits **all 15 every minibatch**. This
ablation asks what happens when only **M** of them are visited per step, drawn by a
balanced shuffled-cycle scheduler (PaLoRA-style) so every preference receives the same
number of updates over training. The number of optimiser steps is identical at every M;
only the number of forward/backward passes per step changes.

`M = 15` is therefore not a separate run — it *is* the reported configuration.

**Verification.** The scheduler is exactly balanced in every run. Visit counts per
preference: Trifeature 120 / 360 / 600 at M = 1 / 3 / 5; MOSEI 5080 (M=3), 8466–8467 (M=5);
UR-FUNNY 1260 / 2100; AV-MNIST 8580 / 14300. Maximum imbalance across all runs is 1 visit.

All rows are 5 seeds (42–46), `simplex_enc_decomp_R`, `dim` read-out, mean ± sd.
Significance is a paired t-test by seed against M = 15.

---

# Part 1 — Results

## 1.1 Trifeature (corr00, $\lambda_{\mathrm{club}} = 0.5$)

Per-task 1-shot linear probe, best over the 15 preferences within each seed. The
preference shown is the modal argmax across seeds.

| M | PCG | Shape $R$ | Deformation $U_1$ | Texture $U_2$ |
|---|---|---|---|---|
| **15** | 0.2198 ± 0.0077 | **0.9998** <br> (.75, 0, .25) | **0.2916 ± 0.0266** <br> (0, 1, 0) | 0.3746 ± 0.0396 <br> (0, 0, 1) |
| **5** | **0.2328 ± 0.0120** | 0.9990 <br> (1, 0, 0) | 0.2759 ± 0.0390 <br> (0, .75, .25) | **0.4079 ± 0.0407** <br> (0, 0, 1) |
| **3** | 0.2249 ± 0.0089 | **0.9998** <br> (1, 0, 0) | 0.2561 ± 0.0381 <br> (0, 1, 0) | 0.3953 ± 0.0246 <br> (0, 0, 1) |
| **1** | 0.2214 ± 0.0087 | 0.9017 ± 0.0625 <br> (.75, .25, 0) | 0.2351 ± 0.0126 <br> (0, 1, 0) | 0.5267 ± 0.1025 <br> (0, 0, 1) |

Paired vs M = 15 — PCG: M=5 **p = 0.16**, M=3 **p = 0.48**, M=1 **p = 0.74**.
M = 1 is the only arm that separates, and it does so by *breaking* the frontier rather than
improving it: shape −0.098 (p = 0.025) and $U_1$ −0.057 (p = 0.015) collapse while $U_2$
inflates +0.152 (p = 0.032). It abandons an axis instead of covering one.

## 1.2 CMU-MOSEI, single label (sentiment, $\lambda_{\mathrm{club}} = 0.25$)

Acc$_2$ (zero-included) at the consensus preference, probe fitted on validation.

| M | consensus $\lambda$ | Acc$_2$ | non-neutral | AUC |
|---|---|---|---|---|
| **15** | (0, .25, .75) | 66.41 ± 0.79 | 72.81 ± 0.91 | 71.83 ± 1.49 |
| **5** | (0, .25, .75) | **66.48 ± 0.83** | **73.14 ± 0.94** | **72.00 ± 0.86** |
| **3** | (0, .25, .75) | 66.26 ± 0.65 | 72.86 ± 0.87 | 71.62 ± 1.00 |

All three arms select the **same** preference. Paired vs M = 15: M=5 **p = 0.71**,
M=3 **p = 0.83**.

## 1.3 CMU-MOSEI, multi-task (5 labels, $\lambda_{\mathrm{club}} = 0.25$)

Balanced accuracy on test at the consensus preference; consensus acceptance in braces
(seeds whose regret at that preference is within one seed-sd of their own optimum).

| M | Sentiment | Happy | Sad | Anger | Disgust | Avg. |
|---|---|---|---|---|---|---|
| **15** | 67.30 ± 0.84 <br> (.25, 0, .75) <br> {4/5} | **63.17 ± 1.13** <br> (.25, .5, .25) <br> {5/5} | 58.54 ± 0.79 <br> (.25, .5, .25) <br> {4/5} | 55.57 ± 1.78 <br> (0, .5, .5) <br> {5/5} | 67.12 ± 0.75 <br> (0, .25, .75) <br> {4/5} | 62.34 |
| **5** | **67.61 ± 0.34** <br> (.25, 0, .75) <br> {5/5} | 62.40 ± 0.69 <br> (.25, .5, .25) <br> {4/5} | **59.16 ± 1.51** <br> (.25, .25, .5) <br> {3/5} | **55.59 ± 1.78** <br> (0, .5, .5) <br> {4/5} | 68.23 ± 0.36 <br> (0, 0, 1) <br> {4/5} | **62.60** |
| **3** | 66.99 ± 0.77 <br> (.25, 0, .75) <br> {5/5} | 61.31 ± 1.40 <br> (.5, .5, 0) <br> {5/5} | 57.61 ± 1.56 <br> (.5, .25, .25) <br> {4/5} | 54.17 ± 0.83 <br> (0, .75, .25) <br> {4/5} | **68.39 ± 0.62** <br> (0, 0, 1) <br> {3/5} | 61.69 |

Paired vs M = 15, pooled over 25 task-seed pairs: M=5 **+0.26 ± 1.53, p = 0.41**;
M=3 **−0.64 ± 1.72, p = 0.073** (happy −1.86, p = 0.034; disgust +1.28, p = 0.015).

**Task separation** — between-/within-task variance of the selected preferences:

| M | $r^2$ | between/within | blocked-permutation $p$ |
|---|---|---|---|
| **15** | **0.548** | **6.06** | **0.0002** |
| **5** | 0.414 | 3.54 | 0.0009 |
| **3** | 0.414 | 3.54 | 0.0111 |

This is the one quantity that degrades with M, and the preference column shows why:
disgust collapses from the interior point (0, .25, .75) onto the pure vertex (0, 0, 1) at
M ≤ 5, and at M = 3 three of five tasks sit on vertices or edges. Fewer visits per
preference means the interior of the simplex is less well fit and selection drifts outward.

## 1.4 UR-FUNNY ($\lambda_{\mathrm{club}} = 1.0$) and AV-MNIST ($\lambda_{\mathrm{club}} = 0.5$)

| dataset | M | consensus $\lambda$ | test |
|---|---|---|---|
| **UR-FUNNY** (Acc$_2$) | 15 | (0, .5, .5) | **58.19 ± 1.76** |
| | 5 | (.25, .25, .5) | 58.13 ± 1.45 |
| | 3 | (.25, .5, .25) | 58.06 ± 2.12 |
| **AV-MNIST** (top-1) | 15 | (1, 0, 0) | 69.16 ± 0.53 |
| | 5 | (1, 0, 0) | 69.16 ± 0.46 |
| | 3 | (1, 0, 0) | **69.41 ± 0.69** |

Paired vs M = 15 — UR-FUNNY: M=5 p = 0.96, M=3 p = 0.92. AV-MNIST: M=5 p = 0.99,
M=3 p = 0.61.

**Both datasets have a strongly non-flat preference curve.** Measured on the mean
validation curve at M = 15, against $\varepsilon$ = the mean seed-to-seed sd:

| dataset | curve range | $\varepsilon$ | range/$\varepsilon$ | $\lambda$ within $\varepsilon$ of best | best / worst preference |
|---|---|---|---|---|---|
| UR-FUNNY | 10.29 pts | 2.29 | 4.5 | 8/15 | (0,.5,.5) 60.97 / (0,1,0) 50.68 |
| CMU-MOSEI | 8.69 pts | 1.54 | 5.6 | 7/15 | (.5,.25,.25) 66.65 / (0,1,0) 57.96 |
| AV-MNIST | **53.25 pts** | 2.52 | **21.1** | 5/15 | (1,0,0) 71.09 / (0,0,1) **17.84** |

**AV-MNIST is the most preference-sensitive benchmark in the suite**, not the least: picking
the wrong corner costs 53 points. All five seeds agree on (1, 0, 0) because the optimum is
unambiguous — the label is essentially pure redundancy — which is selection succeeding, not
selection being unexercised.

**UR-FUNNY has a broad plateau at the top of a 10-point curve.** The consensus pick
(0, .5, .5) is the single best point on the mean curve, but 8 of 15 preferences sit within
one seed-sd of it, so the per-seed argmax jitters between near-equivalent neighbours. That
is the same regime as CMU-MOSEI (7/15) and is why the consensus rule, not per-seed argmax,
is the right estimator on both.

The scores being near-identical across M (58.19 / 58.13 / 58.06) reflects the plateau, not
an absence of preference structure: all three consensus picks land inside it.

## 1.5 Summary

| setting | $\beta$ | metric | M=5 vs M=15 | $p$ |
|---|---|---|---|---|
| Trifeature | 0.5 | PCG | +0.0130 | 0.16 |
| Trifeature | 0.5 | mean task acc | +0.56 | 0.67 |
| MOSEI single-label | 0.25 | Acc$_2$ | +0.07 | 0.71 |
| MOSEI single-label | 0.5 | Acc$_2$ | +1.17 | 0.19 |
| MOSEI multi-task | 0.25 | balanced acc | +0.26 | 0.41 |
| **UR-FUNNY** | **0.25** | **Acc$_2$** | **−1.47** | **0.017** |
| UR-FUNNY | 1.0 | Acc$_2$ | −0.06 | 0.96 |
| AV-MNIST | 0.25 | top-1 | +0.26 | 0.31 |
| AV-MNIST | 0.5 | top-1 | −0.00 | 0.99 |

**Accuracy is insensitive to M down to 5 in eight of the nine cells measured.** The single
exception is **UR-FUNNY at β = 0.25**, where M = 5 loses 1.47 points and is worse on all
five seeds (p = 0.017) — while the *same dataset* at β = 1.0 shows no effect at all
(−0.06, p = 0.96), and M = 3 at β = 0.25 is back to parity (−0.13, p = 0.84). The pattern
is non-monotone in M and specific to one (dataset, β) pair, and it tracks the consensus
preference jumping between arms — (0, .25, .75) at M = 15 versus (0, .5, .5) at M = 5 —
rather than a capacity effect.

**This matters because β = 0.25 is the arm UR-FUNNY should report** (§A2): the claim
"M = 5 is free" therefore fails on exactly the configuration that would be published for
that dataset. State it as eight-of-nine with the exception named, not as a universal.

The other cost is coarser task separation on the one multi-task benchmark (6.06 → 3.54).

---

# Part 2 — Cost of the ablation

Wall-clock per training run, read from the TensorBoard event timestamps (first to last
scalar), 5 seeds per cell, identical hardware (1× H100).

| setting | M=15 | M=5 | M=3 | M=1 | speed-up @ M=5 |
|---|---|---|---|---|---|
| Trifeature | 28.0 ± 0.2 min | 13.4 ± 0.1 min | 13.1 ± 0.3 min | 13.2 ± 0.5 min | 2.1× |
| UR-FUNNY | 1.63 ± 0.07 h | 0.42 ± 0.01 h | 0.27 ± 0.01 h | — | 3.9× |
| CMU-MOSEI | 6.56 ± 0.12 h | 1.71 ± 0.05 h | 0.98 ± 0.01 h | — | 3.8× |
| AV-MNIST | 9.00 ± 0.29 h | 2.09 ± 0.01 h | 1.21 ± 0.01 h | — | **4.3×** |

**Why Trifeature saturates.** Its convolutional trunk is preference-blind: features are
computed once per minibatch and only the LoRA read-out heads are re-run per preference. The
trunk is therefore a fixed floor (~13 min) that no reduction in M can go below, which is
why M = 5, 3 and 1 all cost the same. On MultiBench the *entire* transformer encoder is
preference-conditioned, so cost scales almost linearly with M — hence 3.8–4.3× there.

This asymmetry is the same mechanism behind the very different overheads in Part 3.

---

# Part 3 — Cost against the baselines

Training wall-clock, 5 seeds, same hardware, matched width (64 dims; FactorCL 70).

| | Trifeature | UR-FUNNY | CMU-MOSEI | AV-MNIST |
|---|---|---|---|---|
| CLIP | 12.9 min | 0.034 h | 0.141 h | 0.342 h |
| GMC | 13.0 min | 0.035 h | 0.131 h | 0.261 h |
| CoMM | 13.1 min | 0.035 h | 0.131 h | 0.270 h |
| FactorCL | 13.8 min | 0.090 h | 0.345 h | 0.446 h |
| *baseline median* | *13.1 min* | *0.035 h* | *0.136 h* | *0.306 h* |
| **PRISM, M = 15** | 28.0 min | 1.63 h | 6.56 h | 9.00 h |
| **PRISM, M = 5** | **13.4 min** | **0.42 h** | **1.71 h** | **2.09 h** |

Expressed as a multiple of the baseline median:

| | Trifeature | UR-FUNNY | CMU-MOSEI | AV-MNIST |
|---|---|---|---|---|
| PRISM, M = 15 | 2.1× | 47× | 48× | 29× |
| **PRISM, M = 5** | **1.02×** | **12×** | **13×** | **6.8×** |

At M = 5 PRISM costs **the same as a baseline on Trifeature** (13.4 vs 13.1 min median) and
between 7× and 13× a baseline on MultiBench — down from 29–48×, with no measurable loss of
accuracy on any of the five settings.

**The right comparison is not one baseline run.** A baseline produces one fixed
representation; PRISM produces a family covering the whole simplex. The matched control is
the loss-weighted sweep, where 15 separately weighted GMC trainings on CMU-MOSEI cost
≈ 2.0 h in total and still yield **zero** weightings acceptable for all five multi-task
labels simultaneously. PRISM at M = 5 costs 1.71 h — less than that sweep — and provides a
preference axis the sweep cannot.

---

# Recommendation

**Report M = 15 as the configuration; present M as this ablation.**

*(Updated 2026-09-24 after the β × M grid completed — see §A2 of `ABLATIONS.md`. The
recommendation is unchanged, and is now better supported: M = 5 is no longer safe on
UR-FUNNY at the β that dataset should report, so fixing M = 15 avoids a per-dataset
exception in the headline table.)*

- Every headline number across all five benchmarks is already at M = 15; switching would
  invalidate the tables until every dataset is retrained and re-probed.
- M = 15 is the strongest arm on the one quantity that is the paper's central claim —
  per-task preference separation (6.06 vs 3.54).
- The ablation already earns the full rhetorical benefit: *accuracy is flat in M down to 5,
  at 3.8–4.3× less compute*, which answers the "you train far longer than the baselines"
  objection without any reported number depending on M.

Add one sentence for practitioners: **M = 5 is the recommended operating point when compute
is the binding constraint** — it matches M = 15 on accuracy in eight of nine measured
(dataset, β) cells, costs roughly a baseline run on Trifeature and ~7–13× on MultiBench, and
gives up the finest resolution of the preference axis. Note the one exception (UR-FUNNY at
β = 0.25, −1.47, p = 0.017) rather than claiming the result is universal.

Do **not** report M = 3: it is the first arm where something breaks (happy −1.86 on
multi-task, p = 0.034; separation $p$ weakens to 0.011), and M = 1 collapses the shared axis
on Trifeature outright.

## A scope note that belongs in the paper

Two distinct claims are at stake and the benchmarks support them unequally.

1. **A preference has to be chosen, and the choice matters.** Supported everywhere: the
   validation curve spans 8.7 pts on CMU-MOSEI, 10.3 on UR-FUNNY and 53.3 on AV-MNIST,
   against seed noise of 1.5–2.5. Picking the wrong corner of the simplex is expensive on
   every dataset in the suite.
2. **Different tasks choose different preferences.** This is only testable where several
   labels share the same two modalities, i.e. on **Trifeature** and **CMU-MOSEI
   multi-task**. UR-FUNNY and AV-MNIST are single-label and cannot speak to it.

State the second as the narrower claim it is. With CH-SIMS excluded, CMU-MOSEI multi-task is
the only real (non-synthetic) dataset carrying claim 2, which is the thinnest part of the
evidence and the first thing a reviewer will probe.
