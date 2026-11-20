# λ-Conditioned Multimodal SSL — Session Report II

**Continues** `REPORT_lambda_stability_session.md`. That report closed with:
*single-label MOSEI exhausted, `mosei_multitask` built but untrained, λ-selection
negative across three architectures.*

This report covers what happened after: properly-seeded baselines, the
`mosei_multitask` verdict, three probe-methodology corrections that each changed a
conclusion, four new architectures, and a mechanistic hypothesis that is **not yet
established**.

**One-line summary.** The architecture beats the baselines on MOSEI by 3–7 points
with five seeds a side (t = 4–10). The λ-selection claim remains negative
everywhere, and we now have a candidate mechanism — the two objectives do not
conflict, so there is no Pareto front to trace — which the current logs
**cannot** test because the two relevant metrics were never recorded on the same
runs.

---

## Part A — The headline result: MOSEI vs properly-seeded baselines

Baselines probed with `--mode matched` (the fair-comparison protocol); LoRA arms
with `--mode validation`. Five seeds each side.

| method | N | Acc2 zero-incl | Acc2 non-neutral |
|---|---|---|---|
| **palora_enc_4h** | 5 | **67.44 ± 0.80** | **76.05 ± 1.15** |
| ap5 simplex | 5 | 66.57 ± 0.66 | 75.62 ± 1.31 |
| ap4 simplex | 5 | 66.53 ± 0.36 | 75.22 ± 1.42 |
| CoMM (matched) | 5 | 64.51 ± 0.95 | 68.95 ± 0.77 |
| FactorCL (matched) | 5 | 63.37 ± 0.58 | 70.15 ± 0.64 |

| comparison | Δ zero-incl | Δ non-neutral | t |
|---|---|---|---|
| palora_enc_4h vs FactorCL | **+4.07** | **+5.90** | 9.3 |
| palora_enc_4h vs CoMM | **+2.93** | **+7.10** | 5.3 |
| ap5 simplex vs FactorCL | +3.20 | +5.47 | 8.2 |
| ap4 simplex vs FactorCL | +3.17 | +5.07 | 10.4 |
| ap5 simplex vs CoMM | +2.06 | +6.67 | 4.0 |
| ap4 simplex vs CoMM | +2.02 | +6.27 | 4.4 |

**Three caveats that must travel with these numbers:**

1. The **three LoRA arms are not distinguishable from each other**
   (palora_enc_4h over ap5 simplex: t ≈ 1.7). The defensible claim is *the
   LoRA-conditioned family beats the baselines*, never *palora_enc_4h is best*.
2. FactorCL's earlier single-seed value (64.40) **flattered it**; the 5-seed
   matched mean is 63.37, so the true margin is larger than first reported.
3. CoMM is the stronger baseline on zero-included and the weaker on non-neutral.
   Report both — choosing one looks selective.

### A.1 The gains do not generalise to the smaller affect datasets

Balanced accuracy, 5 seeds each side.

| MOSI | N | bacc | | HUMOR | N | bacc |
|---|---|---|---|---|---|---|
| gmc | 5 | **59.60 ± 3.05** | | **simplex ap4** | 5 | **59.57 ± 0.44** |
| comm | 5 | 58.92 ± 1.76 | | factorcl | 5 | 59.33 ± 0.80 |
| **simplex ap4** | 5 | 58.24 ± 1.24 | | comm | 5 | 58.86 ± 1.03 |
| factorcl | 5 | 55.98 ± 0.96 | | gmc | 5 | 58.77 ± 1.17 |

MOSI: vs factorcl **+2.26 (t = 3.22)**, but vs comm −0.68 and vs gmc −1.35.
HUMOR: every margin ≤ +0.79, all t ≤ 1.42 — **not significant**.

| dataset | best margin over baselines | t |
|---|---|---|
| **MOSEI** | **+2.93 to +7.10** | **4.0 – 10.4** |
| MOSI | −1.35 to +2.26 | −0.9 – 3.2 |
| humor | +0.24 to +0.79 | 0.6 – 1.4 |

**Conclusion A: gains are concentrated on MOSEI; the method is at parity on MOSI
and humor.** With MOSI's gmc at ±3.05, "parity" there means "no effect larger
than ~3 points."

---

## Part B — `mosei_multitask`: the answer, after three probe corrections

Each correction changed a conclusion. They are listed in order because the
sequence matters: two intermediate "findings" were artifacts.

### B.1 Correction 1 — plain accuracy on imbalanced labels

Three of five labels appeared unlearnable (at or below their majority-class
floor). This drove a "three of five tasks are broken" conclusion.

### B.2 Correction 2 — the classifier was majority-biased

`LogisticRegression` was fitted with `class_weight=None` and its `C` tuned on
plain accuracy. On a skewed label both push the model toward constant prediction.
Adding `class_weight='balanced'` and AUC:

| task | majority | plain acc | balanced acc (before → after) | **AUC** |
|---|---|---|---|---|
| sentiment | 51.0 | 60.02 | 60.01 → 60.01 | 63.67 |
| happy | 53.6 | 58.69 | 58.07 → 58.07 | 61.48 |
| sad | 75.8 | 57.44 | 51.20 → 54.98 | 57.35 |
| anger | 77.0 | 55.20 | 50.08 → 52.33 | 54.07 |
| **disgust** | 82.7 | 66.98 | **51.18 → 63.28** | **66.95** |

**`disgust` was the most learnable task of the five, not the least.** The earlier
conclusion was a probe artifact. Four of five tasks carry real signal (AUC 57–67).

### B.3 Correction 3 — argmax on a plateau

`sad` had shown a stable preference (λ_R = 0.00 in all five seeds, separating from
all four other tasks at 2.4–3.8×). Under the corrected probe its λ* scatters
across the whole simplex. **That stability was an artifact of the biased
classifier**, not a property of the representation.

### B.4 The verdict, at high precision

`task_lambda_probe.py`: 5-fold CV × 3 probe seeds, AUC selection, 5 training
seeds, multivariate (PERMANOVA-style) statistics with a **blocked** permutation
test (task labels shuffled *within* each training seed, since tasks in one run
share an encoder).

```
between-task dispersion : 0.5831
within-task  dispersion : 0.6315
between/within ratio    : 0.853
task-explained variance : R² = 0.1457   (null expectation 0.1667)
blocked permutation p   : 0.3937        -> NOT DISTINGUISHABLE FROM SEED NOISE
```

**R² is below its null expectation.** With a materially better instrument, four
genuinely learnable tasks, and five seeds, task identity explains no λ* variance.

Per-task AUC curve amplitude:

| task | curve span | best AUC |
|---|---|---|
| **disgust** | **6.07 ± 1.59** | 66.71 ± 0.83 |
| sentiment | 3.38 ± 0.77 | 65.31 ± 1.72 |
| anger | 2.55 ± 1.14 | 58.16 ± 2.03 |
| sad | 2.48 ± 1.45 | 59.22 ± 1.42 |
| happy | 2.22 ± 0.83 | 63.76 ± 1.02 |

`disgust` spans 6–8 AUC points across the simplex — λ matters a great deal for it
— yet its λ* location is not reproducible.

**Conclusion B: five learnable tasks over identical inputs do not select different
preferences.** H8 from Report I is answered, and answered on firm ground.

---

## Part C — Why argmax was the wrong readout

The plateau explains the whole pattern:

| task | best | 2nd | gap | #within 1 AUC pt | #within 2 pts |
|---|---|---|---|---|---|
| disgust seed42 | 66.05 | 66.00 | **0.05** | 7 / 15 | 11 / 15 |
| disgust seed46 | 67.54 | 67.20 | 0.34 | 2 | 5 |
| sentiment seed46 | 64.05 | 64.05 | **0.00** | 13 / 15 | 14 / 15 |

**Mean pairwise correlation of the full λ-curve across seeds: +0.887 (disgust),
+0.791 (sentiment).** The curve *shape* is highly reproducible; only its argmax
is not. We had been measuring the one statistic a plateau destroys.

### C.1 The curve-shape test

Testing whether tasks have distinguishable λ-*profiles*, after subtracting the
global profile shared by all tasks. Blocked permutation, 20 000 draws.

| condition | within | between | diff | p |
|---|---|---|---|---|
| **trifeature `simclr_lora_simplex`** | **+0.939** | **−0.440** | **+1.379** | **0.0007** |
| **trifeature `simclr_lora_linear`** | **+0.935** | **−0.332** | **+1.267** | **0.0007** |
| mosei_multitask, 5 tasks (CV+AUC) | +0.105 | −0.069 | +0.174 | 0.047 |
| mosei_multitask, 5 tasks (old probe) | +0.088 | −0.063 | +0.151 | 0.026 |
| *negative control* mosei ap4, 3 readouts | +0.013 | −0.101 | +0.114 | 0.062 |
| *negative control* mosei ap5, 3 readouts | −0.068 | −0.060 | −0.008 | 0.160 |

The test is **validated**: p = 0.0007 where the effect must exist (trifeature's
tasks *are* the PID components), null on single-label MOSEI where it structurally
cannot, and it reproduces across two independent measurement pipelines on
`mosei_multitask`.

**But the MOSEI signal is weak and post-hoc.** The test was designed after
observing the plateau; p ≈ 0.03–0.05 with n = 25; and both rows use the same five
encoders, so it shows robustness to measurement, not replication on new data.

A calibrated scale emerges: **1.27–1.38** (constructed PID components) → **0.17**
(real emotion labels) → **0.11 / −0.01** (views of one label).

---

## Part D — New architectures

Four output-mixing variants were built to test where the collapse comes from.

| mode | heads | blending |
|---|---|---|
| `simplex` (existing) | 2 shared-base LoRA | interpolates **weights** via `forward_mix` |
| `simplex4h` | 4 plain, 2/modality | `norm(w_R·ẑ_R + w_U·ẑ_U)` — blends **unit** vectors |
| `simplex4h_norm` | 4 plain, 2/modality | `norm(w_R·z_R + w_U·z_U)` — blends **raw**, normalises once |
| `simplex6h` | 6 plain, 3/modality | `norm(w_R·A + w_U1·B + w_U2·C)` — **true 3-way** |

MOSEI, seed 42:

| method | Acc2 | CKA | adj-CKA | min | max | span | **interior sag** |
|---|---|---|---|---|---|---|---|
| simplex (shared-base) | 66.25 | 0.66 | 0.97 | 64.34 | 68.36 | 4.02 | 0.00 |
| simplex4h | 67.46 | 0.43 | 0.95 | 64.61 | 67.56 | 2.95 | +0.27 |
| **simplex4h_norm** | **68.40** | **0.42** | 0.95 | 63.27 | 67.83 | 4.56 | 0.00 |
| palora_enc_4h (1-D λ) | 68.15 | 0.49 | 0.93 | 65.15 | 68.36 | 3.21 | **−2.14** |

**The hypothesis was refuted.** palora_enc_4h's U-shaped curve was attributed to
blending two already-L2-normalised embeddings. Neither 4-head variant reproduces
the sag. The remaining difference is that palora_enc_4h conditions the
**encoder** on λ while these keep it λ-blind — so the interior collapse is an
*encoder* effect, not head blending.

**Unplanned result:** `simplex4h_norm` gives the best MOSEI accuracy (68.40) *and*
the lowest CKA (0.42) — the only case all session where accuracy and separation
improved together. **One seed**; needs 4 more before it means anything.

**Unchanged:** adjacent-λ CKA stays ~0.95 in every variant. Endpoint separation
improved a lot (0.42–0.43 vs 0.66); the *local* flatness that makes argmax
arbitrary did not move at all.

`simplex6h` on MOSEI and all three on trifeature are still pending.

---

## Part E — Diagnosis

### E.1 What the CKA matrix shows

```
                       adjacent-λ CKA    endpoint CKA
mosei_multitask ap4        0.962             0.660
mosei ap4 simplex          0.968             0.641
mosei ap5 simplex          0.917             0.450
mosei palora_enc_4h        0.937             0.458
```

One grid step changes the representation by ~3–6%, and the shared-dominant half
is nearly degenerate (CKA 0.94–0.985 among its points).

**The causal chain:**

1. **The representation barely moves with λ** (adjacent CKA 0.92–0.97).
2. **A linear probe is blind to what little changes.** CKA measures *linear*
   similarity and the probe is logistic regression — invariant to invertible
   linear reparameterisation. Two representations at CKA 0.96 give a linear probe
   nearly identical information *by construction*.
3. **So neighbouring λ differ by ~0.1–0.5 AUC points** — at or below the noise
   floor even after CV + AUC.
4. **argmax over 15 near-equivalent points is a coin flip.**

This is invariant to dataset and to architecture — it is a property of the
training objective, not of the data.

### E.2 The candidate mechanism — NOT ESTABLISHED

`cos_sim(g_R, g_U)` at convergence, aggregated over 236 runs:

| dataset | runs | mean cos | reading |
|---|---|---|---|
| enrico | 3 | +0.233 | aligned |
| mosi | 81 | +0.071 | aligned |
| mustard | 65 | +0.067 | aligned |
| avmnist | 3 | +0.017 | orthogonal |
| humor | 78 | −0.007 | orthogonal |
| **mosei** | 6 | **−0.042** | mild conflict |

Only 25% of runs show any conflict; the mean is +0.043. **MOSEI is the only
dataset with negative cosine and the only dataset where the method wins.**

The proposed reading: *a Pareto front requires objectives that compete. If
∇L_R and ∇L_U point in similar directions, one representation minimises both and
the front collapses to a point — leaving λ nothing to select between.* Trifeature
escapes this because its three tasks are constructed to be mutually exclusive.

> **This is a hypothesis, not a result.** Three reasons it is not yet established:
>
> 1. **The two metrics were logged on disjoint run sets.** 236 runs have
>    `cos_sim`, 44 have `endpoint_cka`, **0 have both** — the diagnostic was
>    explicitly skipped under multi-preference, which is exactly where
>    `endpoint_cka` is recorded. The correlation above is across *dataset means*,
>    n = 6, with run counts from 3 to 81.
> 2. It is a correlation, not a demonstrated criterion.
> 3. Per-dataset run counts are wildly uneven and mostly single-λ runs.
>
> **Fixed:** `cos_sim` now logs in every training path (single-λ, `_multi`,
> `_palora`, and all four simplex variants) via graph-connected loss handles,
> throttled to every 20th step. Verified on a toy graph (+1.000 identical,
> −1.000 opposed, −1.000 accumulated across preferences). **This does not
> retro-fit existing runs** — the regression needs new ones.

### E.3 What would make it a claim

Run-level regressions, with dataset as a covariate (a pooled correlation would
just re-encode "MOSEI vs the rest"):

| prediction | x | y |
|---|---|---|
| conflict → less collapse | cos | endpoint CKA |
| conflict → λ matters more | cos | curve amplitude |
| conflict → tasks separate | cos | between/within ratio |
| conflict → conditioning pays | cos | Δ(conditioned − fixed) |

Open question that decides feasibility: **does cos vary enough between seeds
within one dataset** to regress against? If not, the design needs a deliberate
conflict manipulation rather than observational variation.

---

## Part F — Methodology built this session

| tool | purpose | controls |
|---|---|---|
| `task_lambda_probe.py` | 5-fold CV + AUC + multi-seed probing; PERMANOVA R²; blocked permutation | strong effect R²=0.985 p=0.0002; buried effect R²=0.624 p=0.0002; **null R²=0.230 ratio=1.49 p=0.234** |
| `lambda_choice_test.py` | ORACLE / LOSO / FIXED / RANDOM; d₂-calibrated flatness | null 1.21× → ARBITRARY; real 3.73× → REAL REGION |
| curve-shape test | tasks distinguished by λ-*profile* rather than argmax | trifeature p=0.0007; readout controls null |
| balanced acc / macro-F1 / AUC / `class_weight` | prevalence-robust probing | constant predictor: 87% plain vs 50% balanced |
| `fix9` (`preference_rank_penalty`) | forces preferences to order in loss space | ordered 0.0000; collapsed 0.0889; inverted 1.3533 |

**Calibration lessons, each of which invalidated an earlier reading:**

- `ratio > 1` is not evidence — an all-noise control scores **1.05**.
- R² is not evidence — under the null E[R²] = (k−1)/(n−1) = **0.167** for 5 tasks
  × 5 seeds; observed 0.1457 is *below* it.
- Curve amplitude vs per-point sd is meaningless — 15 noise points span ~3.47 sd
  by construction (d₂ constant).
- A centroid is low-variance for *any* curve; against a **shuffled-curve** null
  the observed λ* centroid stability had p = 1.0000.

**Test 2 across all three MOSEI architectures:**

| method | excess | ORACLE−LOSO | LOSO−RANDOM (p) | LOSO−FIXED |
|---|---|---|---|---|
| ap4 simplex | 0.61× | +2.04 | −0.08 (0.567) | **−0.86** |
| ap5 simplex | 1.13× | +1.61 | +0.32 (0.285) | **−0.91** |
| palora_enc_4h | 0.76× | +1.13 | +1.19 (0.094) | **−0.64** |

**Per-run λ selection is worse than a single fixed λ in all three.** ORACLE−LOSO
of +1.1 to +2.0 is pure selection bias — relevant to any paper in this space that
reports oracle-selected operating points.

---

## Part G — `fix9`: implemented, never validly tested

Preference-ranking penalty, in **loss space** (not representation space — a
CKA-based term would be circular, since CKA is the evaluation metric):

```
for m, m' with w_o^m > w_o^m' :  penalty += max(0, L_o(z_m) − L_o(z_m') + margin·(w_o^m − w_o^m'))
```

**Every fix9 run so far used stale code** (four runs). Observed `rank_penalty`
started at 0.0040–0.018 against a flat margin of 0.02 — i.e. **already satisfied
before training began**, so the gradient did nothing. CKA was unchanged in all
cases (e.g. mosei_multitask 0.730 → 0.771).

The diagnostic value stands: **preferences DO order correctly in loss space, but
by ~0.01 nats against losses of 2–3 nats.** The ordering is correct and
infinitesimal. The margin is now scaled by preference distance (extremes require
the full margin, neighbours almost none); a collapsed state now scores 0.0889
rather than 0.0200.

**Gate before every fix9 launch:**
```bash
grep -c "gap = margin \* (weights" $SCRATCH/pareto_ssl_multibench/pareto_ssl/multibench/benchmark_multibench.py   # must be 1
```
Then check epoch 1: `pref/rank_penalty ≈ 0.08` means binding; `≈ 0.004` means it
is not, and the run is 200 epochs of nothing.

---

## Part H — Process failures

Recorded because they cost real compute and nearly cost data.

1. **Stale code on the cluster — at least five wasted runs.** Four fix9 runs and
   several probe jobs executed pre-patch code. `train_meta.json` field absence was
   the reliable tell. **Mitigation:** a `grep -c` gate on the cluster copy before
   every launch.
2. **A near-miss data loss.** `run_trifeature_simplex.slurm` hardcoded both
   `--methods simclr_lora_simplex` and a fixed `OUT_DIR`, so three jobs intended
   for new methods re-ran the old one into the same directory. I supplied the
   command while telling the user to check the slurm themselves, instead of
   checking a file I had open. **All five seeds were recovered** from the local
   mirror (verified: 15 preferences, share 1.0000 / unique1 0.2415 / unique2
   0.4739) and backed up to `_parts_backup_20260808/`. The slurm now derives
   `OUT_DIR` from `$METHOD`. **The same fixed-path risk remains unaudited in
   `run_trifeature_enc.slurm`, `run_trifeature_fix8.slurm`,
   `run_trifeature_seeds.slurm`.**
3. **A regression introduced into working code.** Adding `proj_m1_u2` to only one
   of two head-loading branches broke `simclr_lora_simplex` probing with a
   `NameError` from inside a closure. Fixed; both branches now bind it.
4. **Silent no-op launchers.** `--film simplex --approach 4` and `--mode fixed`
   each submitted **zero jobs** because the dispatch lists were incomplete.
   Launcher/trainer film parity is now asserted by a grep check.
5. **Five runtime errors that `py_compile` could not catch** in the new
   architectures — `proj_v` None, `ModuleDict.layer1`, `nn` never imported, the
   wrong loader signature, an approach-5-only load path. Static checks were added
   for symbol resolution and variable binding, but there is no substitute for
   watching epoch 1.

---

## Part I — Where the project actually stands

**Solid:**
- MOSEI: +3 to +7 over two properly-seeded baselines, matched protocol, t = 4–10.
- MOSI / humor: parity, 5 seeds a side — a boundary condition, not a hole.
- The λ-selection claim is negative on real data, established with calibrated
  tests and validated controls.
- Trifeature remains a strong positive control (curve-shape p = 0.0007).

**Promising but unconfirmed:**
- `simplex4h_norm`: best MOSEI accuracy *and* lowest CKA — **1 seed**.
- Curve-*shape* separation on `mosei_multitask`: p = 0.047, **post-hoc**.
- Gradient conflict as the governing condition: **untested by construction**.

**Dead:**
- Per-run λ selection: LOSO < FIXED in every arm tested.
- Argmax λ* as a measure of anything on these datasets.
- "Different tasks pick different λ" on real multimodal labels.

---

## Part J — Next steps, in priority order

### J1. Confirm `simplex4h_norm` (highest value/cost ratio)
4 more MOSEI seeds. It is currently your best accuracy *and* best separation, on
one seed. If it holds, it is the arm to report.
```bash
for s in 43 44 45 46; do bash pareto_ssl/multibench/jeanzay/launch_film_fixed.sh \
  --dataset mosei --approach 4 --method simclr --film simplex4h_norm --branches linear --seed $s; done
```

### J2. Finish the pending runs
`simplex6h` on MOSEI (probe fixed, needs re-probe); all three variants on
trifeature (the positive control — do they *preserve* task separation, or does
weight-space interpolation turn out to be load-bearing?); a valid fix9 run.

### J3. Make the conflict hypothesis testable
Every new run now logs both metrics. Before committing to a sweep, check whether
`cos_sim` varies across seeds *within* a dataset. If it does not, an observational
regression is impossible and the design must manipulate conflict directly.

### J4. Audit the remaining trifeature slurms
Three scripts still write to fixed `OUT_DIR` paths derived from hardcoded method
names. This nearly destroyed the headline trifeature result today.

### J5. Decide the paper's frame
Two viable shapes:

- **A — Architecture paper.** *A LoRA-conditioned multimodal SSL architecture
  beats FactorCL and CoMM by 3–7 points on MOSEI at a fixed operating point.*
  Supported now. λ-conditioning buys the architecture, not run-time adaptivity.
  Needs: J1, and a decision on which arm to lead with.
- **B — Conditions paper.** *Preference-conditioned multimodal representations are
  identifiable only when the objectives conflict.* More interesting, and it
  explains both the trifeature success and the real-data failure. **Requires J3
  to succeed** — currently a hypothesis with no run-level support.

B subsumes A if it works. A is safe and available today. The decision point is
J3: if gradient conflict cannot be shown to predict anything at the run level,
write A and report the negative honestly.

### J6. Housekeeping for either paper
- FactorCL/CoMM matched-protocol baselines on MOSI and humor (currently
  `fixed`-mode balanced accuracy vs `validation`-mode Acc2 — not identical
  protocols).
- GMC on MOSEI (never trained).
- Port the permutation test to `trifeature/task_lambda_analysis.py` so the 15.27
  headline ships with a p-value.

---

## Appendix — reference values

| quantity | value |
|---|---|
| InfoNCE chance floor (batch 64) | ln(64) = 4.16 |
| uniform-random λ sd, 11-point grid | 0.316 |
| expected range of 15 i.i.d. normals (d₂) | 3.47 sd |
| E[R²] under the null, 5 tasks × 5 seeds | 0.167 |
| paired sign-flip p floor at n seeds | 1/2ⁿ (n=5 → 0.031) |
| CKA collapse threshold (code convention) | ≥ 0.85 |
| trifeature curve-shape diff | 1.27 – 1.38 (p = 0.0007) |
| MOSEI single-label readout diff | 0.114 / −0.008 (null) |

**Key scripts:** `task_lambda_probe.py`, `lambda_choice_test.py`,
`mt_task_lambda_analysis.py`, `readout_lambda_analysis.py`,
`build_mosei_multitask.py`, `mosei_multitask.py`.

**Backup:** `pareto_ssl/results_15shapes_jeanzay/_parts_backup_20260808/`
