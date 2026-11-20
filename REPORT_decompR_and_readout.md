# From CLUB to the readout artefact: what changed and what the numbers say

**Scope.** Everything from the introduction of the CLUB-based decomposition
(`simplex_enc_decomp_R`) through the head-conditioned variant, the readout
investigation, and the λ-stability re-analysis. MOSEI unless stated otherwise.

**One-line summary.** The decomposition works mechanically and CLUB is what makes
the λ axis exist at all — but CLUB costs ~3 accuracy points, the accuracy of the
whole λ family is unchanged at ~67.5, and most of what we previously measured
about λ was an artefact of how the readout was built.

---

## 1. Why CLUB was introduced

`L_U = NT-Xent` on a single modality captures **shared + unique**, because nothing
subtracts the shared component. It is nested with `L_R`, not competing with it.
Consequence: on MOSEI, where vision ⊥ text ≈ 54.03 (chance), λ had nothing to
trade off and the preference axis was inert.

`simplex_enc_decomp_R` adds FactorCL's form of the fix: a CLUB upper bound on
I(U;R) applied **within modality**, with `R` detached so the penalty moves `U`.

```
L_R  = infonce_cross(z_v^R, z_t^R)                          # redundancy
L_U1 = nt_xent(z_v^U, z_v^U') + λ_club · clamp(CLUB(z_v^U, z_v^R.detach()), 0)
L_U2 = nt_xent(z_t^U, z_t^U') + λ_club · clamp(CLUB(z_t^U, z_t^R.detach()), 0)
```

Four heads, two critics, a √λ concat readout, and the preference applied to the
**encoder** weights PaLoRA-style.

---

## 2. CLUB does what it was designed to do

Diagnostics at epoch 200, ENC arm (`cka(u,r)` = linear CKA between the U and R
head outputs; `effrank_u` = participation ratio of U):

| λ_club | cka(u,r) | effrank_u | cos(gR,gU) | club_raw |
|---|---|---|---|---|
| 0 | 0.384 – 0.407 | 27.0 – 27.2 | ≈ 0 (+0.02) | 109 – 116 |
| **0.5** | **0.108 – 0.115** | 20.6 – 22.5 | −0.37 – −0.40 | 0.44 – 0.78 |
| 1.0 | 0.088 – 0.109 | 11.9 – 19.0 | −0.01 – −0.53 | 0.10 – 0.45 |

Two findings:

- **Decorrelation saturates at 0.5.** λ_club = 1.0 reaches the same CKA (0.10 vs
  0.11) while destroying a third of the effective rank. 0.5 is the right setting
  on evidence, not just because it is FactorCL's default.
- **CLUB converts nested objectives into competing ones.** At λ_club = 0 the
  gradient cosine between L_R and L_U is ≈ 0 — they are not in tension, which was
  the original diagnosis. At 0.5 it is a consistent −0.39.

Seeds 42–46 at λ_club = 0.5 train near-identically (`cka(u,r)` 0.107–0.115,
`effrank_u` 20.6–22.5, clamp 0.00 throughout), so nothing below is a training
instability.

---

## 3. Moving λ from the encoder to the heads

`simplex_proj_decomp_R`: identical decomposition, but the PaLoRA adapters live in
the projection heads and the encoder is λ-blind.

**A design trap avoided.** With a λ-blind encoder *and* plain heads, all four head
outputs are identical at every preference, so

```
mean_λ [ λ_R·L_R + λ_U1·L_U1 + λ_U2·L_U2 ] = λ̄_R·L_R + λ̄_U1·L_U1 + λ̄_U2·L_U2
```

i.e. training at the mean preference. The arm would silently have *been* the
fixed-uniform control rather than a test of it. Putting `LoRADualProjectionHead`
in the heads keeps `L(λ)` genuinely preference-dependent.

Both arms implement the same PaLoRA form (`networks.py:317`):

```
θ(w) = W + (α/r)·[ w_R·(A_R B_R) + w_U·(A_U B_U) ]
```

linear in ΔW, per modality, with vision routed `(λ_R, λ_U_vis)` and text
`(λ_R, λ_U_txt)`. Measured adapter magnitudes: **ΔW/W ≈ 0.20** for the trained
encoder, **0.13 – 0.14** for the heads. Neither is vestigial.

Cost: 60 encoder forwards per batch → 4. Measured wall-clock **7 h → 3.3 h**, a
2.1× saving rather than the ~7× predicted — the encoder was about half the cost,
not nearly all of it.

---

## 4. The readout artefact

The probe built

```
z(λ) = normalize([ √λ_R·R̂ ‖ √λ_v·U₁ ‖ √λ_t·U₂ ])
```

A **linear** classifier computes `Σ (w_b·√λ_b)·block` and can rescale `w_b` by
`1/√λ_b` to recover any block exactly. The probe also sweeps `C` and keeps the
best, so it actively selects the regularisation that makes that recovery cheapest.
The only thing λ does that a linear probe cannot undo is set a block to **exactly
zero** — so the 15 preferences collapse to 7 supports.

Confirmed empirically by grouping preferences by which blocks are non-zero:

| arm / readout | between-support range | within-support spread | ratio |
|---|---|---|---|
| PROJ / amp | 5.69 | 0.76 | 0.13 |
| ENC / amp | 8.43 | 1.43 | 0.17 |

~85 % of all variation across preferences was explained by support alone.

### Two replacement readouts

- `--readout dim` — block *t* gets `round(λ_t · proj_dim)` **dimensions**
  (largest-remainder split, always sums to 64). No reweighting recovers deleted
  dimensions.
- `--readout none` — no weighting at all; λ acts **only** through `W(λ)`. Isolates
  the PaLoRA mechanism.

### Effect

| arm / readout | span | within-sup | seed ρ | R² |
|---|---|---|---|---|
| ENC / amp | 8.94 | 1.43 | +0.365 | 0.179 |
| **ENC / dim** | 8.40 | **2.61** | **+0.346** | **0.399** |
| ENC / none | 2.50 | 0.89 | +0.190 | 0.256 |
| PROJ / amp | 5.90 | 0.76 | +0.047 | 0.030 |
| PROJ / dim | 6.88 | 1.45 | −0.053 | 0.102 |
| PROJ / none | 1.70 | 0.63 | −0.273 | 0.015 |

Within-support spread roughly **doubled** under `dim` in both arms (×1.83, ×1.91).
λ was doing something the amplitude readout could not express.

---

## 5. Corrections forced by the readout fix

**Vision was not refuted.** I previously reported λ_U_vision as ρ = −0.038,
p = 0.80 and called the hypothesis refuted. Under the corrected readout:

| ENC arm | amp | **dim** |
|---|---|---|
| λ_U_vision | ρ = −0.038, p = 0.80 | **ρ = −0.351, p = 0.002** |
| λ_U_text | ρ = +0.413, p = 0.005 | **ρ = +0.588, p < 0.0001** |
| R² | 0.179 | **0.399** |

Both halves of the original hypothesis hold. The refutation was an artefact.

**The cliff became a curve.** Mean validation by λ_U_vision level, ENC:

| level | 0.00 | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|---|
| amp | 62.54 | 63.25 | 63.51 | 63.76 | 56.39 |
| dim | 62.40 | 62.24 | 61.48 | 59.92 | 56.39 |

Flat-then-cliff under `amp` (the cliff being the only support change) becomes
monotone and accelerating under `dim`.

**"Encoder conditioning buys nothing" was wrong.** True for accuracy, false for
the λ axis — see §7.

**A sign reversal that limits what can be claimed.** Under `none`, λ_U_vision is
ρ = **+0.471, p = 0.001** — the opposite direction to `dim`. The two readouts
measure different mechanisms that the original design bundled:

- `dim` — raising λ_vis reallocates readout dimensions to a weak block → worse
- `none` — raising λ_vis moves the vision encoder toward its U branch → better

Consequence: **no readout-independent statement of the form "λ trades redundancy
against uniqueness" is currently supported.** Any such claim must name a readout.

---

## 6. λ\* stability: an argmax artefact, not a model failure

ENC, λ_club = 0.5, `dim`, n = 5. Rank of each preference within each seed
(1 = best of 15):

| λ = (R, U_vis, U_txt) | s42 | s43 | s44 | s45 | s46 | mean rank | worst |
|---|---|---|---|---|---|---|---|
| **(0.00, 0.25, 0.75)** | **1** | **2** | **1** | **2** | **2** | **1.6** | **2** |
| (0.00, 0.50, 0.50) | 3 | 3 | 2 | 3 | 8 | 3.8 | 8 |
| (0.25, 0.25, 0.50) | 4 | 6 | 3 | 4 | 9 | 5.2 | 9 |
| (0.25, 0.50, 0.25) | 14 | 9 | 4 | 1 | 1 | 5.8 | **14** |
| (0.00, 1.00, 0.00) | 15 | 15 | 14 | 15 | 15 | 14.8 | 15 |

**(0.00, 0.25, 0.75) is rank 1 or 2 in every seed.** The argmax nevertheless
wanders, because on a 373-sample validation split one sample = 0.27 points:

- seed 46 chose (0.25, 0.50, 0.25) over it by **0.27 points — one sample**
- seed 45 chose it by 1.88 points
- in seed 42 that same preference ranks **14th of 15**

(0.25, 0.50, 0.25) is the most volatile point on the grid; it was selected because
it is unstable, not because it is good.

**Seed agreement does not predict accuracy.** The seed that agreed with nobody
(43) has the highest test accuracy (66.72). Distance from the consensus λ
correlates with test accuracy at ρ = **+0.707** (closer is *worse*; p = 0.18,
n = 5). This answers the earlier "is the outlier seed worse?" question: no.

Filtering seeds by agreement is not reportable — the modal group is a 2–2 tie and
the two groups differ by 3.3 points. The defensible alternative is one **fixed**
preference evaluated on every seed (`--fixed_lam`, added).

---

## 7. Results

### ENC vs PROJ, λ_club = 0.5

| | ENC | PROJ |
|---|---|---|
| test zi, amp (n=5) | 65.27 ± 1.30 | 65.95 ± 1.35 |
| test zi, dim | 63.90 ± 2.49 (n=5) | 64.03 ± 2.75 (n=3) |
| test zi, none (n=3) | 64.40 ± 1.20 | 65.05 ± 1.66 |
| λ axis (dim) | **R² 0.399, both components significant** | R² 0.102, nothing significant |
| λ axis (none) | ρ_vis = +0.471, p = 0.001 | all p > 0.37 |
| seed-pair ρ (dim) | **+0.444** | −0.053 |

Accuracy indistinguishable; **only the encoder-conditioned arm has a λ axis.**
Head-only conditioning measures null on all three readouts.

### CLUB ablation, ENC arm

| | λ_club = 0 | λ_club = 0.5 |
|---|---|---|
| test zi, amp | **67.48 ± 1.91** (n=3) | 65.27 ± 1.30 (n=5) |
| test zi, dim | **67.63 ± 0.72** (n=3) | 63.90 ± 2.49 (n=5) |
| test zi, none | **67.05 ± 1.05** (n=3) | 64.40 ± 1.20 (n=3) |
| span (dim) | 5.54 | **7.94** |
| seed-pair ρ (dim) | +0.163 | **+0.444** |
| λ_txt (dim) | +0.251, p = 0.096 | **+0.588, p < 0.0001** |
| λ_vis (none) | +0.022, **p = 0.89** | +0.471, **p = 0.001** |

**CLUB buys the λ axis and costs ~3 accuracy points.** Without it the weight-space
conditioning does nothing at all (`none`: p = 0.89) — because the R and U branches
are entangled (CKA 0.39), so `W(λ)` interpolates between two nearly identical
things. *Caveat: n = 3 vs n = 5; lc0 needs seeds 45–46.*

### MOSEI leaderboard

| method | n | test zero-incl. | non-neutral |
|---|---|---|---|
| simplex4h_norm (ap4) | 3 | 67.73 ± 0.61 | 73.82 ± 1.26 |
| **decomp_R enc, λ_club=0** | 3 | **67.48 ± 1.91** | 73.52 ± 2.19 |
| palora_proj (ap2) | 5 | 67.45 ± 0.61 | 74.20 ± 1.69 |
| palora_enc (ap5) | 5 | 67.44 ± 0.89 | **76.05 ± 1.28** |
| simplex6h (ap4) | 5 | 67.43 ± 1.22 | 73.81 ± 1.29 |
| duo_txt (ap4) | **12** | 67.42 ± 0.78 | 74.52 ± 0.90 |
| simplex (ap5) | 5 | 66.57 ± 0.73 | 75.62 ± 1.46 |
| decomp_R proj, λ_club=0.5 | 5 | 65.95 ± 1.35 | 72.10 ± 2.02 |
| decomp_R enc, λ_club=0.5 | 5 | 65.27 ± 1.30 | 72.22 ± 1.60 |
| CoMM (matched) | 5 | 64.51 ± 1.06 | — |
| FactorCL (matched) | 5 | 63.37 ± 0.65 | — |

Welch tests:

| comparison | Δ | p |
|---|---|---|
| duo_txt vs CoMM | +2.91 | **0.0016** |
| duo_txt vs FactorCL | +4.05 | **<0.0001** |
| duo_txt vs decomp_R λ_club=0 | −0.06 | 0.96 |
| decomp_R λ_club=0 vs λ_club=0.5 | +2.27 | 0.20 |

**The decomposition line has not improved accuracy.** The frontier is a cluster at
67.3–67.7 that is statistically indistinguishable internally and beats the
baselines by 3–4 points. That result predates this work and is unchanged.

---

## 8. Multi-task: tasks select different preferences

The single-metric problem — a Pareto front needs ≥2 objectives, and one accuracy
number can only give a hill — is answered by probing the **7-label MOSEI build**.
SSL training is label-free, so the existing `mosei` checkpoints are valid here; no
retraining was needed.

`simplex_enc_decomp_R`, λ_club = 0.5, `dim` readout, 5 seeds × 5 tasks:

| statistic | value |
|---|---|
| between/within dispersion ratio | **4.022** (≈1 under the null) |
| task-explained variance | R² = 0.4458 (null expectation 0.1667) |
| blocked permutation p | **0.0018** (20 000 shuffles *within* training seed) |

**Verdict: tasks select different preferences.** The null is blocked within
training seed, so this cannot be explained by seed-to-seed λ\* wander.

### Which component drives each task

Spearman of each λ component against AUC, pooled over 5 seeds:

| task | λ_R | λ_U_vision | λ_U_text | vision off→on | text off→on |
|---|---|---|---|---|---|
| **disgust** | −0.296 | **−0.435** | **+0.791** | **−7.17** | **+6.45** |
| **sentiment** | −0.307 | **−0.459** | **+0.878** | **−7.05** | **+6.33** |
| **anger** | −0.734 | **+0.579** | +0.239 | +3.12 | +1.84 |
| **happy** | −0.318 | **+0.573** | −0.053 | +1.49 | −1.55 |
| **sad** | −0.128 | **+0.404** | −0.162 | +1.17 | −1.35 |

Two families with **opposite signs on the vision axis**. Disgust and sentiment
lose ~7 AUC when vision is weighted up; anger, happy and sad gain. No single λ
serves both — a genuine trade-off, which single-label accuracy could not produce.

**This overturns a premise of §1.** The PID analysis put vision-unique at ~0 % on
the affect datasets and every MOSEI experiment found vision dead — but all of that
was measured on **sentiment**, the one label where vision-unique is genuinely
useless (ρ = −0.459). On happy, anger and sad it is the *dominant* useful
component. The vision axis was never empty; we were testing the only label that
could not see it.

### Measuring agreement honestly

"3 of 5 seeds chose the same λ\*" is the wrong statistic: it scores neighbouring
preferences that differ by less than measurement noise as total disagreement.
`pareto_ssl/multibench/task_lambda_agreement.py` replaces it with:

- **regret** — AUC each seed loses by using the consensus instead of its own argmax
- **ε-optimal acceptance** — ε = seed-to-seed SD averaged over preferences (the
  noise floor); a seed *accepts* the consensus if within ε of its own best
- **dispersion** — argmax spread on the simplex ÷ the same under uniform random
  picks (<1 clustered, ≈1 no better than chance)
- **within/between curve ρ** — do seeds agree on curve *shape*, and do tasks differ
  by more than seeds do?

| task | ε | mean regret | max regret | accept | ∩ ε-opt | dispersion |
|---|---|---|---|---|---|---|
| disgust | 1.93 | **0.16** | 0.71 | **100 %** | 1/15 | 0.32 |
| happy | 1.28 | **0.16** | 0.62 | **100 %** | 1/15 | 0.78 |
| sentiment | 1.26 | **0.21** | 0.55 | **100 %** | 1/15 | 0.39 |
| anger | 1.33 | 0.57 | 1.36 | 80 % | 0/15 | 0.58 |
| sad | 1.58 | 1.03 | 1.92 | 80 % | 0/15 | 0.79 |

For disgust the two "disagreeing" seeds lose at most **0.71 AUC** against a noise
floor of 1.93 — so 5/5 seeds accept the consensus, not 3/5.

### Validated against a null control

The earlier ap4 `simplex` run (blocked permutation p = 0.394) run through the same
analysis:

| | lc0.5 decompR | ap4 simplex (null) |
|---|---|---|
| within-task ρ | **+0.601** | +0.307 |
| between-task ρ | **+0.286** | +0.814 |
| signal-to-noise (1−between)/(1−within) | **1.79** | 0.27 |
| consensus worst rank | 2–3 (sad 6) | 4–14 |
| ∩ ε-optimal | 0–1/15 | 1–9/15 |
| **distinct consensus λ** | **3/5** | **4/5** |

Every measure reverses — and note the trap in the last row: the null run has *more*
distinct λ\*. Argmax counting would have scored it higher. A large ε-optimal
intersection is also **bad**, not good: it means the curve is flat enough that
almost any preference is acceptable.

### Recommended phrasing

> For sentiment, disgust and happy, a single preference lies within measurement
> noise of every seed's own optimum (mean regret ≤ 0.21 AUC, 5/5 seeds accept,
> dispersion 0.32–0.78 vs ≈1 under random). For anger and sad no such point exists
> (4/5). Tasks select different preferences (blocked permutation p = 0.0018;
> between/within curve ratio 1.79 vs 0.27 in a matched null run).

*Caveat: per-task Spearman p-values pool 15 preferences × 5 seeds and are not
independent within a seed — treat them as descriptive. The seed-aware tests (the
blocked permutation and the within/between analysis) are the rigorous ones.*

---

## 9. AV-MNIST: the λ axis works, the accuracy does not

Running decompR on AV-MNIST required new code — the CNN encoder had no
`forward_mix`, `_make_encoders` short-circuited images before the LoRA branch, and
the probe's approach-5 path hardcoded `FEAT_DIM`. All three are fixed (§10).

### The λ axis is the cleanest we have

| | AVMNIST / dim | MOSEI / dim |
|---|---|---|
| span | **53.49** | 7.94 |
| within-support spread | **6.92** | 1.77 |
| seed-pair Spearman | **+0.976** | +0.444 |
| argmax agreement | **3/3 identical** | 2/5 |
| R² | **0.710** | 0.344 |

λ_R dose-response is monotone at every level — 35.48 → 61.52 → 69.03 → 70.71 →
71.32, ρ = +0.966, p < 0.0001. Pure audio-unique scores **17.83 %** on a 10-class
task, barely above chance; pure redundancy 71.32 %.

AV-MNIST's label *is* the shared content, so the correct operating point is pure
redundancy — and the method finds it, unanimously. Together with MOSEI landing on
the opposite vertex, that is two datasets with opposite reproducible λ\*.

The readout fix is decisively validated here: within-support spread goes
0.27 (amp) → 6.92 (dim), a **25× increase** against MOSEI's 1.8×.

### But the accuracy is not competitive

| method | protocol | n | test top-1 |
|---|---|---|---|
| **FactorCL** | matched | 5 | **70.96 ± 0.18** |
| ap4 / proj (curve) | validation | 1 | 70.47 |
| ap4 / proj | validation | 1 | 70.40 |
| **decomp_R λ_club=0.5** | validation | 3 | 69.71 ± 0.19 |
| decomp_R λ_club=0.5 | dim | 3 | 69.25 ± 0.76 |
| GMC | matched | 5 | 63.30 ± 1.50 |
| CoMM | matched | 5 | 61.92 ± 2.61 |

We beat GMC by ~6 and CoMM by ~8, but **FactorCL beats us by ~1.3**. That is the
expected outcome on a pure-redundancy dataset: FactorCL's objective targets shared
information directly, and our λ machinery adds nothing beyond correctly reporting
that λ_R = 1 is optimal.

*Protocol caveat: our rows are `validation`, the baselines `matched`. They are not
strictly comparable until decompR is re-probed under `matched`.*

Training diagnostics also differ from MOSEI in two ways worth noting: `cos(r1,r2)`
is 0.06 (vs 0.74) — the two R heads never aligned — and `cos(gR,gU)` ≈ 0 (vs
−0.39), so CLUB created no gradient tension here. The clamp fires 1–18 % of the
time (never on MOSEI), i.e. the critic keeps finding no mutual information left to
remove. Training is fully converged at 100 epochs (loss flat from ~60, bouncing
after 80), and the baselines had the same budget, so the gap is not a
training-length artefact.

---

## 10. Code changes

| file | change |
|---|---|
| `networks.py` | *(unchanged)* — `LoRADualLayer.forward_mix:317` already implements the PaLoRA form. **Doc bug:** `LoRADualProjectionHead`'s docstring claims a quadratic λ blend; the layer is linear. |
| `benchmark_multibench.py` | `simplex_proj_decomp_R` mode; `plain_encoder` flag on `_make_encoders`; per-epoch `head_dW/W=` diagnostic; resume extended to the 4-head + CLUB-critic layout |
| `probe.py` | `--readout {amp,dim,none}`; `--fixed_lam`; results isolated per readout/fixed-λ directory |
| `task_lambda_probe.py` | `--readout`; `ENC_DIM`/`PROJ_DIM` passthrough in its slurm (defaults were 128, wrong for these checkpoints) |
| `task_lambda_agreement.py` | **new** — regret / ε-optimal / dispersion / curve-ρ agreement measures (§8) |
| `image_backends.py` | `ImageModalityEncoder(lora=True)` → `LoRADualLayer` adapter + `forward_mix`, so decomp_R runs on image datasets |
| `probe.py` (image paths) | approach-5 branch routes image datasets through `_make_encoders`; matched-protocol `_loader` now dispatches to `image_probe_loader` (it called `MultiBench` unconditionally, which made the ONLY protocol that works for gmc/comm unusable on avmnist) |
| `launch_film_fixed.sh` | dispatch + 8 h walltime for the proj arm |
| `probe_ckpt.slurm` | `READOUT`, `FIXED_LAM` passthrough |
| `sync_to_jeanzay.sh` | excludes `results/` — was pushing 20 GB of pulled outputs back on every sync |
| `restore_env_from_freeze.sh` | new; rebuilds `env_jeanzay` from a nightly freeze |

---

## 11. Open items

1. **lc0 at seeds 45–46** — the CLUB trade-off rests on n=3 vs n=5, and the lc0.5
   mean fell 1.6 points when seeds 45–46 arrived.
1b. **lc0 multi-task probe** — the first attempt globbed 6 dirs because
   `*_lc0_base_seed*` also matched the `_cancelled200` renames and died on a missing
   `proj_v.pth`. Rerun anchored as `*_lc0_base_seed4[0-9]`. This decides whether CLUB
   is what buys the task-selection effect.
1c. **decompR on AV-MNIST under `matched`** — our avmnist rows are `validation`,
   the baselines `matched`; the table is not strictly comparable until this runs.
2. ~~**`--fixed_lam`**~~ — **DONE.** 65.47 ± 1.15 zi / 72.05 ± 1.19 non-neutral at a
   single fixed λ, vs 63.90 ± 2.49 / 69.36 ± 3.71 for per-seed argmax: the fixed
   point is *better* and halves the variance, and survives leave-one-seed-out 5/5.
3. **`dim` readout for simplex6h / duo_txt / palora_enc** — currently `_READOUT` is
   only read inside the decomp branch, so `--readout dim` silently no-ops on those
   modes. They mix into one space rather than concatenating blocks, so dimension
   allocation needs defining for them first. Until then we cannot say whether the
   λ axis is unique to decomp_R.
4. ~~**Multi-task (7-label MOSEI)**~~ — **DONE, §8.** p = 0.0018.
5. **Arm 3** (fixed-uniform-λ training) — lower priority now that `PROJ/none`
   measured null.
