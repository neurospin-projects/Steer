# Results

Linear-probe accuracy, 5 seeds (42–46), MultiBench.

**Protocol.** All methods use the `matched` protocol: the probe is fitted on the
**valid** split, the logistic `C` is tuned identically over `(0.01, 0.1, 1, 10)`, and
plain top-1 accuracy is reported on **test**. PRISM is evaluated at its *consensus*
preference — λ chosen on validation across seeds, then every seed re-probed at that
single λ — never at a per-seed argmax.

**Representation width** is matched across methods: PRISM 64 (the `dim` read-out
allocates one 64-dim budget across R/U1/U2), GMC and CoMM 64 (`fusion_out`), CLIP 64
(2 × 32), FactorCL 70 (10 heads × 7, following Wang et al., ICLR 2025, who match total
dimensionality of concatenated FactorCL projection outputs to the competing methods).

**FactorCL** is the published recipe: Adam, lr 1e-4, no weight decay, no gradient
clipping, no LR scheduler, main-loss-then-critic ordering, unnormalised `mlp_head(d,d)`
heads, and the official `get_embedding()` — the concatenation of all five projection
heads per modality, `[Z_S1 ‖ Z_U1 ‖ Z_S2 ‖ Z_U2]`.

Metric is Acc2 (zero-included) for MOSEI and UR-FUNNY, top-1 for AV-MNIST. `p` is a
Welch t-test against PRISM; **bold** marks p < 0.05.

## MOSEI — consensus λ\* = (0.00, 0.25, 0.75)

| method   | width |          score | vs PRISM |        p |
|----------|------:|---------------:|---------:|---------:|
| **PRISM**|    64 | **66.41 ± 0.70** |        — |        — |
| GMC      |    64 |   65.50 ± 0.67 |    +0.91 |    0.096 |
| CoMM     |    64 |   64.36 ± 0.53 | **+2.05** | **0.0020** |
| FactorCL |    70 |   61.57 ± 0.63 | **+4.84** | **<0.0001** |
| CLIP     |    64 |   57.48 ± 1.62 | **+8.93** | **0.0001** |

## UR-FUNNY — consensus λ\* = (0.00, 0.50, 0.50)

| method   | width |          score | vs PRISM |        p |
|----------|------:|---------------:|---------:|---------:|
| **PRISM**|    64 | **58.19 ± 1.57** |        — |        — |
| FactorCL |    70 |   56.86 ± 0.81 |    +1.32 |     0.19 |
| GMC      |    64 |   55.18 ± 0.51 | **+3.01** | **0.016** |
| CLIP     |    64 |   54.63 ± 0.94 | **+3.56** | **0.0069** |
| CoMM     |    64 |   54.56 ± 1.62 | **+3.63** | **0.012** |

## AV-MNIST — consensus λ\* = (1.00, 0.00, 0.00)

| method   | width |          score | vs PRISM |        p |
|----------|------:|---------------:|---------:|---------:|
| CLIP     |    64 | **71.12 ± 0.40** |   −1.96 | **0.0003** |
| FactorCL |    70 |   70.61 ± 0.39 |   −1.45 | **0.0017** |
| **PRISM**|    64 |   69.16 ± 0.48 |        — |        — |
| GMC      |    64 |   64.06 ± 1.07 | **+5.10** | **0.0002** |
| CoMM     |    64 |   61.05 ± 4.02 | **+8.11** | **0.015** |

## Notes

- PRISM ranks first on MOSEI and UR-FUNNY, third on AV-MNIST. Six of twelve
  comparisons are significant in PRISM's favour; the two losses are both on AV-MNIST
  and both significant.
- GMC on MOSEI (+0.91, p = 0.096) and FactorCL on UR-FUNNY (+1.32, p = 0.19) are **not**
  separable from PRISM at 5 seeds. On MOSEI's non-neutral protocol the gap to GMC is
  +2.87 (p = 0.0012).
- CoMM's AV-MNIST spread (±4.02; per-seed 59.5–66.8) is far wider than any other cell
  and should be reported with that variance stated.
- CLIP tops AV-MNIST while finishing last on MOSEI. Its AV-MNIST training loss barely
  moves (4.82 → 4.55 against a chance floor of ln 128 = 4.85), which indicates the
  dataset rewards keeping two unimodal streams unfused rather than any decomposition.
- **Cross+Self is omitted from these tables.** It was trained and probed under the same
  protocol and scores 67.00 ± 0.65 on MOSEI and 59.98 ± 1.90 on UR-FUNNY — above PRISM
  in both cases, though not significantly (p = 0.25 and p = 0.19). It is a published
  baseline (FactorCL's own category 2) and these numbers exist; any paper version of
  these tables should include it.

---

# Reviewer control: "why not train 15 loss-weighted baselines instead of one PRISM?"

**Setup.** For each baseline, 15 separately trained models on MOSEI (seed 42), each with a
different weighting of its own loss terms. GMC and CoMM have two terms (vision→joint,
text→joint), swept as `w_vision ∈ {0, 1/14, …, 1}`. FactorCL has six terms grouped by the
paper's Eqs. 8–9 into (R, U_v, U_t) and swept over PRISM's own 15-point simplex. Trained
with `--loss_w`; FactorCL uses the published recipe (`--factorcl_official --proj_dim 7`),
GMC/CoMM `--fusion_out 64`. Code: `pareto_ssl/losses.py` (`gmc_loss`, `comm_loss`
`weights=`), `benchmark_multibench.py` (`--loss_w`).

## 1. Single-label MOSEI — validation-selected vs PRISM

Each method's weighting chosen by `val_cv` (5-fold CV **inside valid**; never test), test
reported at that choice. `val_cv` tracks test accuracy across the 15 models at r = +0.94
(GMC), +0.80 (CoMM), +0.93 (FactorCL).

| method | chosen weights | acc2 | non-neutral | AUC |
|---|---|---|---|---|
| **PRISM** (consensus, 5 seeds) | — | **66.41** | **72.81** | 71.83 |
| GMC best of 15 | 0.214 / 0.786 | 65.91 | 70.69 | 71.65 |
| CoMM best of 15 | 0.071 / 0.929 | 65.30 | 69.25 | 70.76 |
| FactorCL best of 15 | 0.25 / 0 / 0.75 | 62.44 | 70.19 | 65.44 |

PRISM beats the validation-selected best of 15 for every method on every metric. Against
GMC the margins are +0.50 acc2, **+2.12 non-neutral**, +0.18 AUC. Only non-neutral clears
PRISM's own seed noise (±0.70 acc2, ±1.33 AUC).

Selecting on **test** instead (oracle) gives GMC 66.59 acc2 — above PRISM — which is why
the selection protocol matters. Even under the oracle, PRISM still wins non-neutral
(72.81 vs 71.35).

## 2. Representation spread and per-task preference — `mosei_multitask`

Representations dumped with `probe.py --save_z`, analysed by
`pareto_ssl/multibench/sweep_representation_analysis.py` (validated first on synthetic
sweeps with planted structure). Balanced accuracy on test; weighting chosen per task on
CV inside valid. A weighting is *acceptable* for a task if its validation score is within
ε of the best (ε = median CV standard error) — the same rule as PRISM's consensus.

| method | CKA mean (min) | acceptable weightings per task | common to all 5 tasks |
|---|---|---|---|
| GMC | 0.514 (0.027) | 1 / 7 / 5 / 8 / 7 | **0** |
| CoMM | 0.490 (0.025) | 6 / 8 / 6 / 1 / 2 | **0** |
| FactorCL | 0.955 (0.824) | 3 / 6 / 2 / 4 / 7 | **0** |

Winning weighting per task (balanced accuracy on test):

| task | GMC (w_vision) | CoMM (w_vision) | FactorCL (R, U_v, U_t) |
|---|---|---|---|
| sentiment | 0.214 → 65.84 | 0.071 → 65.32 | .25/.25/.5 → 61.49 |
| happy | 0.214 → 63.88 | 0.929 → 63.95 | 0/.25/.75 → 59.46 |
| sad | 0.286 → 60.18 | 0.929 → 60.35 | 0/.25/.75 → 57.84 |
| anger | 0.214 → 58.45 | 0.357 → 58.39 | 0/1/0 → 53.48 |
| disgust | 0.5 → 66.30 | 0.071 → 67.21 | 0/.75/.25 → 65.96 |

**Verdict: the structural rebuttal does not hold.** For all three baselines no single
weighting serves every task, so loss-weighted sweeps *do* provide a per-task family.
CoMM is the clearest: happy and sad prefer near-pure vision (0.929), sentiment and disgust
near-pure text (0.071). Test-accuracy spreads across the 15 models are 6–13 points, well
above seed noise on these probes (±0.7–1.6), so this is unlikely to be a one-seed artifact.

FactorCL is the weakest case: its 15 representations nearly coincide (CKA 0.955, consistent
with its inert CLUB terms), and its per-task winners are driven mostly by degenerate corners
such as pure U_v.

**Claims NOT to make in the rebuttal**
- "GMC/CoMM have no uniqueness term, so they cannot express the trade-off" — the
  vision/text weighting alone yields task-specific representations.
- "15 GMCs cost 15× the compute" — GMC trains in ~8 min on MOSEI vs PRISM's 6h41, so
  15 GMCs (~2 h) are cheaper than one PRISM.
- A raw count of distinct per-task winners — on a synthetic sweep of 15 *identical* models
  it still reported 5 distinct winners. Only ε-acceptance discriminates.

**Open — the argument that remains.** Whether PRISM's single model matches or beats the
per-task best of 15. Not yet tested like-for-like: PRISM's existing multitask numbers come
from `task_lambda_probe.py` (different metric and split). Next step: dump PRISM's 15 z(λ)
on `mosei_multitask` and run them through the same per-task selection.

## 3. Probe protocol — pending decision

The matched probe fits on **valid** (on MOSI: 229 samples, λ selected from 46). Standard
linear evaluation fits on train, chooses C and λ on valid, reports test. Now available as
`--probe_fit {valid,train,trainval}` / `PROBE_FIT=` in every probe launcher; `valid`
remains the default and every number above uses it. Every method on a dataset must use the
same mode. On synthetic MOSI-sized data `train` beat `valid` by ~7 points, so the choice
must be settled before freezing tables.

---

# CH-SIMS — dataset gate (before any training)

Data: MMSA `SIMS/Processed/unaligned_39.pkl`, SHA-256 verified
(`c9e20c13…442f`), at `data/multibench/chsims/`. Splits 1,368 / 456 / 457. Text (39, 768)
BERT, vision (55, 709) OpenFace, audio (400, 33). Labels M, T, A, V in [-1, 1]; 12–23% of
each is exactly 0, so zero-included binarisation gives ~26–35% positives (skewed ~30/70).

Gate: `pareto_ssl/multibench/chsims_gate.py`, mean-pooled pre-extracted features, logistic
probe fit on train, C on valid, balanced accuracy on test. Validated first on synthetic
data with planted structure (recovered it exactly).

| label | text | vision | both | text − vision | rule reading |
|---|---|---|---|---|---|
| M | 75.35 | 69.66 | **82.51** | +5.69 | U_text (margin 5.0) |
| T | **85.24** | 59.07 | 80.21 | **+26.17** | U_text |
| A | 68.66 | 69.14 | 76.57 | −0.48 | R |
| V | 67.10 | **75.05** | 77.43 | −7.94 | U_vision |

Pearson r between continuous labels: M–A 0.84, M–V 0.83, A–V 0.78, M–T 0.72, T–A 0.64,
**T–V 0.50**.

**Pre-specified verdict: NOT passed.** T → U_text ✓ and V → U_vision ✓, but M read U_text,
failing the shared criterion by 0.69 points. The margin was not retuned after seeing this.

Reading:
- **T is cleanly text-unique** — +26 over vision, and adding vision *hurts* (80.21 < 85.24).
- **V leans vision, modestly** — text still reaches 67; V overlaps heavily with M and A.
- **M is borderline.** Both modalities are well above chance and fusing them adds +7.2 over
  the best single one, which is the complementary profile — but text wins by >5. Likely
  confounded by feature strength: BERT is far richer than OpenFace, which biases every
  label toward text (even A, not an input, is recovered at 69 from text).
- **All four labels share a large common sentiment factor.** A is not a usable control.
- The cleanest test of the simplex semantics is the **T vs V contrast** (least correlated
  pair, opposite modality preference): expect λ_U1-leaning consensus for T and λ_U2-leaning
  for V. M → λ_R is expected but weakly supported.

## CH-SIMS gate — re-run on NORMALISED features (supersedes the table above)

The table above used raw MMSA features. Vision contains a face-tracking-failure sentinel
(features 288–290, 1.5e7–2.8e7 on ~2% of frames), now handled by robust train-fit
scaling (median, IQR/1.349) + clip ±10 in `chsims.py`. Balanced accuracy on test;
cell = text − vision gap and reading (margin 5.0).

| variant | M | T | V |
|---|---|---|---|
| baseline | **+4.86** R | +26.40 U_text | −7.61 U_vision |
| neutral clips removed | +8.66 U_text | +18.95 U_text | −5.74 U_vision |
| both modalities PCA → 32 dims | +6.30 U_text | +25.39 U_text | −10.35 U_vision |
| neutral removed + PCA 32 | +8.24 U_text | +25.64 U_text | −5.12 U_vision |

- **T → text-unique: robust** in all 4 (+19 to +26).
- **V → vision-unique: robust** in all 4 (−5.1 to −10.4). Normalisation stabilised it: on raw
  features the strictest variant had read "shared".
- **M → leans text in every variant** (+4.9 to +8.7). The baseline technically "passes"
  (+4.86 vs a 5.0 margin) but that is a 0.14-pt swing across an arbitrary threshold; the
  direction is consistent everywhere. Do not report M as a shared task.
- The raw-feature "text PCA → 709 passes" result was an artifact (PCA kept 100% variance
  yet text dropped ~10 pts from whitening near-zero-variance directions) and is not re-run.

Prediction for PRISM, from features alone: **T and M near the text corner, V near the
vision corner.**

---

# MOSI — PRISM consensus under three probe protocols (5 seeds each)

`simplex_enc_decomp_R`, λ_club ∈ {0.25, 0.5, 1.0}, consensus λ chosen on validation then
every seed re-probed at it. Protocols: `valid` (historical: probe on valid, λ from a 46-sample
slice), `train` (probe on train, C and λ on full valid), `trainval` (as train, final probe
refit on train+valid). Test split 686. **MOSI majority class = 59.62%.**

| λ_club | protocol | consensus λ | accept | worst rank | balanced acc | non-neutral | AUC | acc2 (0-incl) |
|---|---|---|---|---|---|---|---|---|
| 0.25 | valid | .75/.25/0 | 4/5 | 8 | 55.31 ± 2.31 | 56.31 ± 2.84 | 58.07 ± 3.34 | 57.35 ± 2.98 |
| 0.25 | train | 0/.5/.5 | 3/5 | 8 | **58.48 ± 3.06** | 58.02 ± 2.09 | 62.13 ± 3.07 | 56.62 ± 2.75 |
| 0.25 | trainval | 0/.5/.5 | 3/5 | 8 | 58.42 ± 2.99 | 58.39 ± 2.98 | **62.21 ± 3.38** | 57.32 ± 2.60 |
| 0.5 | valid | 0/1/0 | 4/5 | 8 | 54.53 ± 1.50 | 55.91 ± 2.13 | 56.02 ± 1.95 | 55.98 ± 1.55 |
| 0.5 | train | 0/.5/.5 | **5/5** | 7 | 56.10 ± 1.34 | 55.79 ± 2.37 | 60.05 ± 2.61 | 54.46 ± 1.88 |
| 0.5 | trainval | 0/.5/.5 | **5/5** | 7 | 57.53 ± 2.39 | 57.65 ± 2.64 | 60.85 ± 3.37 | 56.76 ± 2.61 |
| 1.0 | valid | 0/.25/.75 | 5/5 | 9 | 56.97 ± 3.56 | **58.93 ± 2.97** | 59.82 ± 3.40 | **58.43 ± 3.94** |
| 1.0 | train | .5/.5/0 | 2/5 | 6 | 56.63 ± 2.04 | 56.95 ± 1.73 | 58.99 ± 2.15 | 55.75 ± 1.88 |
| 1.0 | trainval | .5/.5/0 | 2/5 | 6 | 56.93 ± 2.46 | 57.87 ± 2.07 | 59.38 ± 2.80 | 56.62 ± 2.12 |

Reading:
- **acc2 is below the 59.62% majority baseline in all 9 configs** — plain accuracy is not a
  meaningful metric on MOSI. Use balanced accuracy / AUC.
- **Weak signal, large noise:** balanced accuracy 54.5–58.5 with seed sd ±1.3–3.6, so most
  config differences are within noise.
- **Train-fit helps modestly and stabilises λ:** +3.2 (λ_club .25), +1.6/+3.0 (.5), ≈0 (1.0) in
  balanced accuracy. Under `valid` the consensus λ lands in three different simplex regions
  across λ_club; under `train`, λ_club 0.25 and 0.5 agree on (0, .5, .5), and λ_club 0.5 is
  the only fully accepted consensus (5/5).
- **λ selection is weakly supported everywhere** (worst rank 6–9 of 15).
- `train` and `trainval` pick identical λ by construction (same selection; only the final
  refit differs).
- **No matched-width MOSI baselines exist under these protocols yet**, so there is no
  comparison. Earlier (different setup) MOSI PRISM balanced accuracy was 58.24.

## MOSI — existing baselines (inventory, 2026-09-13)

| baseline | seeds | probe width | probe protocol | status |
|---|---|---|---|---|
| GMC `gmc_filmnone_base` | 5 | 40 | valid-fit | not width-matched |
| CoMM `comm_filmnone_base` | 5 | 40 | valid-fit | not width-matched |
| FactorCL `factorcl_filmnone_base` | 5 | 80 | valid-fit | OLD 2-head readout — not faithful |
| CLIP, Cross+Self | 0 | — | — | missing |
| anything under `PROBE_FIT=train` | 0 | — | — | missing |

Existing 5-seed numbers (valid-fit protocol, test 686):

| method | balanced acc | non-neutral | AUC |
|---|---|---|---|
| GMC (w=40) | **59.76 ± 3.67** | 60.18 ± 2.42 | **63.29 ± 3.10** |
| CoMM (w=40) | 59.29 ± 2.05 | **60.37 ± 1.02** | 62.91 ± 3.50 |
| FactorCL (old readout) | 52.30 ± 2.00 | 54.30 ± 3.14 | 53.83 ± 2.97 |
| PRISM, best under valid (λ_club 1.0) | 56.97 ± 3.56 | 58.93 ± 2.97 | 59.82 ± 3.40 |
| PRISM, best under train (λ_club .25) | 58.48 ± 3.06 | 58.02 ± 2.09 | 62.21 ± 3.38 |

Under the same valid-fit protocol, **GMC and CoMM are ahead of PRISM on MOSI** by ~3 pts
balanced accuracy and ~3.5 pts AUC. PRISM's best train-fit result is still below the
baselines' valid-fit numbers, before the baselines get the train-fit boost. Seed noise is
large (±1–3.7), so the gap is not significant at n=5, but the direction is consistent.

---

# CH-SIMS — PRISM vs baselines (complete, 2026-09-21)

Protocol: `probe_fit=train` (standard linear evaluation), `readout_dim`, 5 seeds (42–46),
3 tasks (M / T / V; **A was never probed**). PRISM = `simplex_enc_decomp_R`, **λ_club = 0.25**
— re-selected here, and *different* from the lc 0.5 recorded elsewhere for CH-SIMS.
Widths: PRISM 64, GMC/CoMM/CLIP 64, FactorCL 70.

CH-SIMS is class-imbalanced and the probe uses `class_weight='balanced'`, which trades plain
accuracy for balanced accuracy. **Balanced accuracy against a 50% floor is the correct
metric here**; plain accuracy sits below the majority rate for *every method including the
baselines*, so it is a property of the dataset + probe, not of PRISM.

## Balanced accuracy (test, 5 seeds)

| method | dims | task M | task T | task V |
|---|---|---|---|---|
| CLIP | 64 | 58.83 ± 1.59 | 56.66 ± 3.76 | 56.48 ± 2.64 |
| GMC | 64 | 67.15 ± 2.15 | 66.46 ± 4.12 | **66.36 ± 1.94** |
| CoMM | 64 | 64.30 ± 5.24 | 65.47 ± 4.06 | 64.79 ± 2.80 |
| FactorCL | 70 | 59.77 ± 1.75 | 61.71 ± 3.19 | 60.02 ± 2.93 |
| **PRISM** (consensus λ) | 64 | **67.95 ± 3.43** | **69.20 ± 4.48** | 66.20 ± 2.65 |
| PRISM (per-seed argmax) | 64 | 67.80 ± 2.56 | 69.26 ± 5.89 | 64.64 ± 3.30 |

AUC: PRISM 74.32 / 76.19 / 72.41; GMC 73.91 / 71.17 / 73.31; CoMM 69.02 / 71.92 / 69.32;
FactorCL 64.40 / 66.42 / 63.31; CLIP 61.06 / 59.68 / 59.53.

Plain accuracy (majority = 69.37 / 73.52 / 65.65): PRISM 67.05 / 68.62 / 66.35,
GMC 66.65 / 64.29 / 65.99, CoMM 63.98 / 64.77 / 63.89, FactorCL 59.13 / 60.18 / 60.26,
CLIP 58.82 / 56.81 / 55.97. Only task V clears majority, and only for PRISM and GMC.

## Paired significance (PRISM consensus λ vs each baseline, by seed, balanced acc)

| vs | task M | task T | task V |
|---|---|---|---|
| CLIP | +9.12, p = 0.009, 5/5 | +12.53, p = 0.017, 5/5 | +9.72, p = 0.008, 5/5 |
| FactorCL | +8.18, p = 0.004, 5/5 | +7.49, p = 0.003, 5/5 | +6.18, p = 0.001, 5/5 |
| CoMM | +3.65, p = 0.32, 4/5 | +3.73, p = 0.24, 4/5 | +1.41, p = 0.29, 4/5 |
| GMC | +0.80, p = 0.75, 4/5 | +2.74, p = 0.50, 4/5 | **−0.16, p = 0.93, 2/5** |

**PRISM beats CLIP and FactorCL decisively on all three tasks. It is not separable from
GMC or CoMM**, and GMC nominally edges it on task V.

## The per-task-λ claim does NOT hold on CH-SIMS

Consensus λ (lc 0.25): M = (0.25, 0.25, 0.5), T = (0.75, 0, 0.25), V = (0.25, 0.5, 0.25) —
three different preferences, as the headline would want. But applying each task's λ to every
task (validation balanced acc, 5-seed mean) gives a **non-dominant diagonal**:

| task ↓ / λ → | λ\*_M | λ\*_T | λ\*_V |
|---|---|---|---|
| M | **65.07 ± 2.59** | 64.58 ± 3.54 | 64.36 ± 3.45 |
| T | 63.61 ± 1.73 | *63.28 ± 2.06* | 62.18 ± 2.57 |
| V | 65.63 ± 2.91 | 64.25 ± 3.36 | **66.05 ± 2.40** |

Task T is **better under task M's preference than under its own**. Over the full 15-point
grid the consensus λ ranks 2/15 (M), 6/15 (T), 1/15 (V), and the whole row spread (≤ 1.4 pts)
is inside the seed spread (1.7–3.5). The curve is flat; selection is not doing work here.

**Verdict: CH-SIMS is a negative result and should be reported as one.** It is the dataset
where the feature-level gate already flagged M as borderline (+4.86 against a 5.0 margin),
and PRISM behaves exactly as predicted when the modality structure is weak: it matches the
strongest λ-blind baseline (GMC) and its preference axis goes flat. The honest framing is
"the simplex does not resolve tasks whose modality structure the features themselves barely
separate" — which supports the method's scope claim rather than undermining it.

**Caveats / gaps.** (i) Task **A was never probed**. (ii) The cross-λ matrix above is on
*validation*; only the diagonal was computed on test (`fixedlam_*` dirs contain one task
each), so the off-diagonal test numbers do not exist. (iii) CH-SIMS is the only dataset
reported at `probe_fit=train`; every other dataset's headline is valid-fit. That
inconsistency must be resolved before publication — see the protocol note below.
