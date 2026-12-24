# EXP56 protocol: does the few-label advantage of 54E survive two new training seeds?

Written on 2026-12-24, before any run of seeds 43 and 44 existed and before the strict-budget comparison of single representations was computed for seed 42.

## Models and runs

P (plain, one centroid objective), A1 (adapters, exclusive routing, adapter rate x1), 54E (A1 + variance penalty on the encoder outputs). Code of Exp50LR (`train50f.py`) and Exp54 (`train54.py`), unchanged; only `--seed`. 200 epochs, 3,600 updates. Seeds 43 and 44: six new runs. Seed 42 is reused.

As for seed 42, P and A1 are trained to epoch 30, saved, and continued to 200; 54E starts from the epoch-30 state of A1 **of the same seed**.

**Matching inside a seed.** Same starting tensors (checked by `verify50f.py --seeds`), same sample order and same worker random streams (functions of seed and epoch; checked by `verify56.py`), same mined partners file. 54E must equal A1 exactly up to epoch 40; the trainer prints the largest difference.

## Status of the evidence

Seed 42 is exploratory: the hypothesis was found on it. Seeds 43 and 44 are the replication. A mean over three seeds is shown but is not the test.
The images of the held-out set were already used for seed 42; new seeds do not make them new images.

## Primary endpoint (fixed)

- Linear probe, held-out 3,000 images, mean over shape, deformation, texture, then mean over 5 % (120 labels) and 10 % (240 labels).
- **Strict budget:** no validation label. C (0.01, 0.1, 1, 10), representation and preference are chosen per task by 5-fold cross-validation inside the labelled images; ties: lower cross-validated loss.
- Candidates: the single encoders and heads h1, h2, r1, r2, u1, u2. P: 6 candidates. A1, 54E: the same 6 at the centroid and the three vertices (24). The full 16-point grid (96) is secondary.
- Five labelled subsets, identical for all models and seeds.

**Comparisons:** 54E - P and 54E - A1.

**Rule, per comparison.** In one seed the advantage is *present* if the held-out difference is at least +1.0 point, its 95 % paired bootstrap interval over images excludes 0, and the difference on the 200 test images is positive.
- present in both 43 and 44: **confirmed**
- in one: **not settled**
- in none: **not confirmed**

STEER has more candidates than P. This is part of what is tested (it is what a user of STEER would do), and Exp55-ext measures separately what the larger search costs or gains.

## Secondary (no verdict)

1, 5, 10, 25, 100 % of labels; four heads and both encoders concatenated; centroid, intended, one global point, point chosen per task; best single representation with the 200 validation labels (the Exp55 reading); per-task results; MLP.
Seed variability (SD over 42, 43, 44, n = 3) and labelled-subset variability (SD over five subsets) are always given separately. Subsets are not seeds.

## Steering diagnostics

The evaluation and rules of Exp54 are repeated unchanged for each seed: at a vertex the unwanted factor falls by at least 10 points against the centroid (linear and MLP, held-out, same sign on test), the wanted one by at most 3, effective rank at least half of that of A1, and the centroid keeps both factors within 3 points of A1. Reported for each seed: the four verdicts, all heads (shape in u1 and u2 included), norms, rank, CKA, 15-point simplex.

Nothing here is changed after results are seen. Failures are reported as failures.
