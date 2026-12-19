# Original-critic audit (Experiment 36, Phase A §4 — from the code and the checkpoint trees, 2026-12-19)

## Which checkpoints store the critic that trained with the model?

| checkpoints | critic weights | critic optimiser state | consequence for Exp36 |
|---|---|---|---|
| Trifeature STEER V2.0, arm D (`exp27_cond_d9600unifullexcl_s{42,43,44}`) | **yes**: `{best_,cwes_,}club_1.pth` / `club_2.pth` | no | A (original), B (original + k updates), C (fresh) are all computed |
| MultiBench Exp31 (β 0.25), Exp34 specialists, Exp35 (β grid) | **no**: `save_v1_layout` wrote only enc_v / enc_t / proj_* / meta; the critics were only in `resume.pt`, which is deleted when the run finishes | no | **A and B cannot be computed**; only C (fresh critics: convergence, reliability, lr, gradient comparison) is reported. Never substituted by a re-fitted critic under the name "original" |
| MultiBench Exp36 runs (new) | **yes**: club_v / club_t in the final dir, snapshots, cwes and last | yes (`opt_c.pth`) in the final dir and snapshots | A / B / C on real data, at 10 % / 50 % / final (`critic_new`, `grad_new` task lists, after the trainings) |

The trainer now saves the critics with every V1-layout set (`save_v1_layout(..., opt_c)`); the probe ignores the extra files.

## What is known about the training-time critic on real data without its weights

- `train_log.json` records the **training** critic loss per epoch: the sum over the two modalities of the InfoNCE loss on the pooled N = 1920 representations.
  - Its floor is 2 × (−ln 1920) = −15.1.
  - The Exp31 critics finished at about −1.4 (MOSEI-mt) and −3.4 (AV-MNIST).
  - This is the critic's loss on the batch it was just stepped on, not a validation estimate. It suggests a weak dependence signal or a weak critic, but cannot separate the two. Exp36 Phase A separates them: a fresh critic on frozen features gives the attainable level; the Exp36 runs give the original critic itself.
- Both trainers use a **cosine learning-rate schedule on the critic optimiser** (`sch_c`), so the critic lr decays to about 0 by the end of training while the representation is still changing. Flagged as a candidate mechanism for critic lag late in training. It is not changed in Exp36: the critic-steps arm keeps the schedule, so the effect of K is measured under the same lr decay.
