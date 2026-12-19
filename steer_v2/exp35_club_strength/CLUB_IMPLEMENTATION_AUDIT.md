# CLUB implementation audit (Experiment 35, Phase A — from the code, 2026-12-19)

**Sources:**
- `pareto_ssl/factorcl.py` (`CLUBInfoNCECritic`, used unchanged by V1 and V2);
- `steer_v2/exp31_real_world/train_mb_v2.py` (MultiBench STEER V2);
- `steer_v2/exp08_steer_preference/train.py` + `common.py` (Trifeature STEER V2.0).

## 0. The reference coefficient differs by dataset

| setting | β (λ_club) | where |
|---|---|---|
| Trifeature STEER V2.0 (Exp27 arm D) | **0.5** | `common.LAM_CLUB` |
| MultiBench STEER V2 (Exp31: MOSEI, MOSEI-mt, UR-FUNNY, AV-MNIST) | **0.25** | `--lam-club` default; the paper's MultiBench value (`lc025`) |

The spec's "β = 0.5" is the synthetic value. **The real-data reference is β = 0.25.** The Exp35 grid is therefore revised, before any new result, to **{0, 0.25 (reference, Exp31, reused), 0.5, 1, 2, 5}**: 0.5 is the synthetic value, and 1 / 2 / 5 are the spec's stronger settings.

## 1. Mathematics

The critic is f: (r, u) ↦ scalar, an MLP on the concatenation [r ‖ u]: Linear(2d, 512) → ReLU → Linear(512, 512) → ReLU → Linear(512, 1). d = 64 (MultiBench) or 256 (Trifeature).

**(a) Critic training loss** (`learning_loss`): an InfoNCE lower bound, minimised by the critic.

```
L_critic = −[ mean_i f(r_i, u_i)  −  ( mean_i logsumexp_j f(r_i, u_j)  −  log N ) ]
```

**(b) Dependence estimate used as the regulariser** (`forward`): the CLUB-style contrast "paired minus all pairs".

```
CLUB(u, r) = mean_i f(r_i, u_i)  −  mean_{i,j} f(r_i, u_j)
```

**(c) What the representation sees.** Inside each unique objective, with r detached:

```
L_Uk = NT-Xent(u_k, u_k')  +  β · max(0, CLUB(u_k, r_k.detach()))
```

**Total objective at preference λ:**

```
λ_R L_R + λ_U1 L_U1 + λ_U2 L_U2,   averaged over the preferences of the update (15 on MultiBench, as trained)
```

So the CLUB gradient applied to the model is (λ_Uk · β / P) ∇ max(0, CLUB(u_k, r_k)), with P = number of preferences in the update. It flows **only through u_k**: r_k is detached, and the critic parameters are not updated by this loss (§3).

## 2. What enters CLUB

| question | answer |
|---|---|
| representations supplied | the heads' outputs u_k = proj_u_k(h_k) and r_k = proj_r_k(h_k), **within one modality** (CLUB_1: u1 vs r1, CLUB_2: u2 vs r2) |
| penalises across modalities? | **no**: no u1–r2, u1–u2 or u2–r1 term exists |
| normalised? | **yes**: `ProjectionHead` L2-normalises its output (`normalize=True`), so CLUB sees unit vectors |
| positive / negative pairs | positive = the same sample's (r_i, u_i); negatives = all cross pairs (r_i, u_j) in the batch (the critic sees N² pairs) |
| batch N | MultiBench and Trifeature (arm D, batch 128): encoder-side CLUB per preference N = 128; critic update pooled over the 15 preferences, N = 1920. (Corrected 2026-12-19: an earlier version said Trifeature 32 / 480; 32 is the batch of the Exp32 gradient diagnostics, not of training) |

## 3. Critic optimisation

| question | answer |
|---|---|
| critic updates per encoder update | **1** (one Adam step per batch, before the encoder step) |
| inputs during the critic update | head outputs computed under `no_grad`, i.e. detached; nothing reaches the encoder or heads |
| optimiser | Adam, lr = model lr (3e-4), with a **cosine learning-rate schedule over the epochs on both trainers** (the critic lr decays to ~0 by the end of training); MultiBench clips the critic gradient at 1.0; **Trifeature does not clip** |
| critic frozen during the representation update? | its parameters are not in the encoder optimiser. Exclusive routing (`autograd.grad` on the permitted groups) never computes a critic gradient. Unrestricted routing's `.backward()` writes into the critic's `.grad`, but `opt_c.zero_grad()` clears it before the critic's next own update, so it has no effect |
| ordering | the critic is fitted on outputs from **before** the encoder step (standard alternating optimisation) |
| β = 0 | the CLUB term is multiplied by 0 (no gradient), but the critic is still trained, so the estimate stays measurable. The Trifeature Exp29 `--lam-club 0` arm instead skips critic training (`CLUB_OFF`) |

## 4. Per-preference behaviour

| question | answer |
|---|---|
| computed per preference? | **yes**: `objective_terms` evaluates CLUB at every preference of the update |
| summed or averaged over preferences? | averaged: each preference's terms are divided by P |
| weighted by the preference? | **yes**: by λ_Uk (it is part of L_Uk), and the adapter gradient additionally scales with the forward coefficient λ_Uk |
| R vertex (1, 0, 0) | λ_U = 0, so **no CLUB** |
| U1 vertex (0, 1, 0) | CLUB_1 at full weight β. In the **conditional** model r1 is a trained head (trained at all preferences with λ_R > 0). In a **fixed U1 specialist** (Exp34) r1 is never trained, so CLUB pushes u1 away from a random projection of h1 |

## 5. Same effective normalisation on all datasets? No

| | Trifeature | MOSEI-mt / AV-MNIST |
|---|---|---|
| β | 0.5 | 0.25 |
| head width | 256 | 64 |
| batch per preference / critic pool | 128 / 1920 | 128 / 1920 |
| critic gradient clip | none | 1.0 |
| schedule | PaLoRA (exponent 5t) | V1 power annealing (exponent τ) |

So "the same β" does not mean the same strength. The effective strength is measured directly (Phase B, γ ratios).

## 6. Memory-efficient implementation

`train_mb_v2.critic_backward` back-propagates the critic loss (a) in row blocks of 128. It touches only the **critic training loss**, not the CLUB estimate (b) nor the representation gradient (c), which still use the original code.

Equivalence was checked in float64: loss identical to 1e-15, whole critic gradient to about 1e-14 relative, for N = 257 / 300 / 640 and blocks 50 / 64 / 128. The Exp31 runs used the unchunked call (mathematically identical).

## 7. Two further real-data deviations found while auditing (documented, NOT changed in Exp35)

1. **Adapter learning rate:** ×1 instead of V2.0's ×10 (Exp33 Phase 1).
2. **Preference annealing:** V1's power schedule (q = 1) instead of V2.0's PaLoRA schedule (exponent 5t). Under q = 1, interior preferences never approach the vertices (the near-vertex share stays 20 %); under PaLoRA it reaches 80 % late in training.

Per the stop condition, neither is combined with the CLUB ablation.
