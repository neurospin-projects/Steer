# STEER-FactorCL-C1: design, objective, routing and differences from official FactorCL (Exp42, 2026-12-21)

A **FactorCL-inspired STEER adaptation**, not a FactorCL baseline.

**Scope:** Trifeature V2 only. Seeds 42 / 43 / 44, β = 0.5. No other arms, no sweeps.

**Implementation:**
- `steer_v2/exp42_factorcl/fcl42.py`;
- `train.py --exp exp42 --fcl-c1`;
- pre-launch checks `verify_fcl42.py`: **FCL42 PASS**;
- monitoring `mon42.py`.

## 1. Representations (per preference λ = (λR, λU1, λU2); views a and b of each modality; b plays FactorCL's augmented view X′)

| symbol | definition | normalised | trained by |
|---|---|---|---|
| h_k(λ) | STEER encoder (AlexNet + preference-conditioned PaLoRA adapters) | L2 (unchanged) | all routed terms |
| r_k = g_Rk(h_k), u_k = g_Uk(h_k) | STEER SSL heads (unchanged) | L2 (unchanged) | SSL terms + routed CLUB / conditional terms |
| fc_Uk(u_k), fc_Rk(r_k) | dedicated C1 CLUB heads, official `mlp_head(d, d)` = Linear − ReLU − Linear, d = 256 | **none** | the C1 CLUB terms only |
| fcc_Rk(r_k) | dedicated conditional-CLUB heads | none | CC only |
| fci_Uk(u_k) | dedicated conditional-NCE heads | none | IC only |
| club_1, club_2, club_cond | official `CLUBInfoNCECritic` (concat MLP, hidden 512, 1 hidden layer + output) | — | critic learning loss only |
| infonce_cond | official `InfoNCECritic` (concat MLP) | — | with the encoder (as FactorCL's NCE critics) |

**Why the dedicated heads read u_k and r_k, not h_k.** This keeps C1's semantics ("unique of modality k vs shared of the other modality") and makes the penalty act on the SSL representations themselves. A backbone-to-backbone penalty is avoided, as requested.

## 2. Objective (per preference; the encoder loss is the mean over the step's 15 preferences)

```
L_R   = InfoNCE_dot(r1(a), r2(a))                                   STEER shared objective (temperature 0.1)
L_U1  = mined unified NT-Xent(u1(a), u1(b); mined partner)          STEER unique objective (label-free mining)
L_U2  = NT-Xent(u2(a), u2(b))
X12   = CLUB_12( fc_U1(u1(a)), fc_R2(r2(a)) )                         C1, signed, no stop-gradient
X21   = CLUB_21( fc_U2(u2(a)), fc_R1(r1(a)) )
CC    = CLUB_c ( [fcc_R1(r1(a)), fcc_R1(r1(b))], [fcc_R2(r2(a)), fcc_R2(r2(b))] )      conditional, minimised
IC    = −NCE_c ( [fci_U1(u1(a)), fci_U1(u1(b))], [fci_U2(u2(a)), fci_U2(u2(b))] )      conditional, maximised

L(λ) = λR (L_R + β CC) + λU1 (L_U1 + β X12) + λU2 (L_U2 + β X21) + ½ (λU1 + λU2) IC,      β = 0.5
```

with CLUB(x, y) = mean_i T(y_i, x_i) − mean_ij T(y_i, x_j) and NCE = InfoNCE lower bound (official code, no temperature).

**Mapping to FactorCL-SSL.** FactorCL writes S = I(X1;X2) − I(X1;X2|X1′,X2′) and U_k = I(X_k;X_k′) − I(X1;X2) + I(X1;X2|X1′,X2′). Each term maps as follows:

| FactorCL term | STEER-FactorCL-C1 term | weight |
|---|---|---|
| maximise I(X1;X2) | STEER's L_R (kept) | λR |
| minimise I(X1;X2|X1′,X2′) | CC, on the shared branch | λR |
| maximise I(X_k;X_k′) | STEER's unique NT-Xent (kept) | λUk |
| minimise I(X1;X2) | split into **two directed C1 terms**: unique of k against shared of the other modality (X12 in U1, X21 in U2) | λUk |
| maximise the conditional term (shared by U1 and U2) | IC | ½ (λU1 + λU2) |

All CLUB terms use β = 0.5. IC uses weight 1, as in FactorCL.

## 3. Gradient routing (exclusive; verified numerically)

| term | updates |
|---|---|
| λR L_R | base_1, base_2, R adapters 1 + 2, g_R1, g_R2 (unchanged) |
| λR β CC | the R group + fcc_R1, fcc_R2 |
| λUk L_Uk | base_k, U adapters k, g_Uk (unchanged) |
| λU1 β X12 | U1 group + **base_2, R adapters 2, g_R2** (no stop-gradient: the shared branch of modality 2 is also penalised) + fc_U1, fc_R2 |
| λU2 β X21 | U2 group + base_1, R adapters 1, g_R1 + fc_U2, fc_R1 |
| ½ (λU1 + λU2) IC | U1 and U2 groups + fci_U1, fci_U2, infonce_cond |

The CLUB critics never receive an encoder update. No term reaches an adapter family outside its group.

## 4. Optimisation

| item | setting |
|---|---|
| order | **encoder step first** (one AdamW step on all routed gradients), **then one critic step** |
| critic inputs | **recomputed** with the updated encoder (same batch, no gradient to it) |
| critic optimiser | **Adam, lr 1e-4, no weight decay, no scheduler**; club_1, club_2, club_cond |
| critic negatives | **within preference (P1)**: per-preference B × B scores, learning losses averaged over the 15 preferences |
| CLUB in the encoder loss | **signed** (no clamp), no gradient cap, no ramp |
| encoder optimiser | STEER's AdamW (lr 3e-4, wd 1e-4, cosine); the dedicated heads and the NCE critic are in it |
| computation | Exp40 F5 (grouped routed backward, 5-preference chunks, exact critic decomposition). Batched preferences are not used (slower on Trifeature) |
| data, budget, encoders, augmentations, mining, 15 PaLoRA preferences, routing | as STEER V2.0 (exp27 D / exp29 recipe); final weights primary; validation objective every 5 epochs |
| checkpoints | 0, 5, 10, 20, 30, 50, 75 % and final (critics, heads and their states included). Monitored: 0 / 10 / 30 / 50 / 100 % |

## 5. Unavoidable differences from official FactorCL (documented, intentional)

1. **The redundant and unique maximisation terms are STEER's** (dot-product InfoNCE / NT-Xent with mined positives), not FactorCL's concat-MLP NCE critics. They are kept because the user asked to preserve STEER's SSL objectives. Only the conditional maximisation uses FactorCL's NCE critic.
2. **The unconditional I(X1;X2) minimisation is two directed C1 terms** (u_k vs the other modality's r) on heads attached to STEER's SSL heads. FactorCL uses one term on backbone-level CLUB heads.
3. **Preference conditioning:** 15 PaLoRA preferences per step, preference-weighted terms, exclusive routing. FactorCL has no preferences.
4. **Encoder optimiser:** STEER's AdamW 3e-4 with cosine schedule (FactorCL: Adam 1e-4 for all non-CLUB parameters). The critic optimiser follows FactorCL exactly.
5. **Augmented view:** STEER's second augmented view (image augmentations), not FactorCL's vector augmentations.

## 6. Risks monitored, not corrected

- **Hiding.** Dedicated heads can drop information instead of the representation losing it. mon42 measures dependence directly on u_k / r_k with fresh critics (u1|r2, u2|r1 cross-modal; u1|r1, u2|r2 within) and probe-based shape leakage from u_k at every checkpoint.
- **Signed-CLUB instability.** X12, X21, CC, IC, the critic loss and the CLUB-to-SSL gradient ratio on the U adapters are logged per epoch. Per the user, any instability stops the run and is reported. No clamp or cap is introduced.

## 7. Smoke evidence (local H100 NVL)

**verify_fcl42: PASS:**
- routing of all 7 terms;
- no stop-gradient on X12 / X21;
- signed CLUB;
- critics untouched by the encoder step and vice versa;
- critic step on post-update features with the per-preference average;
- heads unnormalised / SSL heads normalised;
- checkpoint reload.

**60-step dry run:** the critic loss decreases (0 → −0.009). The signed CLUB estimates go slightly negative, then positive (X12 +0.002, X21 +0.004). IC decreases (−0.12), and the CLUB / SSL gradient ratio rises from 1e-4 to 5e-3.

**mon42 on that checkpoint:** works at ep000 and final.

## 8. Launch (pending the user)

| stage | budget |
|---|---|
| smoke | 45 min limit |
| 2 GPU tasks (seeds 42 + 43 together, 44 alone) | estimated ~3–4 h each, 6 h limit |
| per-run monitoring and evaluation | 15 mon42 + 3 full evalfast + 12 snapshot evalfast; 3 h limit, each waits only for its own run |
| reference mon42 on STEER V2.0 and NoCLUB | 6 tasks |
