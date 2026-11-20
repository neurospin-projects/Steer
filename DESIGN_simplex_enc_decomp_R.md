# `simplex_enc_decomp_R` — design document

**Status:** design, not yet implemented. Target: trifeature first, MOSEI second.
**Date:** 2026-08-26

---

## 1. The problem this fixes

Every λ-arm built so far uses these two objectives:

```
L_R  = InfoNCE_cross(z_v, z_t)      pulls the two modalities together   -> SHARED
L_U1 = NT-Xent(z_va, z_vb)          pulls two augmentations together    -> SHARED + UNIQUE
```

`L_U1` is plain SimCLR on one modality. It asks for augmentation-invariant content
and contains **no term referencing the other modality**, so nothing subtracts the
shared component. The two objectives are therefore **nested, not competing**:

```
L_R   captures  shared
L_U1  captures  shared + unique      (a superset)
```

What `L_U1` adds beyond `L_R` is exactly the modality's unique part. So the λ axis
between them is only as long as that unique part is large:

| | | |
|---|---|---|
| trifeature | M1 = shape(R) + deformation(U1) | `L_U1` adds real content → λ* variance **0.0000** |
| MOSEI | vision ⊂ text (`vision ⊥ text = 54.03`, chance) | `L_U1` adds nothing → λ* at chance |

The corr sweep measures this directly: contaminating U2 shrinks the gap between
`L_R` and `L_U2` until they are effectively the same objective, and the u2 span
collapses 0.2511 → 0.1979 → 0.1488 (r = −0.723, t = −3.78).

**`use_club = False` in every one of our λ arms.** The machinery to fix this
(`CLUBInfoNCECritic`, `lam_club`, `club_hidden_dim`) is imported and wired, but
gated to `method == "factorcl_warmup"` only.

---

## 2. The constraint PaLoRA imposes on any fix

PaLoRA avoids "preferences cancel to equal weighting" by making the **model**
depend on the preference *before* the losses are computed:

```
λ  ->  W(λ) = W0 + (α/r) Σ_t λ_t ΔW_t  ->  z(λ) = f(x; W(λ))  ->  L(λ) = Σ_t λ_t L_t(W(λ))
```

Because `L_t(W(λ₁)) ≠ L_t(W(λ₂))`, a symmetric preference grid **cannot** collapse
to fixed equal weighting — every preference changes the parameters, the
representation, and therefore the loss landscape.

The naive "clean information atoms" design breaks this. If `z_R`, `z_U1`, `z_U2`
are λ-**independent** and only combined afterwards, then with a symmetric grid
`mean(λ_R) = mean(λ_U1) = mean(λ_U2) = 1/3` and training reduces to a fixed equal
weighting — λ does nothing during training and becomes a readout knob only.

**Design requirement, therefore: keep clean R/U1/U2 components AND retain a
genuine λ-dependent computation before the losses.**

Resolution: **the λ-dependence lives in the ENCODER; the cleanliness lives in the
HEADS.** Different levels, so both are achievable.

---

## 3. Architecture

### 3.1 Encoder — λ-dependent, PaLoRA weight space

Two adapters per modality, routed per-modality (as `simplex4h`, NOT as `simplex6h`):

```
enc1(λ) = W0_1 + (α/r)[ λ_R · ΔW_R^1  +  λ_U1 · ΔW_U1^1 ]
enc2(λ) = W0_2 + (α/r)[ λ_R · ΔW_R^2  +  λ_U2 · ΔW_U2^2 ]
```

M1 never receives a U2 adapter and M2 never receives a U1 adapter. `simplex6h`
gave every modality all three coefficients, which produced heads that carry
mixture weight but receive no gradient from the matching loss — the defect this
design removes.

`h1(λ)` and `h2(λ)` genuinely change with the preference, so the PaLoRA chain
holds and the cancellation cannot occur.

### 3.2 Heads — λ-independent, one objective each

Four plain `ProjectionHead`s, no LoRA, no mixing:

| head | input | trained by |
|---|---|---|
| `r1` | `h1(λ)` | `L_R` |
| `r2` | `h2(λ)` | `L_R` |
| `u1` | `h1(λ)` | `L_U1` |
| `u2` | `h2(λ)` | `L_U2` |

Every head has exactly one objective. No head ever receives mixture weight without
the matching gradient.

### 3.3 Readout — component-wise, non-leaky

```
z(λ) = normalize( [ λ_R · (r1(h1(λ)) ⊕ r2(h2(λ)))  ‖  λ_U1 · u1(h1(λ))  ‖  λ_U2 · u2(h2(λ)) ] )
```

Concatenate the three components and **scale each block by its own coefficient** —
do NOT sum them into one space.

At `λ = (0,1,0)`: the R and U2 blocks are zeroed, and `enc2` collapses to its
unadapted base `W0_2`. Only M1-unique content reaches the probe. This is the
guarantee `simplex6h` could not give: there, `z_t = norm(B_t(h_t))` was still
emitting text at every preference, so the "vision-uniqueness" vertex still handed
the probe a full text representation.

Dimension is always `3 · proj_dim` with dead blocks at the vertices. A linear
probe handles exact zeros without difficulty, and keeping the dimension fixed
across λ is what makes the CKA comparisons well-defined.

---

## 4. Objectives

```
L_R  = InfoNCE_cross( r1(h1(λ)), r2(h2(λ)) )

L_U1 = NT-Xent( u1(h1(λ)^a), u1(h1(λ)^b) )
       + β · clamp( CLUB( u1(h1(λ)) ; r1(h1(λ)).detach() ), min=0 )

L_U2 = NT-Xent( u2(h2(λ)^a), u2(h2(λ)^b) )
       + β · clamp( CLUB( u2(h2(λ)) ; r2(h2(λ)).detach() ), min=0 )

loss(λ) = λ_R · L_R  +  λ_U1 · L_U1  +  λ_U2 · L_U2
```

**CLUB decomposes against R, within modality** — `I(u_m ; r_m)` — matching
FactorCL's actual formulation (`probe.py` / `benchmark_multibench.py:1119`:
`club_v(z_vua, z_vr.detach())`). `r_m` is detached so the penalty pushes `u_m`
away from the shared component without dragging `r_m` around.

The alternative — CLUB against the other modality's features, `I(u_1 ; h2)` — is
closer to the textbook PID definition of uniqueness, but `h2` is itself moving
during training whereas `r_m` is an explicit, purpose-trained estimate of the
shared component. We follow FactorCL. Deferred as a possible ablation.

---

## 5. Training loop

**Preference sampling.** `h(λ)` must be recomputed per preference, so a full
15-point sweep costs 15 encoder passes per batch (why ap5 simplex needed a 20 h
walltime). PaLoRA samples **M preferences per batch**; `num_preferences` already
exists. Default **M = 4**, annealed centre-to-edge via the existing
`anneal_simplex`.

**Critic schedule.** One shared `CLUBInfoNCECritic` per modality, on its own
optimizer (`opt_critic`, `sch_critic` — the pattern already exists). Per step:

1. `opt_critic.zero_grad()`; `critic.learning_loss(u.detach(), r.detach())`; step.
2. `opt_enc.zero_grad()`; encoder+head loss including the clamped CLUB term; step.

Critics are trained on the **pooled** detached batch across the sampled
preferences, not one critic per preference — otherwise the inner loop dominates
the step cost.

**Saved artefacts.** `enc_1.pth`, `enc_2.pth`, `proj_r1.pth`, `proj_r2.pth`,
`proj_u1.pth`, `proj_u2.pth`, `train_meta.json` with `film_mode`,
`simplex_side`, `lam_club`, `readout="concat"`.

---

## 6. Evaluation and predictions

**Test on trifeature first, at corr = 0.00 / 0.25 / 0.50.** Do NOT lead with
MOSEI: `vision ⊥ text = 54.03` is chance, so there is no vision-unique
information for any objective to recover, and a null result there would say
nothing about the method.

Pre-registered predictions:

| # | prediction | metric |
|---|---|---|
| P1 | u2 span resists the corr-induced collapse relative to plain SimCLR | span vs the 0.2511 → 0.1488 baseline |
| P2 | absolute accuracy is **lower or equal** — a true uniqueness objective is harder to optimise because the shared shortcut is removed | HV_λ, best_U |
| P3 | endpoint CKA drops — the components are now genuinely different | probe CKA |
| P4 | λ* stability improves at corr > 0 | within-seed λ* variance |

**P2 matters:** if accuracy rises *and* separation improves, be suspicious — the
CLUB term may not be binding. Check `loss/club` is non-zero and falling.

---

## 7. Risks

1. **CLUB is the weakest link.** It is the only MI-minimiser in this codebase, and
   FactorCL — the only arm using it — is **last** at 63.37, a point below CoMM
   which uses none. If `simplex_enc_decomp_R` underperforms we will not know
   whether that is CLUB instability or uniqueness genuinely being hard.
   **Mitigation:** run a cheap cross-correlation control arm (`‖ẑ_u ᵀ ẑ_r‖²_F`,
   no critic, no inner loop) alongside, so the decorrelation *idea* is not judged
   solely through CLUB's stability.
2. **Cost.** M encoder passes + critic steps per batch. Start with M = 4 and a
   2-epoch smoke test before committing seeds.
3. **Degenerate vertices.** At `λ = (0,1,0)` two of three blocks are exactly zero.
   Verify the probe handles all-zero columns (it should; they are constant
   features) and that `normalize` is applied after concatenation, never to a
   zero vector.
4. **β (`lam_club`) is a new hyperparameter.** Sweep {0, 0.1, 0.5} at one seed
   before running the grid; β = 0 recovers the current behaviour and is the
   natural control.

---

## 8. Naming

`film_mode = "simplex_enc_decomp_R"` — encoder-conditioned (`enc`), explicit
R/U1/U2 decomposition (`decomp`), CLUB decomposing against R (`_R`).

Output dirs derive from `film_mode` as usual, so nothing existing is overwritten.
