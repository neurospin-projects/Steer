# CLUB and the exclusive gradient routing (Experiment 35, Phase A §6)

Routing groups (`train_mb_v2.groups`, MultiBench; the Trifeature V2.0 rule is identical):
- **L_R** → both base encoders, both R-adapter families, both R heads;
- **L_U1** → M1 base, M1 U adapters, u1 head;
- **L_U2** → M2 base, M2 U adapters, u2 head.

CLUB_k is part of L_Uk, so it follows L_Uk's group.

## Theoretical matrix: exclusive routing (STEER V2)

✓ = receives gradient; ✗ = blocked by routing; ⊘ = no gradient path at all (independent of routing).

| gradient source | M1 base | M2 base | R adapters M1 | R adapters M2 | U1 adapters | U2 adapters | r1 | r2 | u1 | u2 | critic |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L_R | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ⊘ | ⊘ | ⊘ |
| L_U1 (NT-Xent) | ✓ | ⊘ | ✗ | ⊘ | ✓ | ⊘ | ⊘ | ⊘ | ✓ | ⊘ | ⊘ |
| L_U2 (NT-Xent) | ⊘ | ✓ | ⊘ | ✗ | ⊘ | ✓ | ⊘ | ⊘ | ⊘ | ✓ | ⊘ |
| CLUB_1 (in L_U1) | ✓ | ⊘ | ✗ | ⊘ | ✓ | ⊘ | ⊘ (r1 detached) | ⊘ | ✓ | ⊘ | ⊘ (own loss only) |
| CLUB_2 (in L_U2) | ⊘ | ✓ | ⊘ | ✗ | ⊘ | ✓ | ⊘ | ⊘ (r2 detached) | ⊘ | ✓ | ⊘ (own loss only) |
| critic loss | ⊘ | ⊘ | ⊘ | ⊘ | ⊘ | ⊘ | ⊘ | ⊘ | ⊘ | ⊘ | ✓ |

The ✗ entries are exactly where routing intervenes:
- the M1 encoder output used by u1 depends on the M1 **R** adapters (forward coefficient λ_R), so L_U1 and CLUB_1 would reach them without routing; exclusive routing removes this;
- symmetrically for M2 and L_U2 / CLUB_2;
- L_R would reach the U adapters through the forward coefficient λ_U; routing removes this too.

## Unrestricted routing

Every ✗ becomes ✓; the ⊘ entries are unchanged.

## Checks against the questions of §6

| question | answer |
|---|---|
| CLUB accidentally blocked by routing? | no: CLUB_k reaches M_k's base, U_k adapters and u_k head (verified numerically on trained checkpoints in Exp33: routed − expected = 0) |
| CLUB reaches only the heads, not the adapters? | no: it reaches the U adapters and the base by design (u_k is a function of the conditioned encoder) |
| CLUB reaches families that should stay isolated? | under exclusive routing it never reaches R adapters or the other modality; under unrestricted it reaches M_k's R adapters |
| gradients overwritten during accumulation? | no: routed gradients are *added* into `.grad` per preference and per term (exactness test: routed − expected = 0.0; sequential = joint pass to 3e-8) |
| disproportionate attenuation by averaging? | CLUB is divided by P like every other term, so its *relative* weight to the SSL terms is unchanged by averaging. Its *absolute* adapter signal scales as λ_Uk² (loss weight × forward coefficient), like L_Uk's contrastive part. Measured in Phase B |
| optimiser updates follow the routing? | every trainable parameter is in exactly one AdamW group (228 / 228); AdamW states were not saved, so actual update magnitudes cannot be reconstructed |

## Numerical verification

`clubgrad35.py` reports, for every group:
- `routed_away`: the norm a term would have put on a blocked group;
- the routed norms of every term.

The analysis checks that every ✗ cell has zero routed norm and every ✓ cell a non-zero one.
