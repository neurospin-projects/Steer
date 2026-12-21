# EXP42 stages B1 + C: the online CLUB critic is effectively blind during training, while a correctly fitted critic points CLUB in the semantically right direction

**Data:** Trifeature, frozen final checkpoints, 3 seeds each:
- STEER V2.0 = `exp27_cond_d9600unifullexcl` (CLUB β 0.5);
- NoCLUB = `exp29_cond_unifullexcl_club0`;
- the preference-independent model `exp29_fixed_unifullexcl_C` (stage C only; its 3 stage-B1 tasks hit a one-preference bug, now fixed, to be rerun).

**Evaluation:** held-out images with matched evaluation pairs (B = 128 negatives).

**Tools:** `critic42.py` and `semgrad42.py`. No training.

## B1. Critic reliability (held-out; mean over seeds; modality 1 / modality 2)

| critic | STEER V2.0 AUC | InfoNCE (floor −4.85) | gradient cos with a converged critic | gradient norm ratio | NoCLUB model AUC |
|---|---|---|---|---|---|
| **online critic, as used in training** | **0.575 / 0.636** | **−0.41 / −0.70** | **+0.01 / +0.00** | **0.06 / 0.05** | 0.50 / 0.50 (never trained) |
| online critic + 600 more steps (P0) | 0.911 / 0.927 | −4.24 / −3.85 | 0.54 / 0.47 | — | 0.98 / 0.99 |
| fresh P0, pooled (STEER's strategy) | 0.986 / 0.986 | −4.39 / −3.95 | 0.75 / 0.69 | 0.48 / 0.29 | 0.97 / 0.98 |
| fresh P0m (pooled rows, 128 negatives) | 0.986 / 0.985 | −4.27 / −3.81 | 0.75 / 0.67 | 0.37 / 0.21 | 0.97 / 0.99 |
| fresh P1 (within-preference) | 0.988 / 0.986 | −4.37 / −3.94 | 0.79 / 0.77 | 0.42 / 0.23 | 0.97 / 0.99 |
| fresh P2 (preference-conditioned) | 0.982 / 0.986 | −4.35 / −3.93 | 0.79 / 0.76 | 0.43 / 0.23 | 0.97 / 0.99 |
| fresh P4 (centroid only, tested everywhere) | 0.908 / 0.745 | −2.12 / −0.35 | 0.53 / 0.44 | 0.33 / 0.16 | 0.97 / 0.97 |

- **Critic step time:** P0 163 ms, against 18–20 ms for P1 / P0m / P2. That is **9× faster within preference**; measured, not the theoretical 15×.
- **Preference false negatives:** a cross-preference copy of the same sample scores +10 to +19 above random negatives for every critic. In P0 these copies are negatives, but P0 still learns as well as P1.

**Findings:**

1. **The critic actually used during training is close to useless.**
   - Its AUC is 0.58–0.64 and its InfoNCE is far from the floor.
   - Its CLUB gradient is **orthogonal** to a correctly fitted critic's (cos ≈ 0.00) and only 5–6 % of its size.
   - Yet the dependence it should measure is large: any fresh critic reaches AUC ≈ 0.99, with a CLUB estimate of 20–68 against 0.7–1.3 online.
   - The low online AUC is **estimator failure, not independence**. The question in §6 is answered: the encoder evades the one-step, stale critic.
2. **CLUB did not reduce dependence in STEER V2.0.** u–r dependence for fresh critics is the same in the CLUB model as in NoCLUB (AUC 0.986 vs 0.97; CLUB estimate ~23 vs ~21).
3. **Preference pooling is not the cause.**
   - P0, P0m, P1 and P2 reach the same AUC and the same alignment with the converged direction.
   - Within-preference critics are a **free 9× speed-up** with equal quality.
   - The centroid-only critic does not transfer to the vertices.

## C. Semantic direction of each CLUB formulation

Measured with a **well-fitted** critic, averaged over preferences and seeds, on STEER V2.0 modality 1. The two numeric columns that follow give the cosine of −∇CLUB with each diagnostic factor-probe direction (shape / deformation / texture), and the probe-accuracy change after a small step along −∇CLUB (ε = 0.1).

| formulation | cos R / U1 / U2 | Δ accuracy R / U1 / U2 (pp) | cos with the unique SSL gradient |
|---|---|---|---|
| C0 within-modal, u1 vs sg r1 | −0.36 / −0.00 / −0.00 | **−15.4** / −0.4 / −0.1 | −0.07 |
| **C1 cross-modal shared head, u1 vs sg r2** | **−0.51** / +0.00 / −0.00 | **−30.8** / −0.5 / −0.4 | −0.10 |
| C2 cross-modal encoder, u1 vs sg h2 | −0.41 / +0.00 / −0.02 | −23.4 / −0.5 / −1.9 | −0.09 |
| C3 unique-to-unique, u1 vs sg u2 | −0.40 / +0.01 / −0.02 | −19.1 / −0.5 / −1.7 | −0.07 |

- The same ordering holds on NoCLUB (C1: −41.5 pp shape at −0.4 pp deformation) and on the preference-independent model.
- On modality 2, shape suppression is smaller (u2 shape 98–100 %), and changes in deformation from u2 / texture from u1 are at chance (10 %), so they don't count.

**Findings:**

4. **With a reliable critic, every formulation removes the redundant factor (shape) and spares the unique factors.** The penalty is semantically correct. C1 is the most selective: about 2× C0's shape removal at the same unique cost.
5. **u1 still carries 90–91 % shape** in STEER V2.0, the same as NoCLUB. This is the direct consequence of finding 1: CLUB never acted.
6. CLUB descent is only mildly opposed to the unique SSL objective (cos −0.02 to −0.10): no strong conflict.

## Gate decisions (protocol stages B and C)

- **Critic strategy:** pooling is ruled out as the cause. Within-preference P1 is adopted for efficiency; quality is equal.
- **Formulations for training:** C1 (primary) and C2 (secondary). C0 remains the control.

## What this changes

STEER's CLUB failure on Trifeature is primarily a **critic-tracking failure**: the encoder outruns a one-step, critic-first, stale critic. It is not the choice of target or of pooling. The target choice still matters for efficiency, and C1 is 2× more selective.

Any stage-E specialist trained with the current online critic would inherit the blind critic. The **smallest justified correction** to test next is critic tracking: FactorCL's encoder-then-critic order with recomputed inputs, and / or a critic refreshed to a reliability criterion before each encoder use. Test it under the existing gradient cap, which keeps an effective critic from collapsing the heads (Exp39 K / FK). Then train fixed specialists with C1.

**Pending:** the 3 fixed-C critic tasks (bug fixed). B2 trajectory analysis (the critic over training and representation drift) needs the Exp40 runs that save critics.
