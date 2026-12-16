# STEER V2 vs PaLoRA — formulation, distinction, evidence, and pending literature positioning

*Created 2026-12-15. A paper-writing and positioning note, kept separate from the ablation reports. Every claim of novelty below is
provisional until the literature review in §7 is done. No reference is cited here that has not been checked.*

## 1. Notation

- Modalities m ∈ {1, 2}; base weights W_m (all encoder layers trainable).
- Two low-rank adapter families per adapted layer:
  - shared / R family ΔW_m^R = s · A_r B_r;
  - unique family ΔW_m^U = s · A_u B_u (U1 for m = 1, U2 for m = 2);
  - s = alpha / rank = 2.
- Preference λ = (λ_R, λ_U1, λ_U2) on the simplex. Objectives:
  - L_R: cross-modal InfoNCE on r1(h1), r2(h2);
  - L_U1: unified multi-positive U1 contrastive + CLUB(u1, r1.detach);
  - L_U2: NT-Xent + CLUB(u2, r2.detach).
- Write G_k^(m) = ∂L_k / ∂(effective weight of modality m) for the gradient of objective k with respect to modality m's effective layer weight.

## 2. Forward pass (identical in original STEER, unrestricted STEER V2 and STEER V2 with routing)

W_1(λ) = W_1 + λ_R ΔW_1^R + λ_U1 ΔW_1^U,   W_2(λ) = W_2 + λ_R ΔW_2^R + λ_U2 ΔW_2^U

- V1 STEER applies this mix to the final linear layer only.
- STEER V2 (B_all) applies it to conv1–5 and the final layer.

Exclusive routing does **not** change the forward pass.

## 3. Backward pass

**Unrestricted** (original STEER, and STEER V2 "C" / A2). Training objective per preference: L(λ) = λ_R L_R + λ_U1 L_U1 + λ_U2 L_U2.

| parameters | gradient |
|---|---|
| U1 adapters (M1) | g_U1 = s λ_U1 [ λ_R G_R^(1) + λ_U1 G_U1^(1) ] |
| R adapters (M1) | g_R^(1) = s λ_R [ λ_R G_R^(1) + λ_U1 G_U1^(1) ] |
| U2 adapters (M2) | g_U2 = s λ_U2 [ λ_R G_R^(2) + λ_U2 G_U2^(2) ] |
| R adapters (M2) | g_R^(2) = s λ_R [ λ_R G_R^(2) + λ_U2 G_U2^(2) ] |
| base M1 / M2 | λ_R G_R^(1) + λ_U1 G_U1^(1)  /  λ_R G_R^(2) + λ_U2 G_U2^(2) |
| heads | r1, r2 ← L_R only; u1 ← L_U1 only; u2 ← L_U2 only (already exclusive: the CLUB input z_r is detached) |

L_U2 does not reach M1 and L_U1 does not reach M2, so each modality's adapters receive at most two objectives.

**STEER V2 with exclusive objective-specific routing** (arm D / A4). Each objective's gradient is applied only to its own adapter family and head; the base receives every applicable objective.

| parameters | gradient |
|---|---|
| U1 adapters | g_U1 = s λ_U1 · λ_U1 G_U1^(1)   (λ_U1² weighting) |
| R adapters (M1) | g_R^(1) = s λ_R · λ_R G_R^(1)   (λ_R² weighting) |
| U2 adapters | g_U2 = s λ_U2 · λ_U2 G_U2^(2) |
| R adapters (M2) | g_R^(2) = s λ_R · λ_R G_R^(2) |
| base M1 / M2 | unchanged: λ_R G_R + λ_U G_U (fully trainable, every applicable objective) |

The routed rule removes exactly the cross terms s λ_U1 λ_R G_R^(1) (into U1 adapters), s λ_R λ_U1 G_U1^(1) (into R adapters), and the M2 equivalents.

**Effect of the loss weighting** (Exp29 ablation A). With uniform weights L(λ) = (L_R + L_U1 + L_U2) / 3, the routed adapter gradients become s λ_k / 3 · G_k:
- the forward mix still supplies one factor of λ_k;
- the loss no longer supplies the second.

Both weightings sum to 1 over objectives. Under AdamW the overall scale largely cancels per coordinate. What differs is the **relative** weight of the 15 preferences inside one update: λ_k² concentrates each family's update on preferences near its vertex, while λ_k / 3 spreads it.

**CLUB.**
- Without routing, the CLUB gradient reaches base, U adapters, u head and **R adapters**.
- Under routing, the R-adapter path is removed.
- The critic is trained separately on detached head outputs.

## 4. PaLoRA (to be checked against the paper before writing)

**Source used so far:** only the official code, via the comments in our port (`steer_v2/exp11_adapter_placement/multilora.py`, which cites github.com/nik-dim/palora, `src/callbacks/methods/ll/palora_modules.py`).

**As implemented there:**
- every Conv2d and Linear layer is adapted with task-specific low-rank adapters, mixed by the preference ray: ΔW = (alpha / r) Σ_t ray_t B_t A_t;
- the adapter parameters are trained at lr × number of tasks;
- the loss is the ray-weighted sum of task losses;
- a preference-sampling / annealing schedule is used (our `--schedule palora`);
- the base network is trainable;
- gradient flow is unrestricted: every task's loss reaches every active adapter.

**Relative to PaLoRA, STEER V2 differs in:**
- (i) **semantics:** adapters are tied to information components (shared R, modality-unique U1 / U2) of self-supervised multimodal objectives, not to supervised tasks;
- (ii) **modality structure:** each modality mixes only (λ_R, λ_Um);
- (iii) **the backward rule:** exclusive objective-specific routing.

(i) and (ii) were already in STEER V1. (iii) is new in STEER V2.

**To do:** read the PaLoRA paper itself and confirm the formulation, the preference distribution, the schedule and any gradient manipulation before stating the comparison in the paper.

## 5. Evidence so far (internal experiments)

**Exp27 (2 × 2 routing × mining).** Routing changes what the adapters learn:
- R one-shot at the R vertex: 55.8 → 90.3;
- R pair memorisation removed (chance);
- U suppressed at the R vertex (U1 74 → 51, U2 59 → 14);
- at the centroid, ~70 % of the unrestricted R-adapter gradient comes from the U objectives.

The prespecified simultaneous-specialisation rule still failed (1 of 4 genuine gains).

**Exp28 (full simplex, information bounds, ablations, layers):**
- Only the routed model is selective, monotone and information-supported on all four primary measures.
- MLP I_LB at the U1 / U2 vertex vs the R vertex: U1 2.71 vs 1.73 bits; U2 2.14 vs 0.02 bits.
- The R and U adapter families act in **opposite** directions only under routing; in C the families are not opposed.
- R steering is accessibility (R information at its ceiling).

**Exp29 (2026-12-15):**
- Unrestricted optimisation with uniform weights (closest to a weighting-free PaLoRA-style update) produces no steering.
- Routing with uniform weights steers R but not U. Routing + λ-weighted loss (the λ_k² adapter coefficient) is needed for U selectivity.
- CLUB remains necessary.
- **Caution for the claims:** a single preference-independent plain model matches D's best U accuracy, so the contribution is selectivity, not representation quality.

## 6. Limitations (theoretical and empirical)

- **Routing is not disentanglement.** Objective-specific routing fixes which objective updates which parameters. It does not guarantee semantic disentanglement: the shared base still learns from every objective, and the forward pass mixes both families.
- **The semantics come from the objectives.** "U1 adapter" means "adapter trained only by L_U1". Whether L_U1 captures U1 depends on the positive construction, which here is a benchmark-specific residual-profile miner.
- **Asymmetric suppression.** R adapters erase U2 information; U adapters only hide R. There is no proportionality between λ and information.
- **No convergence or Pareto-optimality guarantee** is known for the routed update. It is not the gradient of a single scalar objective with respect to all parameters.

## 7. Literature review — PENDING (do not cite anything below until checked)

Topics to cover, each with verified references:
- objective-specific gradient routing; task-specific parameter updates;
- multi-task gradient masking;
- gradient surgery and conflict resolution (projection / alignment methods);
- preference-conditioned multi-objective optimisation (hypernetwork and conditioned-network Pareto-front methods);
- adapter specialisation (mixture-of-LoRA, task-specific LoRA);
- multi-objective LoRA methods including PaLoRA.

**Question to settle:** is "each objective updates only its own adapter family while a shared backbone receives all objectives, under preference-conditioned forward mixing" already published? Novelty must not be claimed before this is checked.

## Note (2026-12-16)
- The synthetic U1 residual-profile miner is a dataset-specific positive-construction choice, not part of the claimed contribution.
- Comparisons with PaLoRA-style unrestricted optimisation use matched positives (Exp29 / 30), so routing effects are not confounded with positive quality.
- The literature review remains pending.
