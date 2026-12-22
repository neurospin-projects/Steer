# EXP43 report: the HSIC constraint is met but removes only kernel-visible (mostly linear) shape from u1; texture is absent after Stage A, so U2 is uninformative

Trifeature V2, seed 42 pilot. The protocol was frozen before training (`EXP43_protocol_frozen_stageA_then_head_only_constrained_HSIC.md`).
- **Stage A:** the exp29 fixed-centroid recipe with CLUB off, 200 epochs.
- **Stage B:** encoders, adapters and shared heads frozen; only `proj_u1` and `proj_u2` are trained, for 60 epochs, against a matched control.
- **Readout:** all probes are read at the centroid.
- **Labels:** factor labels are used on held-out data only.
- **Tables:** `icml_outputs/jeanzay/exp43_disentangle/20261222/summary/EXP43_tables.md`, with verdicts in `EXP43_verdicts.json`.
- **Jobs:** 194501–194505, all completed.

## Verdicts (prespecified rules)

| head | gate (own ≥ 30, shape ≥ 30) | S1 shape −10 pp vs A and control | S2 unique kept (−3) | S3 no collapse | S4 independent dependence drop | constraint met | class |
|---|---|---|---|---|---|---|---|
| U1 | pass (deformation 75.8) | **fail**: 79.6 vs A 89.9 (−10.3) and control 89.4 (−9.8) | pass (75.5 / 75.3 / 75.8) | pass | pass, weakly (AUC 0.952 → 0.934) | yes (sat. 0.67, β 5.8, no runaway) | **INEFFECTIVE** |
| U2 | **fail**: texture ← u2 = 19.8 | — | — | pass | — | yes (sat. 0.61, β 3.8) | **UNINFORMATIVE** |

- Frozen parts (S5): no drift. The run aborts on any non-zero change, and it completed.
- Shared heads (rule: ≤ 20 pp above chance): **not selective**. deformation ← r1 is 63.6 (chance 10).

S1 fails by 0.2 pp against the control on the 3000-image held-out set. On the 200-image test set, u1 shape is 82.0 against 90.5 (A) and 89.0 (control), i.e. −8.5 and −7.0, so S1 fails there too.

## Mechanism

1. **The constraint is satisfied in its own metric.** Validation nHSIC(u1, r2) goes from 0.327 (control) to 0.096. The shuffled floor is 0.082, so the hsic arm ends at 5 % of the removable dependence. For u2·r1, nHSIC goes from 0.370 to 0.114, against a floor of 0.096–0.128. Linear CKA goes from 0.317 to 0.061, and from 0.312 to 0.059.
2. **The shape information is not removed.**
   - The u1 MLP probe reads shape at 88.0 (hsic) against 89.7 (control).
   - A freshly fitted nonlinear critic still detects u1·r2 dependence at AUC 0.934 (control 0.952).
   - The linear shape probe on u1 drops 9.8 pp, but the nonlinear one drops only 1.7 pp.
   - So the Gaussian-kernel HSIC at median bandwidth and batch 128 removes the *kernel-visible, essentially linear* component. Shape is re-encoded nonlinearly in u1.
   - An HSIC value at its null therefore does not certify independence here.
3. **Texture was lost in Stage A** (the prior risk named in the protocol). Texture accessibility is near chance throughout the frozen model:

   | representation | texture, linear % | texture, MLP % |
   |---|---|---|
   | h2 | 30.0 | 21.1 |
   | r2 | 20.1 | — |
   | u2 | 19.8 | 20.5 |

   - u2 carries shape at 100 %.
   - A head-only Stage B cannot recover information the frozen encoder no longer carries. The U2 arm therefore only shows that HSIC can push the shape dependence of u2 to the floor without changing its probe accessibility (99.7).

## Answers

1. **Can the contrastive objectives preserve unique information under nonlinear dependence removal?** For U1, yes: deformation is 75.5 against 75.3 (control), with MLP 78.7 against 78.4, and u1 retrieval is 0.875 against 0.880. The caveat is that the removal achieved is not nonlinear in effect. For U2 the test is not testable because texture is absent; u2 retrieval drops from 0.825 to 0.770.
2. **Does HSIC genuinely suppress shared information?** No.
   - It suppresses the linear, kernel-visible part: linear shape drops 10 pp and CKA ÷ 5.
   - Nonlinear shape (MLP 88.0) and critic-detectable dependence (AUC 0.93) remain.
3. **Does constrained optimisation prevent collapse?** Yes, in this regime.
   - Effective rank of u1: 134 against 137 (control). u2: 90 against 102.
   - Mean pairwise cosine stays below 0.06, with no dead units.
   - β stays bounded (5.8 and 3.8) without runaway.
4. **Are the dependence constraints achievable?** Yes.
   - The violation crosses 0 around mid-training.
   - Satisfaction over the last 10 % of updates is 0.67 (U1) and 0.61 (U2).
   - ε is the q95 of the shuffled null (0.148 and 0.178).
5. **When does the shared information start disappearing?**
   - Gradually, and it has not saturated. u1 shape by checkpoint:

     | checkpoint | ep0 | ep6 | ep18 | ep30 | ep60 |
     |---|---|---|---|---|---|
     | u1 shape, linear % | 89.9 | 88.7 | 85.4 | 84.8 | 79.6 |

   - Half of the drop comes in the last 30 epochs, as the cosine learning rate decays.
   - The control stays at 89–92 throughout.
6. **Do the HSIC gradients conflict with the contrastive objectives?** Mildly.
   - cos(∇L_U, ∇D) is −0.08 → −0.19 (U1) and −0.09 → −0.09 (U2).
   - The weighted HSIC gradient is comparable in size to the contrastive one: ρ ≈ 0.9–1.0 late, against 0.4–0.8 early.
   - The applied update keeps a positive descent component on both terms: cos ≈ 0.16–0.25.
   - No routing leak: max unintended gradient = 0 in both stages.
7. **Are both unique heads disentangled?** No.
   - U1 is ineffective: the linear drop sits at the threshold, and there is no nonlinear drop.
   - U2 is uninformative because of the Stage A texture loss.
   - The asymmetry comes from Stage A, not from the HSIC term.
8. **Are the shared heads selective?** No.
   - r1 carries deformation at 63.6, so the shared modality-1 head holds most of the unique factor. u1 holds 75.8.
   - r2's texture of 20.1 counts as "selective" only because texture is absent from the whole model.
   - We do not claim disentanglement.
9. **Are we ready for encoder-level disentanglement and preference steering?** No. Two blockers:
   - **(a)** A Stage A model that actually carries texture is needed. The routed fixed-centroid NoCLUB recipe loses it; STEER V2.0 conditional training carried texture.
   - **(b)** A dependence measure that tracks *nonlinear* information. Single-bandwidth Gaussian nHSIC at batch 128 is satisfied while shape remains decodable at 88 %.

   By the protocol's own rule, the 3-seed extension is not warranted, since the pilot is neither a SUCCESS nor a PARTIAL.

## Stage A stability

- 200 epochs ran in 3004 s. The run had no non-finite values.
- Validation loss decreased smoothly to 1.2005, with the best epoch at 188. The train/validation gap matches Exp29.
- cos(L_R, L_U) on the bases falls from 0.27 / 0.25 to 0.02 / 0.04.
- Discarded cross-gradients grow to 1.6–2.3 on the R adapters. They are routed away by design.
- No head collapses: final mean cosine ≤ 0.03.

## Open points for discussion (nothing built or launched)

- **Stage A choice.** Either reuse the STEER V2.0 conditional checkpoint read at C, or fix the texture loss in the fixed-C recipe.
- **Dependence measure.** Multi-bandwidth or larger-batch HSIC, or a properly timed adversarial critic (see the Exp42 timescale issue). This is a methodological question, so I will ask before using a stronger model or higher effort.

## Analysis fix

`analyze43.py` first read the mon42 results under the key `C`, but mon42 stores fixed-centroid models under `pinned`. The result was null AUC and erank values, and S4 was false only because data were missing. After the fix, all verdicts were recomputed.
