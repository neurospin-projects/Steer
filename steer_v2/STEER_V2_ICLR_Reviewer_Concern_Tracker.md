# STEER V2 — ICLR reviewer concern tracker

*Created 2026-12-15; update after every completed experiment.*

**Recovery of reviewer text.** Only one reviewer passage survives verbatim in the project files: Reviewer **2AJ7**, quoted in `Output_local/reprobe_20261118_audit/REBUTTAL_DRAFT.md`. The other concerns below exist only as our own paraphrases:
- `PROOF_loss_weighting_collapses.md`;
- `EXPERIMENT_loss_weighted_baselines.md`;
- `RESULTS.md`;
- the project memory notes.

They are marked **paraphrase — original text not recovered**, and their reviewer identifiers are unknown. Please add the OpenReview reviews (or a copy) so the exact text and identifiers can be filled in. Nothing below is invented as a quotation.

---

## 1. Encoder conditioning vs adaptive read-out

- **Reviewer:** 2AJ7.
- **Exact text (verbatim):** "whether the preference coordinates control the intended shared and modality-specific information. The PID analysis concerns downstream predictions, while accuracy changes with a fixed readout show that encoder conditioning affects performance but do not directly establish the intended information-level behavior."
- **V1 limitation:**
  - A preference-independent encoder plus a preference-dependent (`dim`) read-out reproduced V1's steering.
  - The 2×2 ablation showed λ-in-encoder null and a never-conditioned encoder within 0.87 pp (internal memory notes).
- **V2 modification:**
  - Fixed-dimensional representation; no adaptive read-out.
  - Conditioning in all conv layers (B_all) with exclusive routing.
- **Evidence:**
  - Exp28: preference-dependent information in the encoder output h itself, with no read-out. MLP I_LB, U1 2.71 vs 1.73 bits and U2 2.14 vs 0.02 bits at the own vs R vertex.
  - Cross-preference probe transfer fails, so each preference changes h.
- **Status:** partially addressed.
- **Exp29 E1 / E2 (done):**
  - Conditioning helps R (one-shot +30.5 over the best preference-independent model, and S_C has identical parameters, so this is not a capacity effect).
  - It gives no U benefit: a plain uniform model reaches U1 79.6 / U2 70.4 vs D 79.0 / 68.3.
- **Remaining:** E3 (adaptive read-out on the fixed encoders).
- **Proposed wording:** "encoder conditioning provides selectivity (suppression of non-requested factors) and one-shot accessibility of the shared factor; it does not increase the quality of the modality-specific representation beyond a preference-independent model" (pending E3).

## 2. Necessity of preference-weighted losses

- **Reviewer:** unknown.
- **Text:** paraphrase — original text not recovered. From our notes: justify "changing the loss weights alone can still lead to a common compromise across preferences", and the original ablation showed little difference without loss weighting.
- **V1 limitation:** removing loss weighting changed little.
- **V2 modification:** exclusive routing makes the loss weight enter the adapter gradients as λ_k² (vs λ_k / 3 uniform).
- **Evidence (Exp29 A, done):**
  - Under exclusive routing preference weighting is NECESSARY: selectivity R1 +21.0, U1 +7.9, U2 +9.4 pp.
  - Without routing, uniform weighting leaves NO steering (A1 selectivity ≈ 0).
  - Routing alone steers R but barely U.
- **Status:** addressed.
- **Proposed wording:** "both the preference-weighted objective and objective-specific routing are required; with routing, the weighting enters each adapter family's update as λ_k², concentrating it near the family's vertex".

## 3. Semantic correspondence of R, U1, U2

- **Reviewer:** 2AJ7 (same passage as concern 1: "intended shared and modality-specific information").
- **V1 limitation:** in the PID analysis the unique coordinates went the wrong way. Steering tracked adapter magnitude, not semantics (internal notes).
- **V2 modification:**
  - redesigned benchmark: deformation U1, relational texture U2;
  - mined U1 positives;
  - routing.
- **Evidence:**
  - Exp28 conditional bounds: I(U1; h1 | R) ≈ I(U1; h1).
  - Controls: U2←M1 and U1←M2 stay at chance.
- **Status:** partially addressed.
- **Remaining:**
  - the miner is benchmark-specific (needs ablation F's matched-positive comparisons);
  - real-world data.
- **Proposed wording:** pending.

## 4. Information-level vs prediction-level steering

- **Reviewer:** 2AJ7 (verbatim above).
- **V1 limitation:** accuracy-only evidence.
- **V2 modification:** none (evaluation change).
- **Evidence:**
  - Exp28 linear / MLP I_LB on all three factors over 22 preferences, with bootstrap intervals.
  - U information is controlled; R is at its ceiling, so R steering is accessibility only.
- **Status:** addressed for U1 / U2; R reported as accessibility.
- **Remaining:** sealed-set confirmation.
- **Proposed wording:** "the preference coordinate monotonically controls the decodable information about the modality-specific factors (lower bounds), and the accessibility of the shared factor".

## 5. Comparison with independently trained specialists ("why not N loss-weighted models?")

- **Reviewer:** unknown.
- **Text:** paraphrase — original text not recovered. From `EXPERIMENT_loss_weighted_baselines.md`: "why train one preference-conditioned model when you could just train N baselines with different loss weightings?"
- **V1 evidence:** MOSEI loss-weighted sweeps of GMC / CoMM / FactorCL. These are on another benchmark and not V2.
- **V2 modification:** none.
- **Evidence (Exp29 B, done):**
  - At the vertices D matches plain specialists on each own factor; there is no shared-knowledge gain.
  - At mixed preferences D beats routed adapter specialists on U (which collapse U2 to 13–16 %), but is worse on R at U-heavy mixtures.
  - Cost: one model at ~1/3 of seven specialists.
- **Status:** addressed (amortisation, not improvement).

## 6. Necessity of CLUB

- **Reviewer:** unknown; not recovered (may be our own question).
- **V1 evidence:** Exp20 (fixed models) found CLUB not to be the U1 bottleneck; removing it let u1 absorb shape.
- **V2 modification:** routing confines the CLUB gradient to base + U adapters + u head.
- **Evidence (Exp29 C, done):** CLUB is NECESSARY. Without it:
  - U2 own −10.6;
  - R1 selectivity −9.6;
  - unwanted U2 in r2 +10.4, U1 in r1 +6.2;
  - U2 I_LB −0.30 bits;
  - cost +50 % training time.
- **Status:** addressed.

## 7. Distinction from PaLoRA

- **Reviewer:** unknown; not recovered.
- **V2 modification:** the exclusive objective-specific backward rule (see `STEER_V2_vs_PaLoRA_novelty_and_positioning.md`).
- **Evidence:** Exp27 / Exp28. Routing creates opposed adapter roles and information-level U control that unrestricted (PaLoRA-style) optimisation does not.
- **Status:** experimental evidence in hand; the literature check (novelty) is pending.

## 8. Mixed-preference behaviour

- **Reviewer:** unknown; not recovered.
- **Evidence:**
  - Exp28: U saturates early (t50 ≈ 0.18); the R family dominates U2 when λ_R ≥ 0.5 and λ_U2 ≤ 0.25.
  - At the centroid all three factors are above adapters-off.
- **Exp29 D1 (done):**
  - U1 saturates by λ ≈ 0.5.
  - U2 at small λ_U2 depends strongly on λ_R (14–57 % at λ_U2 = 0).
  - R2 saturates at λ_R ≈ 0.6.
- **Remaining:** D3 calibration diagnostic.
- **Status:** characterised; limitation acknowledged.

## 9. Matched-capacity comparisons

- **Reviewer:** unknown; not recovered.
- **Evidence (done):** S_C (identical parameters, preference-independent) is far below D on R one-shot (59.9 vs 90.3) and on U.
- **Status:** addressed.

## 10. Generalisation to real-world multimodal datasets

- **Reviewer:** unknown; not recovered.
- **Status:** open, as a separate programme.
- **Earlier material:** STEER V1 on MOSEI / MultiBench is not V2; CH-SIMS was dropped (see project notes).

---

## Update log

- **2026-12-15:** tracker created. Exp27 and Exp28 evidence entered. Exp29 Priority 1 (A, B, C, plus E1 / E2 inside B and the D1 dense grid) built and handed off.
- **2026-12-15:** Exp29 Priority 1 results entered (A, B, C, E1 / E2, D1).
- **2026-12-16:** Exp30 (synthetic comparison) entered.
  - With native objectives STEER V2 fails quality (U1 −8.3 vs CoMM, U2 −15.8 vs SimCLR) and U1 controllability.
  - With matched positives it is the only controllable method, but U2 is 3.7 pp below SimCLR+mined (rule: −3.0; CI includes 0).
  - **Concern 1:** a fixed encoder + adaptive read-out reaches read-out contrasts ≥ STEER V2's encoder-level contrasts, so the encoder-vs-read-out claim must be limited to 'selectivity without a preference-dependent read-out', not 'more selectivity'.
  - **Concern 3:** U gains depend on the benchmark-specific miner. Concern 5: compute comparable, 1 model vs 4.
- **2026-12-16, user decision:** benchmark-specific U1 positive mining is an **accepted experimental choice, not an unresolved methodological requirement**.
  - It uses no sample-level labels and encodes documented knowledge of how the synthetic data are structured: shape and deformation are geometrically intertwined in one image.
  - STEER is a framework; positive construction is dataset-specific.
  - Matched-positive comparisons are the primary synthetic controlled comparison. Native-objective results are kept as a transparent diagnostic.
  - Mining is not transferred to real data.
  - The Exp30 prespecified decisions stand unchanged, including the narrow U2 failure under matched positives (−3.7 vs −3.0).
  - STEER V2.0 (Exp27 D) is frozen; candidate improvements are V2.1 (Experiments 31A–C).
- **2026-12-16:** Experiments 31A / 31B entered.
  - R and U1 quality are competitive or best at every label budget.
  - The only gap is U2 at k ≥ 25 (−3 to −5 pp, about −0.2 bits); it arises in the late M2 layers.
  - No backbone R / U2 conflict, so 31C was not launched.
  - Experiment 32 (adapter strength + inter-preference gradients, inference only) is built and handed off.
- **2026-12-17:** Exp31 real-world first wave (MOSEI, MOSEI-mt, UR-FUNNY, AV-MNIST).
  - STEER V2 matches but does not beat a preference-independent plain encoder (plain better on 4 / 5 MOSEI-mt emotions).
  - Encoder-level preference dependence is weak (validation range 1.2–4.5 pp); the adaptive read-out is worse on test.
  - **Concern 10 (real-world generalisation) remains OPEN, with a negative first result.**
  - Experiment 32: no adapter-strength or inter-preference cause found for the synthetic U2 gap; V2.0 retained.
- **2026-12-18: Experiment 33** (414/414 tasks on TGCC, existing checkpoints): real-world audit.
  - **Read-out explains the preference effects:** a preference-free encoder + adaptive read-out reproduces the downstream preference effects of V1 and V2 on every dataset and task, and matches or beats them on test. This is the reviewers' counterfactual, confirmed on real data.
  - **What the preference does control:** V2 changes the encoder (MOSEI CKA about 0.7) and steers L_R; L_U1 and L_U2 do not steer (flat or worse at their own vertex).
  - **Low label:** the AV-MNIST low-label gain (+6 to +11 pp) is matched by the matched-capacity control, so it comes from capacity, not conditioning.
  - **V1 vs V2:** equal under the same protocol; the 73.14 vs 68.41 contrast was metric plus protocol.
  - **Status:** Concerns 1 (representation-level control) and 10 (real-world) remain open, now precisely characterised. Report: `icml_outputs/jeanzay/exp33_real_world_audit/EXP33_report_real_world_preference_effects_come_from_the_readout_U_objectives_do_not_steer.md`.
- **2026-12-19: Experiment 34** (fixed-preference specialists, Jean-Zay).
  - **AV-MNIST, Case A:** independent specialists specialise L_U1 / L_U2 and the R specialist gives the best downstream representation. Conditional STEER recovers neither, under exclusive or unrestricted routing.
  - **MOSEI-mt, Case B:** no objective trade-off (the compromise dominates every objective), and 3 of 5 tasks carry about 0 recoverable bits.
  - **Status:** Concern 10 narrowed to conditional optimisation on AV-MNIST and task suitability on MOSEI-mt.
