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
- **Remaining:** Exp29 E1/E2 (independently trained preference-independent and matched-capacity encoders) and E3 (adaptive read-out on those fixed encoders).
- **Proposed wording:** *pending E1–E3.*

## 2. Necessity of preference-weighted losses

- **Reviewer:** unknown.
- **Text:** paraphrase — original text not recovered. From our notes: justify "changing the loss weights alone can still lead to a common compromise across preferences", and the original ablation showed little difference without loss weighting.
- **V1 limitation:** removing loss weighting changed little.
- **V2 modification:** exclusive routing makes the loss weight enter the adapter gradients as λ_k² (vs λ_k / 3 uniform).
- **Evidence:** Exp29 A (A1–A4), pending.
- **Status:** open.
- **Remaining:** Exp29 A results.
- **Proposed wording:** pending.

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
- **Evidence:** Exp29 B (7 adapter + 4 plain specialists, data-matched, compute reported), pending.
- **Status:** open.

## 6. Necessity of CLUB

- **Reviewer:** unknown; not recovered (may be our own question).
- **V1 evidence:** Exp20 (fixed models) found CLUB not to be the U1 bottleneck; removing it let u1 absorb shape.
- **V2 modification:** routing confines the CLUB gradient to base + U adapters + u head.
- **Evidence:** Exp29 C (C1 vs D), with cross-head accessibility, pending.
- **Status:** open.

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
- **Remaining:** Exp29 D1 dense simplex; D3 calibration diagnostic.
- **Status:** characterised; limitation acknowledged.

## 9. Matched-capacity comparisons

- **Reviewer:** unknown; not recovered.
- **Evidence:** Exp29 E2 = adapter specialist at the centroid (identical parameters, preference-independent), pending.
- **Status:** open.

## 10. Generalisation to real-world multimodal datasets

- **Reviewer:** unknown; not recovered.
- **Status:** open, as a separate programme.
- **Earlier material:** STEER V1 on MOSEI / MultiBench is not V2; CH-SIMS was dropped (see project notes).

---

## Update log

- **2026-12-15:** tracker created. Exp27 and Exp28 evidence entered. Exp29 Priority 1 (A, B, C, plus E1 / E2 inside B and the D1 dense grid) built and handed off.
