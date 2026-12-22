# EXP44 report: the critics are reliable on the pretrained Exp27 representations, but reliability is lost within 40 CLUB updates; CLUB evades its own critic without removing shape

**Setup.**
- Trifeature V2, Exp27 STEER V2.0 seed 42, preference fixed at the centroid.
- Frozen: encoders, adapters and shared heads. Trainable: u1 and u2 only.
- Critics: the original FactorCL `CLUBInfoNCECritic`, Adam 1e-4, cross-modal C12 = CLUB(u1, sg r2) and C21 = CLUB(u2, sg r1). Penalty: 0.5 · clamp(C, 0), with the Exp39 cap (CLUB gradient at most 0.5 ‖g_SSL‖).
- Schedule: blocks of 10 head updates, each followed by a gated critic refresh.
- Protocol: `EXP44_protocol_reliability_gated_crossmodal_CLUB_on_frozen_Exp27.md`, frozen before launch.
- Jobs: 205979 (control training), 205980 (club training), 205981 (control evaluation), 205982 (club evaluation).
- **Classification: CRITIC-RELIABILITY FAILURE** (prespecified).
  - The club arm passed the initial gate and refreshes 1–3.
  - At refresh 4 (40 updates), the two independent C12 reference critics agreed only at cos 0.699 (tangential, d/du: 0.695), against the 0.7 threshold. The arm stopped, as prespecified. The thresholds were not relaxed.

## 1. Starting checkpoint

- **Frozen parts reproduce exactly.** h1, h2, r1 and r2 give probe values identical to the existing Exp27 evaluation on both test sets, for example:

  | Probe | Held-out % | Test % |
  |---|---|---|
  | shape ← r1 | 97.4 | 96.0 |
  | deformation ← r1 | 75.5 | 79.0 |
  | texture ← r2 | 52.1 | 48.0 |
  | texture ← h2 | 56.8 | 58.5 |

  Frozen drift was 0 at every block check.
- **Unique factors at start (held-out / test):**
  - deformation ← u1: 81.1 / 84.0 (MLP 83.7);
  - texture ← u2: 50.0 / 50.5 (MLP 48.1);
  - shape ← u1: 93.3 / 89.5 (MLP 92.2);
  - shape ← u2: 99.5 / 99.0.

  Both unique factors are adequately represented (gate ≥ 30 %). Texture in this seed is the weakest of the three Exp27 seeds.
- **The control arm's s000 re-evaluation was still running at the pull**, so its exact-reproduction check of u1/u2 is pending. Its h and r probes are the same frozen weights as above.

## 2. Initial critic fit on the real representations (identical in both arms)

| Direction | Reference val loss (both converged) | Reference vs reference: cos tangential / cos head-param / norm ratio | Main critic: val gap / cos param / ratio param | Gate | Signed CLUB | AUC (diagnostic) |
|---|---|---|---|---|---|---|
| C12 | −2.237 (5,550 updates) | 0.891 / 0.864 / 1.17 | 0.099 / 0.883 / 0.73 | pass after 1,100 updates | 7.97 | 0.931 |
| C21 | −2.474 (4,500 updates) | 0.909 / 0.881 / 1.03 | 0.095 / 0.821 / 0.63 | pass after 600 updates | 6.45 | 0.964 |

- The dependence does not saturate InfoNCE: the floor is −log 128 = −4.85.
- On the pretrained representations, independent critics are reliable, with agreement 0.86–0.91. That is well above what the synthetic saturated case gave (0.56).
- Initial fit, including the pool cache: about 1 min.

## 3. Club arm: what CLUB did in 40 updates

| Refresh (step) | 0 | 1 (10) | 2 (20) | 3 (30) | 4 (40) |
|---|---|---|---|---|---|
| C12 reference-vs-reference cos param | 0.864 | 0.881 | 0.809 | 0.742 | **0.699** |
| C12 main vs references, cos param | 0.883 | 0.878 | 0.823 | 0.732 | 0.699 |
| C12 signed CLUB (main critic, validation) | 7.97 | 6.05 | 5.46 | 4.99 | 8.28* |
| C12 AUC of the penalised critic | 0.931 | 0.769 | 0.748 | 0.702 | 0.790* |
| C21 reference-vs-reference cos param | 0.881 | 0.892 | 0.881 | 0.851 | 0.868 |
| C21 signed CLUB | 6.45 | 6.18 | 6.08 | 6.66 | 6.64 |

\* After 3,000 refresh updates that never passed the gate.

- **Gradient cap:** always active, on 100 % of steps.
  - The raw CLUB/SSL gradient ratio at β = 0.5 was 2.1–5.8 for U1 and 1.7–7.3 for U2.
  - So the effective coefficient was α = 0.04–0.15, far below β.
- **Conflict:** cos(g_SSL, g_CLUB) was −0.19 to −0.21 for U1 and −0.26 to −0.35 for U2. The gradients conflict.
- **Mechanism: evasion, not removal.**
  - In 30 updates the penalised C12 critic lost a third of its estimate (8.0 → 5.0), and its own AUC fell from 0.93 to 0.70.
  - An independent critic refitted after training (mon42) sees the u1·r2 dependence unchanged: AUC 0.939 at Exp27, 0.937 after the club arm. u2·r1 likewise: 0.961 against 0.962.
  - The information is still there:

    | Probe | Exp27 s42 | Club arm after 40 updates | Change |
    |---|---|---|---|
    | shape ← u1, linear (held-out / test) | 93.3 / 89.5 | 91.5 / 89.5 | −1.8 / 0.0 |
    | shape ← u1, MLP | 92.2 | 90.5 | −1.7 |
    | deformation ← u1 | 81.1 | 81.4 | +0.3 |
    | texture ← u2 | 50.0 | 50.7 | +0.7 |
    | shape ← u2 | 99.5 | 99.7 | +0.2 |

  - The heads moved to where the penalised critic is blind, not to where shape is absent. That region is exactly where independently fitted critics stop agreeing: the C12 reference agreement fell from 0.86 to 0.70 in four refreshes.
  - In the control arm at the same step (40), C12 reference agreement was still 0.857. The drop is caused by the CLUB pressure, not by elapsed training.
- **Label-free dependence (nHSIC u1·r2):**

  | Arm | Step 0 | Step 30 | Step 40 |
  |---|---|---|---|
  | Club | 0.260 | 0.225 | 0.242 |
  | Control | 0.260 | 0.299 | — |

  Linear CKA follows the same pattern. Effective rank of u1 went from 108 to 104, and retrieval was unchanged (0.89 → 0.91). No collapse.
- **U2 was barely touched:** C21 stayed at about 6.5, and the C21 critics stayed reliable (0.85–0.89).

## 4. Matched control (SSL only; critics fitted and gated as a diagnostic)

- **Steps 0–40:** the gate passed at every refresh, cheaply: C12 needed 50–200 critic updates per refresh, C21 25–225.
- **Step 50: first periodic fresh refit.** A critic trained from scratch agreed with the warm-started references only at cos 0.57 (C12) and 0.62 (C21). Warm-started critics keep their history, and fresh refits find different gradient fields once the heads have moved.
  - After the replacement, the main critic never passed the gate again. It used the full 3,000-update budget at every refresh from step 50 to 300, with 11 fresh-refit replacements in total.
  - The C12 reference-vs-reference agreement in the control fell to 0.63 at step 60 and recovered to 0.78 by step 300.
- **Implementation caveat:** the main critic has no early-stopping restore, unlike the references. Once its gate failed, it kept training and overfitted the cached pool.
  - Its validation gap grew from 0.09 (step 50) to 3.45 nats (C12) and 4.11 nats (C21) by step 300.
  - Its CLUB estimate rose to 26.9 and 37.9, and its AUC fell.
  - **The control's main-critic CLUB values after step 50 are therefore not valid dependence measurements.** The references and the independent diagnostics are unaffected.
- **Representations (label-free):**
  - nHSIC u1·r2 went 0.260 → 0.316 and u2·r1 0.248 → 0.356 over 300 updates. SSL alone increases cross-modal dependence slightly.
  - Effective rank: u1 108 → 101, u2 72 → 91.
  - Retrieval: u1 0.89 → 0.91, u2 0.71 → 0.79.
  - Validation SSL: L_U2 1.74 → 0.98.
- **Pending:** the control arm's labelled probes (s000 / s030 / s090 / s150 / final) and mon42 were still running at the pull. They will be added. They do not change the classification, which comes from the club arm's prespecified stop.
- **Wall time:** control 37.8 min for 300 updates. Of that, 0.2 min was head updates and about 36 min critic refreshes, dominated by the 3,000-update failing refreshes. Club arm: 3.7 min.

## 5. Criteria (club arm, 40 updates)

| Criterion | Requirement | Result |
|---|---|---|
| S1 | shape −10 pp, linear and MLP | **fail** (−1.8 / −1.7) |
| S2 | unique factor ≤ 3 pp loss | pass (+0.3 / +0.7) |
| S3 | no collapse | pass |
| S4 | reliable critic gradients during active removal | **fail at refresh 4** → prespecified stop |
| S5 | frozen components exact | pass (drift 0; frozen probes identical to Exp27) |

## 6. Answer to the primary question

Can a reliable critic genuinely remove shared information from u1 and u2? **Not with this procedure.**
- The critic is reliable on the pretrained representation.
- Optimising the unique head against it destroys that reliability within about 40 updates. The head finds directions that lower this critic's estimate (−38 %, its AUC 0.93 → 0.70), but a fresh critic and the shape probes show the information unchanged.
- CLUB with a fitted neural critic behaves adversarially here. It removes what the current critic can see, not the dependence itself.
- Separately, the control arm shows that warm-started critics are path-dependent: fresh refits disagree with them at cos 0.57–0.62 after only 50 SSL updates. A gate built on warm references overstates reliability.

## 7. Points for discussion (nothing launched)

1. Whether any per-critic gradient can be trusted when the critic is identified only on the data manifold. Every result here is consistent with the head exploiting off-manifold critic behaviour.
2. Stronger critic regimes, if pursued, need a decision:
   - fresh refits at every refresh;
   - critic ensembles (penalising the mean of several independently fitted critics);
   - early-stopping restore for the main critic.
   These are changes to the protocol and need your approval.
3. From the Exp43 checkpoint scan, unrouted checkpoints carry more texture than Exp27 seed 42: `exp29_off_unifull_C` reads 83.2 / 62.0. They are better starting points for any further test.
4. No additional seeds, per the protocol: the mechanism was not demonstrated.
