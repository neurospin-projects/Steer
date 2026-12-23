# STEER_EXP50 on real data: MOSEI multitask and UR-FUNNY

Written before any result. Pilot, seed 42: datasets x {A, B} = 4 runs, `steer_exp50mb_{A,B}_seed42`. The Trifeature version has no results yet.

## 1. Question

Does the method of STEER_EXP50 give encoders that follow the preference on real data (vision + text), and does removal help?

## 2. What is kept and what changes

| Part | Real data | Against STEER_EXP50 on Trifeature |
|---|---|---|
| Encoders, heads, optimiser | earlier real-data STEER: transformers of width 40 with R / U adapters, heads of 64, AdamW 3e-4 | different sizes, so that all earlier evaluations and Exp39 stay comparable |
| Preferences, routing | 15 per update, PaLoRA annealing, exclusive | same |
| Conditional negatives | for vision and for text | same |
| Mined partner for u1 | **none**: the mining was made for synthetic deformations | removed |
| CLUB | none | same |
| Removal (B only) | D_W(r) in L_R, D_B(u) in L_Ui, balanced | same formulas |
| Schedule | 15 % ordinary, 5 % ramp, then groups every 5 % of training; removal ramp 5 % | same proportions |
| Start of removal | first group recovery, **whatever the agreement** | on Trifeature it waits for agreement >= 0.8 |

A = conditioning + conditional negatives, penalties measured only. B = A + removal. Reference: Exp39 B (same model without conditional negatives or CLUB, seeds 42-44).

## 3. Main limit, known before launch

Removal assumes that the shared information forms groups that both modalities agree on. Trifeature has 15 discrete shapes and agreement 0.95-1.00. In a very short UR-FUNNY test the agreement was about **0.18**. With the Trifeature start rule, B would probably never start and would equal A, so here it starts anyway.

Consequence: if agreement stays below 0.8, the groups are a coarse partition, not shared classes. D_W can then delete useful detail from r, and D_B removes only the part of u that follows this partition. **A is therefore the main test of STEER here; B is exploratory.**

## 4. Evaluation (existing evaluators, no factor labels exist)

- Own objective at 46 preferences; CKA of the encoders between preferences.
- Predicting u1 from r2 and u2 from r1 (linear and MLP, test R2): shared information left in the unique heads.
- Tasks: balanced accuracy of h1, h2, r1, r2, u1, u2 and the fixed fused representation, linear and MLP; frozen probes transferred between preferences.

## 5. Decision rules

| Rule | Condition |
|---|---|
| Steering, for each of L_R, L_U1, L_U2 | loss at the own vertex below the centroid by more than 2 seed SD (Exp39 B, 3 seeds), and rank correlation with the preference > 0.5 |
| Less shared information in u (B against A) | both R2 at least 25 % lower, at the centroid and at the own vertex |
| Kept (B against A) | own objectives at most 5 % worse; no task more than 1 point lower |

Accuracy is secondary. One seed is a pilot: no claim on differences of about 1 point. Seeds 43 and 44 follow after discussion.
