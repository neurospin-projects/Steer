# EXP68 protocol: strength of the preference-dependent variance removal (MM-IMDb)

Written on 2026-12-25 before any Exp68 model was trained. **Exploratory:** the Exp67 test results (A1 and 54E) have already been examined and motivated this experiment. Seeds 45, 46, 47 are reserved for a confirmation and are not trained here.

## Configurations
One constant multiplies the applied encoder removal term of Exp54E. Nothing else changes.

| Strength | 0 | 0.10 | 0.25 | 0.50 | 1 |
|---|---|---|---|---|---|
| Model | A1 (Exp67) | Exp68-A | Exp68-B | Exp68-C | 54E (Exp67) |

- Seeds 42, 43, 44. Term: P_i = strength × ramp × gamma_i × [l_R W(h_i) + l_Ui B(h_i)] / (V(h_i) + eps).
- gamma_i stays the calibration of Exp54E. It is measured on the gradient of the term without the strength (target ratio 0.5 between removal and acquisition gradients), so the strength scales that ratio: 0.05, 0.125, 0.25, 0.5. gamma_i is recalibrated along training in every run, as in Exp54E, so its value may differ between strengths.
- Endpoints: strength 0 skips the term in the code (= A1), strength 1 leaves it unchanged (= 54E). Both are checked numerically on a short run.
- Full training: Exp67 kept weights but no optimizer state, so runs cannot be resumed exactly. Training is deterministic (A1 and 54E are bit-identical at epoch 10 in the three seeds), so the common phase, up to the start of the removal at epoch 20, must be identical. This is verified on the epoch-10 weights.

## Evaluation
eval67.py unchanged: 16 preferences, joined encoders for the steering analysis, budgets 5, 10, 25, 100 %, same subsets, and the released probe. Primary metric AP.

## Choice of one global strength (validation only)
Selection scores: cross-validation inside the labelled films at 5 and 10 %, the validation split at 100 %. No test score is read before the choice is written to `tables/choice.json`. The three budgets have equal weight. A preference is always chosen on two seeds and scored on the selection scores of the third (V1 consensus).
1. **Competitive:** V1-selected AP at most 0.5 below A1 and centroid AP at most 1.0 below A1, on average.
2. **Stable:** mean rank correlation of the preferences between seeds at least 0.5.
3. Among the strengths that pass (A1 is always kept as a candidate): the largest **reproducible genre-by-preference effect**, the square root of the mean cross-seed product of the double-centred landscapes. Differences below 0.05 points count as ties; the smaller strength wins.
Raw span is reported and never used for the choice.

## Answer to the final question (test, chosen strength above 0)
Yes, if all hold on the mean of the 5-10 % budget and of the 100 % budget separately:
- V1-selected AP at most 0.5 below A1 and centroid AP at most 1.0 below A1;
- reproducible span positive in the three seeds and at least halfway from A1 to 54E;
- one preference per genre better than one common preference in the three seeds.
Otherwise the failing conditions are named. If the choice is strength 0, the answer is no.
If performance falls together with the genre-specific effect at every strength, the formulation is in question rather than its strength.

## Diagnostics (no role in the choice)
Effective rank and total variance of h1 and h2, share of the variance explained by the other modality's reference (B/V) and the rest (W/V), AP of h1 and h2 alone, at R, U1, U2, the centroid and the 12 other points.
