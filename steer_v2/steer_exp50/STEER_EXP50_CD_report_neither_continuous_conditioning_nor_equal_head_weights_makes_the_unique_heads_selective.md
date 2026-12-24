# STEER_EXP50 C, D: neither continuous conditioning nor equal head weights makes the unique heads selective

Seed 42. Trifeature C and D, and UR-FUNNY C. Accuracy in %, linear / MLP, held-out 3,000 [test 200]. Chance: shape 6.7, deformation and texture 10. Rules: [protocol](STEER_EXP50_CD_protocol_continuous_conditioning_then_independent_head_specialization.md), section 5. All numbers: [Trifeature](STEER_EXP50_CD_tables.md), [UR-FUNNY](STEER_EXP50MB_CD_tables_UR_FUNNY.md).

A = no removal. B = removal conditioned on k-means groups. C = B with continuous conditioning. D = C with heads trained at equal weight over their active preferences.

## Verdicts

| Question | Answer |
|---|---|
| B vs C: does continuous conditioning help? | **No.** No head is reduced, none is worse. Texture in u2 at the centroid falls 2.9 / 4.4, beyond the 3-point limit |
| C vs D: do equal head weights make all heads selective? | **No.** Only u2 at the centroid counts as "reduced", and it still holds shape at 82 / 85. Deformation steering is not maintained |

## Shape in the unique heads (strongest reading, held-out)

| Head, preference | A | B | C | D |
|---|---|---|---|---|
| u1, centroid | 80.1 / 85.6 | 74.5 / 83.3 | 72.2 / 81.4 | 69.8 / 81.4 |
| u1, U1 vertex | 68.1 / 77.1 | 54.1 / 72.5 | 53.7 / 71.5 | 59.4 / 76.3 |
| u2, centroid | 98.3 / 98.4 | 96.6 / 96.7 | 97.4 / 97.4 | 81.9 / 84.6 |
| u2, U2 vertex | 55.1 / 60.8 | 21.5 / 29.3 | 23.1 / 29.5 | 23.1 / 25.5 |

Whole head, both test sets:

| Head, preference | C | D |
|---|---|---|
| u1, centroid | 72.2/81.4 [69.0/79.5] | 68.5/81.4 [72.5/82.5] |
| u1, U1 vertex | 53.2/70.9 [51.5/71.0] | 58.0/74.7 [61.5/75.5] |
| u2, centroid | 94.9/93.3 [96.0/94.5] | 81.2/80.0 [78.5/79.5] |
| u2, U2 vertex | 23.1/25.0 [23.5/25.0] | 22.9/21.6 [17.5/20.5] |

After PCA (99.5 %, no labels), D: u1 65.7/80.6 at the centroid and 52.8/72.8 at U1; u2 79.4/83.0 and 19.1/20.7. The last one misses the 20 % limit by 0.7 point. Fresh critics still find the other modality's shared head in u1 and u2 at the centroid (AUC 0.91 for both in D), so nothing is "removed".

## Wanted factors

| Head, preference | B | C | D |
|---|---|---|---|
| deformation u1, centroid | 66.8/71.6 [69.0/75.5] | 65.5/73.5 [71.5/79.5] | 69.1/75.6 [71.5/77.0] |
| deformation u1, U1 | 69.7/77.5 [68.5/79.0] | 71.2/77.0 [71.0/82.5] | 72.6/77.3 [74.5/80.5] |
| texture u2, centroid | 40.7/41.5 [38.0/39.5] | 37.8/37.1 [35.0/35.0] | 39.2/38.6 [37.5/35.5] |
| texture u2, U2 | 43.4/42.6 [36.5/41.5] | 42.7/44.0 [40.5/43.0] | 47.5/46.5 [46.5/43.0] |

## Shared heads (strongest unwanted reading, held-out)

| Head, preference | B | C | D | D after PCA |
|---|---|---|---|---|
| r1 deformation, centroid | 47.4 / 59.5 | 47.3 / 53.8 | 49.8 / 60.3 | 20.0 / 30.4 |
| r1 deformation, R vertex | 33.3 / 42.2 | 34.0 / 44.2 | 33.8 / 42.2 | 16.7 / 18.2 |
| r2 texture, centroid | 34.4 / 36.2 | 31.8 / 34.0 | 35.3 / 35.4 | 17.0 / 22.1 |
| r2 texture, R vertex | 12.2 / 9.8 | 10.7 / 10.2 | 12.9 / 10.9 | 9.1 / 10.0 |

At the R vertex the encoder itself holds little texture (15.9/11.6 in h2, D), so r2 is clean there because of the encoder, not only because of the head.

## Steering in the encoder (own vertex minus centroid, new probes)

| Factor | B | C | D |
|---|---|---|---|
| deformation in h1 | +10.2/+2.7 [+7.0/+0.0] | +11.0/+4.9 [+7.0/+6.0] | +4.3/+2.6 [+3.5/+2.0] |
| texture in h2 | +2.2/+1.5 [+2.5/-2.0] | +6.1/+6.6 [+9.5/+3.0] | +7.1/+9.2 [+0.5/+12.0] |

- C is the first of the four in which **both unique factors steer the encoder** by the rule. The B to C differences are a few points on one seed, and the closely related s50_heads A, also with continuous conditioning and the original head weights, does not pass for texture (+2.8/+2.7). This is not an established effect.
- In D the deformation gain shrinks because the centroid improves (51.5 to 58.6, linear), while the U1 vertex stays the same (62.5 and 62.9).

## Conditioning variable (labels used for this check only)

The rule compares the weight on images of the same shape in C with that of the groups in B: 0.918 against 0.798 (M1) and 0.832 against 0.765 (M2), so better in both. On identical heads the answer is mixed: in C's own heads, groups would do better for M1 (0.986) and worse for M2 (0.765). A better reference did not give cleaner heads.

## What the penalty sees (corrected 2026-12-24)

The penalty on u2 is 0.017 in A and 0.002-0.003 in B, C and D **on average over the training preferences**. The centroid is not one of them. Logged at the centroid, it is 0.016 in C and 0.007 in D, against 0.002 and 0.001 at the U2 vertex, and about 0 with shuffled references (medians over the last 20 % of training; not logged for A and B). An earlier version of this section suggested that the penalty was nearly satisfied. That is not shown at the centroid: it is small there, but clearly above chance. Whether it responds to the remaining shape is tested by the [diagnostic](STEER_EXP50_DIAG_protocol_does_the_removal_penalty_see_the_shape_left_in_the_unique_heads.md).

## UR-FUNNY C

- **Question not testable here:** shared information in u is already almost nil in B (R2 at most 0.02 linear, 0 or below for the MLP), below or at the 0.02 needed for a comparison. C is the same: u1 0.014, u2 0.003 at the centroid.
- **Steering unchanged:** only L_R steers (gain +0.122; B +0.134; 2 seed SD 0.089). L_U1 +0.104 (needs 0.724) and L_U2 +0.003 (needs 0.054) do not.
- **Own objectives C/B:** 0.998 (R), 1.005 (U1), 1.031 (U2), within the 5 % limit. Humor, preference chosen on validation: 64.9 against 63.4; two standard errors are 3.1, so no difference can be claimed.
- No factor labels exist, so shape in the unique heads cannot be reported.

## Limits

One seed. MOSEI multitask C is still training. UR-FUNNY D and MOSEI D have not been launched.
