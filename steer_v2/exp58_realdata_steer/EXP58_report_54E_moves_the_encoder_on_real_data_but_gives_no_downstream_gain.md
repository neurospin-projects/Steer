# EXP58 report: 54E moves the encoder on real data but gives no downstream gain

**Status on 2026-12-25: UR-FUNNY final (seeds 42, 43, 44). MOSEI multitask provisional (seed 42; seeds 43 and 44 are training).**

## Result

- **UR-FUNNY: no gain, not confirmed.** 54E - P with 5 and 10 % labels: +0.1, -0.9, +0.1 points.
- **MOSEI, seed 42: 54E is slightly worse** than P (-0.9, interval -1.3 to -0.4) and than A1 (-0.7, interval -1.1 to -0.3).
- The encoder of 54E does change with the preference, strongly in places. The tasks do not benefit.
- The few-label gain seen on Trifeature (+3.8 to +4.8, Exp56) does not transfer to these two datasets with this set-up.

Balanced accuracy on the official test split (chance 50), strict budget: C, representation and preference are chosen by cross-validation inside the labelled rows. MOSEI: mean over seven tasks.

| model | UR-FUNNY 5+10 % (mean of 3 seeds ± SD) | UR-FUNNY 100 % | MOSEI 5+10 % (seed 42) | MOSEI 100 % |
|---|---|---|---|---|
| length only | 51.2 | 52.4 | 51.7 | 53.7 |
| raw features | 59.0 | 61.9 | 60.9 | 66.0 |
| SimCLR (unimodal) | 61.0 ± 0.3 | 62.3 | 62.0 | 65.9 |
| CoMM | 60.8 ± 0.5 | 62.5 | 61.5 | 65.7 |
| FactorCL | 59.7 ± 0.8 | 62.7 | 62.2 | 65.9 |
| P | 60.6 ± 0.1 | 63.2 | 60.9 | 64.1 |
| A1 | 60.4 ± 0.7 | 62.8 | 60.8 | 64.5 |
| 54E | 60.3 ± 0.7 | 62.8 | 60.0 | 63.0 |

## The nine questions

1. **Do different tasks choose different preferences? Not reliably.** The choice changes with the labelled subset. On UR-FUNNY no preference is chosen more than 5 times in 10. On MOSEI the clearest case is anger with 54E (R in 7 of 10), one seed.
2. **Is a preference per task better than one for all? No.** On MOSEI one common choice is better: by 1.6 points in A1 and 0.8 in 54E. The common choice uses the labels of all seven tasks, so it is less noisy; this is not a pure test of preferences. Against the centroid alone, the choice per task brings +0.2 to +0.4 on UR-FUNNY (all intervals include 0), and -0.7 (A1) and 0.0 (54E) on MOSEI.
3. **Is STEER better than the best plain representation? No.** See the result above.
4. **Does the penalty add to A1? No.** UR-FUNNY -0.3, 0.0, +0.1; MOSEI -0.7.
5. **Is the gain larger with few labels? No stable pattern.** At 1 % on UR-FUNNY, 54E - P is +1.7, +2.8, -2.0: the sign changes with the seed. MOSEI at 1 %: -0.2.
6. **Against FactorCL and CoMM: no advantage.** UR-FUNNY: +1.6, -1.0, +1.2 against FactorCL and -0.3, -1.6, +0.4 against CoMM. MOSEI: -2.2 and -1.5.
7. **Against the Exp53 specialists (seed 42): never better than text.** 54E - text: -0.2 on UR-FUNNY, -2.3 on MOSEI. It is far above vision (+6.5 and +5.7), because text carries most of the label information.
8. **After controlling length, speaker and video:** length alone gives 51 to 54, so it does not explain the scores. Pretraining used equal-length batches, and MOSEI intervals resample whole videos. **Speaker was not controlled downstream.** As there is no gain, there is no gain to explain away.
9. **Useful information, or only movement? Only movement.** See below.

## Movement of the encoder

CKA with the representation at the centroid (1 = unchanged):

| dataset | model | vision: R / U1 / U2 | text: R / U1 / U2 |
|---|---|---|---|
| UR-FUNNY, seeds 42, 43, 44 | A1 | .99-1.00 everywhere | .96-.97 / .99 / .99 |
| UR-FUNNY, seeds 42, 43, 44 | 54E | .40-.60 / .88-.98 / .91-.98 | .22-.37 / .94-.97 / .97-.98 |
| MOSEI, seed 42 | A1 | .96 / .93 / .96 | .96 / .99 / .98 |
| MOSEI, seed 42 | 54E | .56 / .29 / .77 | .81 / .96 / .07 |

**On MOSEI, 54E nearly collapses at R:** effective rank 5 (vision) and 3 (text), against 32 and 22 at the centroid. The same happened on Trifeature (one direction, Exp57). On UR-FUNNY the rank stays at 22 to 23. The health check looks only at the centroid, so it passes.

## Why no gain: what is measured and what is not

Measured in Exp53 (seed 42): the two modalities of UR-FUNNY share almost nothing, those of MOSEI share mostly the speaker or topic; the three objectives hardly compete; text dominates. Little is left for a preference to trade off. **That this causes the absence of gain is a hypothesis.** Exp58 does not test it: these runs were launched before acquisition was validated, as the protocol says.

## Conditions of training

| | P | A1 | 54E | CoMM | FactorCL | SimCLR |
|---|---|---|---|---|---|---|
| trainable parameters, UR-FUNNY (M) | 1.77 | 2.11 | 2.11 | 2.19 | 3.70 | 1.76 |
| trainable parameters, MOSEI (M) | 1.76 | 2.09 | 2.09 | 2.18 | 3.68 | 1.75 |
| minutes on one H100, UR-FUNNY | 4 | 22 | 30 | 4 | 4 | 2 |
| minutes on one H100, MOSEI | 19 | 164 | 210 | 17 | 17 | 7 |

- Updates: 100 epochs × 59 (UR-FUNNY), 200 × 126 (MOSEI), batch 128, the same for all. A1 and 54E use 15 preferences per update, hence 5 to 11 times the time of P.
- Encoder output 40 dimensions, heads 64. **Not matched:** CoMM and FactorCL are read with a representation that joins both modalities (FactorCL 400 dimensions); P, A1 and 54E with a single encoder or head.
- Search budget: P chooses among 6 representations, A1 and 54E among 24 (6 × 4 preferences), each with the same values of C. More candidates cost more selection noise with few labels. No hyperparameter was tuned on Exp58 results.
- Gradient clipping at 1 acts on 100 % of the logged updates of A1 and 54E, so the raw size of the losses has little effect on the step.
- Inputs standardised. Adapter size relative to the base weights: 54E at R .30 to .48 (UR-FUNNY), .24 and .56 (MOSEI); A1 at R .12 to .21 and .09 and .22.

## Limits

- MOSEI is one seed. The rule for seeds 43 and 44 was fixed before any A1 or 54E result on MOSEI.
- UR-FUNNY: no talk identifier in the released file, so its intervals may be too narrow.
- The baselines run on our repaired data and encoders; they do not reproduce published numbers.
- These results compare downstream scores. They say nothing about disentanglement.

Tables: [seeds UR-FUNNY](tables/seeds_humor.md), [seeds MOSEI](tables/seeds_mosei_multitask.md), [movement UR-FUNNY](tables/movement_humor.md), [movement MOSEI](tables/movement_mosei_multitask.md), [complements UR-FUNNY](tables/extra_humor.md), [complements MOSEI](tables/extra_mosei_multitask.md). [Protocol](EXP58_PROTOCOL.md).
