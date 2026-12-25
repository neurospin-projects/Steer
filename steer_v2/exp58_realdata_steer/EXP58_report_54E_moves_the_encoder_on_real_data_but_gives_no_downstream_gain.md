# EXP58 report: 54E moves the encoder on real data but gives no downstream gain

**Status on 2026-12-25: final. UR-FUNNY and MOSEI multitask, seeds 42, 43, 44.**

## Result

- **UR-FUNNY: no gain, not confirmed.** 54E - P with 5 and 10 % labels: +0.1, -0.9, +0.1 points.
- **MOSEI: no gain, not confirmed. 54E is slightly worse than P in every seed:** -0.9, -0.7, -0.5 points, the three intervals below 0. Against A1: -0.7, -0.6, -0.4 (the last interval reaches 0).
- The encoder of 54E does change with the preference, strongly in places. The tasks do not benefit.
- The few-label gain seen on Trifeature (+3.8 to +4.8, Exp56) does not transfer to these two datasets with this set-up.

Balanced accuracy on the official test split (chance 50), strict budget: C, representation and preference are chosen by cross-validation inside the labelled rows. MOSEI: mean over seven tasks.

| model | UR-FUNNY 5+10 % (mean of 3 seeds ± SD) | UR-FUNNY 100 % | MOSEI 5+10 % (mean of 3 seeds ± SD) | MOSEI 100 % |
|---|---|---|---|---|
| length only | 51.2 | 52.4 | 51.7 | 53.7 |
| raw features | 59.0 | 61.9 | 60.9 | 66.0 |
| SimCLR (unimodal) | 61.0 ± 0.3 | 62.3 | 62.1 ± 0.2 | 65.9 |
| CoMM | 60.8 ± 0.5 | 62.5 | 61.7 ± 0.2 | 65.2 |
| FactorCL | 59.7 ± 0.8 | 62.7 | 61.7 ± 0.4 | 65.4 |
| P | 60.6 ± 0.1 | 63.2 | 61.0 ± 0.2 | 64.1 |
| A1 | 60.4 ± 0.7 | 62.8 | 60.9 ± 0.2 | 64.2 |
| 54E | 60.3 ± 0.7 | 62.8 | 60.4 ± 0.4 | 63.7 |

On MOSEI, P is also below unimodal SimCLR in every seed (-1.1, -1.2, -1.0), and with all labels no trained model beats the raw features (66.0).

## The nine questions

1. **Do different tasks choose different preferences? Not reliably.** The choice changes with the labelled subset. On UR-FUNNY no preference is chosen more than 5 times in 10. On MOSEI no task keeps one clear favourite over the three seeds. 54E chooses R more often than the others (86 of 210 choices, against 49 of 210 in A1), but across most tasks, so this is not a preference per task, and it brings no gain.
2. **Is a preference per task better than one for all? No.** On MOSEI one common choice is better in every seed: by 1.6, 0.8, 1.2 points in A1 and 0.8, 0.6, 1.0 in 54E. The common choice uses the labels of all seven tasks, so it is less noisy; this is not a pure test of preferences. Against the centroid alone, the choice per task brings +0.1 to +0.4 on UR-FUNNY (all intervals include 0); on MOSEI -0.7, -0.2, 0.0 in A1 and 0.0, -1.0, +0.3 in 54E.
3. **Is STEER better than the best plain representation? No.** See the result above.
4. **Does the penalty add to A1? No.** UR-FUNNY -0.3, 0.0, +0.1; MOSEI -0.7, -0.6, -0.4.
5. **Is the gain larger with few labels? No stable pattern.** At 1 % on UR-FUNNY, 54E - P is +1.7, +2.8, -2.0: the sign changes with the seed. MOSEI at 1 %: -0.2, -0.3, +0.1. Against A1 at 1 % on MOSEI it is +0.6, +0.8, +0.5: small, below the 1-point rule, and absent against P.
6. **Against FactorCL and CoMM: no advantage.** UR-FUNNY: +1.6, -1.0, +1.2 against FactorCL and -0.3, -1.6, +0.4 against CoMM. MOSEI: -2.2, -1.1, -0.8 against FactorCL and -1.5, -1.6, -0.9 against CoMM.
7. **Against the Exp53 specialists (seed 42): never better than text.** 54E - text: -0.2 on UR-FUNNY, -2.3 on MOSEI. It is far above vision (+6.5 and +5.7), because text carries most of the label information.
8. **After controlling length, speaker and video:** length alone gives 51 to 54, so it does not explain the scores. Pretraining used equal-length batches, and MOSEI intervals resample whole videos. **Speaker was not controlled downstream.** As there is no gain, there is no gain to explain away.
9. **Useful information, or only movement?** On UR-FUNNY only movement. On MOSEI the preference does change the scores of 54E, reproducibly, but it only lowers them: no preference beats the centroid of P. See the next two sections.

## Span between preferences (exploratory, added after the results)

Score of the best vertex minus the worst, for a fixed representation, 5 and 10 % labels, mean over tasks. "Reproducible": best and worst are chosen on two seeds and measured on the third, so noise gives about 0.

| dataset | model | raw span, six representations | reproducible span |
|---|---|---|---|
| UR-FUNNY | A1 | 0.3 to 1.0 | -0.4 to +0.9 |
| UR-FUNNY | 54E | 0.3 to 1.0 | -0.7 to +0.9 |
| MOSEI | A1 | 0.5 to 1.0 | 0.0 to +0.8 |
| MOSEI | 54E | 2.5 to 3.6 | **+1.9 to +3.6** |

- On MOSEI the span comes mostly from one bad side: each modality is worst at its own unique vertex (text encoder: 62.8 at R, 62.6 at U1, 60.4 at U2; vision encoder: 56.8, 54.0, 56.1). This holds for almost every task, so the tasks do not disagree about the preference.
- Reading, not proven: at its own unique vertex the penalty suppresses what the modalities share, and on MOSEI that part helps the emotions.

## Would a better choice of the preference help? (exploratory)

Representation and preference chosen on the test scores of the two other seeds, scored on the third. This is a diagnostic, not a usable procedure. MOSEI, 5 and 10 % labels: P 63.4, A1 63.2, 54E at the centroid 63.1, 54E with four preferences 63.3. UR-FUNNY: 61.1, 60.8, 61.1, 60.8. **So the choice is not what blocks STEER.** Selection noise costs every model about 2 to 3 points on MOSEI.

Joining the two modalities does not change the order either: with 5 and 10 % labels P 61.5, A1 61.3, 54E 59.9 on MOSEI; 60.8, 60.7, 60.5 on UR-FUNNY.

Tables: [span UR-FUNNY](tables/span_humor.md), [span MOSEI](tables/span_mosei_multitask.md), [choice UR-FUNNY](tables/ceiling_humor.md), [choice MOSEI](tables/ceiling_mosei_multitask.md).

## Movement of the encoder

CKA with the representation at the centroid (1 = unchanged):

| dataset | model | vision: R / U1 / U2 | text: R / U1 / U2 |
|---|---|---|---|
| UR-FUNNY, seeds 42, 43, 44 | A1 | .99-1.00 everywhere | .96-.97 / .99 / .99 |
| UR-FUNNY, seeds 42, 43, 44 | 54E | .40-.60 / .88-.98 / .91-.98 | .22-.37 / .94-.97 / .97-.98 |
| MOSEI, seeds 42, 43, 44 | A1 | .96-.97 / .93-.94 / .96 | .96-.98 / .99 / .98 |
| MOSEI, seeds 42, 43, 44 | 54E | .49-.56 / .29-.47 / .63-.77 | .80-.87 / .95-.97 / .07-.14 |

**On MOSEI, 54E nearly collapses at R in the three seeds:** effective rank 5 to 6 (vision) and 3 to 4 (text), against 32 to 34 and 22 to 29 at the centroid. The same happened on Trifeature (one direction, Exp57). On UR-FUNNY the rank stays at 22 to 23. The health check looks only at the centroid, so it passes.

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
- Inputs standardised. Adapter size relative to the base weights: 54E at R .30 to .48 (UR-FUNNY), .23 to .27 in vision and .51 to .69 in text (MOSEI); A1 at R .12 to .21 (UR-FUNNY), .09 and .21 to .23 (MOSEI).

## Limits

- The rule for seeds 43 and 44 was fixed after seed 42 was known on UR-FUNNY, and before any A1 or 54E result on MOSEI. Comparisons with the Exp53 models (question 7) exist only for seed 42.
- UR-FUNNY: no talk identifier in the released file, so its intervals may be too narrow.
- The baselines run on our repaired data and encoders; they do not reproduce published numbers.
- These results compare downstream scores. They say nothing about disentanglement.

Tables: [seeds UR-FUNNY](tables/seeds_humor.md), [seeds MOSEI](tables/seeds_mosei_multitask.md), [movement UR-FUNNY](tables/movement_humor.md), [movement MOSEI](tables/movement_mosei_multitask.md), [complements UR-FUNNY](tables/extra_humor.md), [complements MOSEI](tables/extra_mosei_multitask.md). [Protocol](EXP58_PROTOCOL.md).
