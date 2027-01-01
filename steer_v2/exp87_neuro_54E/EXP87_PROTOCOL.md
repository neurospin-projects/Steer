# Exp87 protocol: 54E on cortical folding x tractography with the STEER V1 protocol

Requested by the user on 2027-01-01 ("run the exp54e on the steer_neuro dataset exactly like we did for the steer v1 protocol", "when training use num_preferences=5"). Written before any training.

## Identical to V1 (steer_neuro, run family `last_stage_alpha0.25_club1.0_M5_ep20`)
- Left central sulcus region, UK Biobank, 36,937 paired subjects, 16 kept out. Same two frozen encoders, same views and augmentation.
- Adapters on the last stage and the final linear map (rank 15 %, alpha 4 for folding, 0.25 for tractography), heads 128 -> 64.
- 20 epochs, batch 16, 5 of the 15 preferences per update, annealed from the centroid. AdamW 1e-3, weight decay 0.01, no schedule, no clipping.
- Seeds 42, 43, 44, 45, 46. All are reported. The V1 files that keep the best 5 of 10 seeds are not used, for either method.
- Read-out "dim" (64 values), three external tasks with the V1 functions: prematurity (ABCD, AUC), cognition (HCP, r), Isomap (HCP, r), 60 split seeds, 1000 permutations at the selected preference.
- Preference: V1 consensus over the five seeds.

## Replaced by 54E
- Unique losses with negatives weighted by the other modality's reference, exclusive routing, encoder variance penalty with its usual calibration, no CLUB. Phases in the usual proportions: ordinary SimCLR for 3 epochs, ramp of 1, penalty from epoch 4 with a ramp of 1.
- The encoders are frozen in V1, so the objective changes only adapters and heads. gamma is calibrated, as always, on the gradient of the base weights, here those of the adapted layers; they are not updated.
- The penalty uses the encoder output divided by its norm, as always. The heads receive the output as in V1.

## Questions and comparisons
1. 54E against V1 with 5 preferences (same seeds) at each method's consensus preference, per task: mean and standard deviation over seeds, and the difference per seed. V1 with 4 preferences, GMC, CoMM, CLIP, FactorCL and the two frozen encoders are shown from the existing V1 files.
2. Steering: span over the 15 preferences, rank correlation between seeds, selected preference.
3. Training check: unique losses at the centroid (ordinary form, batches not yet used in the epoch), last epoch against the epoch before the penalty starts, limit +0.02 as on AV-MNIST. Reported, never used to drop a run.

Secondary: the preference chosen on four seeds and scored on the fifth; the four heads [r1, u1, r2, u2].

## Limits fixed in advance
- The V1 consensus is chosen on the scores that are reported. This is kept for the comparison with V1; the leave-one-seed-out score shows its effect.
- Prematurity has 33 positive subjects: differences below about 0.1 AUC are not resolved. Isomap labels come from the folding image. In V1 the frozen encoders alone were better than every trained model on each task (0.731, 0.148, 0.753).
- Batch 16 leaves 15 other subjects to estimate the two parts of the variance, against 127 in the other 54E runs. `check87.py` measures how much cross-modal structure the penalty can see at 16, 64 and 128. The batch is not changed: the request is the V1 protocol.
- Seeds measure training noise on fixed test subjects, not the uncertainty from the subjects.

## Seen before the launch (checks and existing V1 logs; no new score)
- `check87.py`, V1 seed 42: same heads as V1 (5e-5), exclusive routing, penalty gradient zero at the centroid. Share of variance predicted by the other modality: 0.037 (folding) and 0.041 (tractography) with 16 subjects, 0.043 and 0.039 with 128, about 0 with shuffled references. Batch 16 is enough for the penalty once the reference is trained.
- V1 with 5 preferences learns little shared structure: L_R falls from 2.78 to 2.50-2.70 in 20 epochs (chance 2.77), and the tractography loss ends at chance or above in three of five seeds. 54E uses the shared heads as its reference, and the penalty starts at epoch 4, when this reference is still weak. This belongs to the V1 setting and is not changed.

# Addition 1 (2027-01-01, during training, before any 54E score)
Validation of the evaluation on V1, seed 42, 5 preferences: stored embeddings reproduced (6e-5), 8 of 9 scores to five decimals, the ninth (prematurity at U tractography) 0.604 instead of 0.611; on the stored file it gives exactly 0.611.
- Cause: the tractography head of V1 is nearly constant in three of five seeds (variance of the normalised output 4e-4 to 2e-3, against 0.95 for folding). Noise of 2e-5 on this file moves the prematurity AUC between 0.55 and 0.65, because the probe standardises each value and the penalty strength of the classifier is chosen with 33 positives.
- Therefore, for 54E and V1 alike, and as secondary results: (a) variance and number of directions of each head at the three vertices; (b) every score at the consensus preference again with 20 draws of noise of 2e-5: median and range. The main comparison keeps the V1 scores as they are.

# Addition 2 (2027-01-01): Exp87b, a repaired training protocol
The user allowed changes of the protocol ("i think you have the right to change the protocol so it works better") and suggested adapters on top of the frozen encoders only. Written before the pilots. Seen at this point: no downstream score of any 54E model; training curves of the exact V1 protocol up to epoch 11; `diag87.py` (UK Biobank training subjects, no label).

Diagnosis
- Tractography: the common part of the output is 46 times larger than the differences between subjects (folding 0.5). Variance of the normalised output 0.0003. Heads alone, held-out subjects, batch 512: unique loss 5.15 as it is, 4.03 centred, 3.97 standardised (chance 5.54).
- Shared information: heads alone hardly find any (4.79 standardised, chance 4.85). Adapters in the last stage do: V1 seed 42 on HCP subjects, batch 16, 2.61 against 3.63 for mismatched pairs (chance 2.77); on ABCD 2.96 against 3.40, above chance but ordered.
- Exact protocol with 54E: after the start of the penalty the variance at R falls to 0.000 for both encoders, as on AV-MNIST.

Pilots: seed 41 (not reported), 20 epochs, 2,000 UK Biobank subjects kept out for validation, 5 preferences
| Name | Adapters | Encoder output before heads and penalty | Batch |
|---|---|---|---|
| exact | last stage | as in V1 | 16 |
| fixed | last stage | standardised, statistics of the frozen encoder | 16 |
| pref | last stage | standardised for each preference (batch in training, clean training subjects in evaluation) | 16 |
| pref64 | last stage | the same | 64 |
| top64 | on top of the frozen encoder only | the same | 64 |

Choice, on the held-out UK Biobank subjects only, at the last epoch: lowest mean of the six values loss / chance (L_R, L_U1, L_U2 with 128 subjects, each at the centroid and at its own vertex), among the variants whose L_U1 and L_U2 at the centroid do not rise by more than 0.02 from the epoch before the penalty starts; if none passes, the lowest mean, and this is said. No downstream score is computed for a pilot.
Then: the chosen variant, seeds 42 to 46, same evaluation as above. The runs of the exact protocol are finished, evaluated and reported in any case.
Limit: the chosen variant does not have the training protocol of V1. A difference with V1 or the baselines then mixes the protocol and the objective. Separating them needs a control without steering under the new protocol; to be decided with the user after the scores.

# Addition 3 (2027-01-01): result of the pilots and final runs (before these runs)
Seen at this point: the five pilots below and all downstream scores of 54E under the exact V1 protocol. No downstream score of a pilot.

Held-out UK Biobank subjects (2,000), seed 41, last epoch. Losses with 128 subjects (chance 4.85 for L_R, 5.54 for L_U).
| Pilot | Mean loss / chance | L_R centroid / R | L_U folding centroid / vertex | L_U tractography centroid / vertex | Variance at R, folding / tractography |
|---|---|---|---|---|---|
| exact | 0.556 | 4.73 / 4.61 | 0.56 / 0.62 | 3.53 / 3.13 | 0.000 / 0.000 |
| fixed | 0.503 | 4.50 / 4.58 | 0.52 / 0.56 | 2.67 / 2.58 | 0.000 / 0.001 |
| **pref** | **0.459** | 4.11 / 4.19 | 0.50 / 0.53 | 2.33 / 2.42 | 0.984 / 0.846 |
| pref64 | 0.470 | 4.28 / 4.32 | 0.37 / 0.39 | 2.50 / 2.55 | 0.994 / 0.736 |
| top64 | 0.652 | 4.77 / 4.83 | 0.58 / 0.53 | 4.85 / 4.75 | 0.997 / 0.875 |

- All five pass the check on the unique losses. The rule selects `pref`: last-stage adapters, output standardised for each preference, batch 16. pref64 is close (0.470), one seed: the order of these two is not established.
- Standardisation makes the variance at R high by construction. The evidence that information returns is the shared loss on held-out subjects, not this variance.
- Adapters on top only do not learn shared or tractography information.

Final runs: name 54Epref, seeds 42 to 46, all training subjects of V1 (nothing held out), otherwise the pilot. Same evaluation, same analysis; main comparison with V1 and with 54E under the exact protocol at each one's consensus preference, plus the mean over the 15 preferences (added after the exact-protocol results showed that the two can disagree). All seeds reported.
