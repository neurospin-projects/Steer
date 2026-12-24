# EXP58 protocol: STEER on UR-FUNNY and MOSEI multitask with the repaired pipeline

Written on 2026-12-24, before any Exp58 training. **These runs are launched before Exp53 has shown that the shared objective learns content. A negative result can therefore come from acquisition, not from steering.** Exp53 will tell which.

## Three matched runs per dataset, seed 42

| run | encoders | objective |
|---|---|---|
| P | no adapters | (L_R + L_U1 + L_U2)/3 |
| A1 | R and U adapters, same learning rate as the base | the same losses, 15 preferences per update (PaLoRA schedule), exclusive routing |
| 54E | as A1 | A1 + the Exp54 penalty on each encoder output: gamma_i [l_R W/(V + eps) + l_Ui B/(V + eps)] |

- Same starting tensors, batches, views, optimiser, updates. 54E equals A1 until the penalty starts.
- Data and encoder: those of Exp53. Sampling: CONTROLLED, chosen because this experiment must not offer the length shortcut.
- The reference of the conditional losses and of the penalty is the model's own detached shared head of the other modality at the centroid, in the three runs alike. No external reference.
- Schedule, in fractions of the epochs, as in the earlier real-data runs: ordinary SimCLR for 15 %, conditional ramp 5 %, penalty from 20 %, its own ramp 5 %.
- The variance formula, the kernel, the 8 neighbours and the calibration of gamma are those of Exp54.
- Difference from Trifeature: no mining of positives, and gradient clipping at 1, as in all earlier real-data runs.

## Baselines

FactorCL and CoMM first, then CLIP (the Exp53 `shared_controlled` run is exactly this objective, so it is reused) and unimodal SimCLR. All on the repaired data, with their own objectives. They are not reproductions of the published protocols.

## Downstream evaluation

Humor; the seven MOSEI labels separately. Linear probe with balanced class weights. Main metric: balanced accuracy; also accuracy, macro-F1, AUROC. 1, 5, 10, 25, 100 % of the labels, five nested subsets of whole videos.

**Primary endpoint**, strict budget (5-fold cross-validation inside the labelled training rows chooses C, the single encoder or head, and the preference): balanced accuracy on the official test split, mean of 5 % and 10 % labels; for MOSEI the mean over the seven tasks. 54E vs P and 54E vs A1. Candidates as in Exp56: P 6 representations; A1 and 54E the same 6 at the centroid and the three vertices.

An advantage is **present** if it is at least 1 point and its 95 % paired bootstrap interval (videos resampled on MOSEI) excludes 0. One seed: a present advantage is a candidate for replication, not a confirmation.

Questions, answered in this order: do different tasks choose different preferences; does a preference per task beat one global preference; does 54E beat the best single representation of P; does the penalty add to A1; is the gain larger with few labels; position against FactorCL, CoMM and the specialists; does anything remain once length, speaker and video are controlled.

Movement of a representation with the preference is reported, but it does not count as useful information by itself.

## Addition on 2026-12-24: seeds 43 and 44

Requested by the user. For UR-FUNNY written after the results of seed 42 were known (no advantage present), before any result of seeds 43 and 44 was read. For MOSEI written before any A1 or 54E result.

- Launch condition: runs finished, finite losses, no collapsed encoder at the centroid, complete evaluation (`health58.py`). It does not depend on which model is better.
- Per comparison (54E - P, 54E - A1), as in Exp56: present in both 43 and 44 = confirmed; in one = not settled; in none = not confirmed. The result of seed 42 is always shown beside it.
- The mean over the three seeds and the SD between seeds are shown, without a verdict. Baselines: same seeds, same rule for the comparisons with FactorCL and CoMM (secondary).
