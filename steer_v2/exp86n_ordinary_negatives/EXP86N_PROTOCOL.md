# Exp86-N protocol: ordinary or conditional negatives, with and without the variance penalty

Requested by the user on 2027-01-01; committed before any training. The user's message calls it Exp86. In this repository Exp86 is already the AV-MNIST penalty study, so this one is **Exp86-N**. The message refers to an earlier protocol that was not available here; the design below follows the message itself.

Question: are the conditional negatives of the unique losses necessary, redundant, or in conflict with the variance penalty?

| Model | Conditional negatives | Variance penalty | Runs |
|---|---|---|---|
| A1-standard | no | no | new |
| A1 | yes | no | existing |
| 54E-standard | no | yes | new |
| 54E | yes | yes | existing |

TriFeature, MM-IMDb, AV-MNIST; seeds 42, 43, 44; 15 preferences per update: 18 new trainings.

## The one change
In L_U1 and L_U2 each negative has weight 1 in place of (1 - rho) + rho w_ab, where w_ab is the kernel on the reference of the other modality. This holds for the whole training; until the end of the acquisition warm-up (15 % of the epochs) the two are identical by construction.
Unchanged: positive pairs, the mined positives of TriFeature with their ramp (for M1), the exclusion of an image and of its partner from the negatives, the references, the neighbour graph, bandwidths and form of the penalty, its start, routing, schedules, optimiser, data, seeds.
The calibration rule of gamma is unchanged, but it measures the acquisition gradients of the losses really used, so gamma may take other values. They are reported.

## Evaluation
The frozen evaluations of the original runs (Exp55/67/69/72/74/75/78), 16 preferences, primary output [r1, r2, u1, u2]. Held-out losses in both versions (weighted and ordinary negatives) for all four models, never compared with training logs.
Choice of the preference on validation: consensus of V1, regional consensus, individual seeds. TriFeature: 200-image test and 3,000 held-out images, and shape in u1 and u2 (linear and MLP).

## Analysis, fixed now
For each dataset, task and label budget, per seed: negatives effect without penalty = A1 - A1-standard; with penalty = 54E - 54E-standard; penalty effect = 54E - A1 and 54E-standard - A1-standard; interaction = (54E - 54E-standard) - (A1 - A1-standard). Each one at the consensus preference, at the centroid, and as mean over the 16 preferences. The same contrasts for the span of each task, for the seed-to-seed rank correlation and, on TriFeature, for shape in the unique heads.
- **Necessary**: removing them lowers the result in all three seeds, with and without the penalty.
- **Redundant**: no effect consistent over seeds with the penalty present, while there is one without it, or no consistent effect at all.
- **Interference**: removing them improves the penalised model in all three seeds.
- Anything else is reported as mixed. Three seeds: "consistent" = same sign in three seeds; "supported" = the 95 % t interval also excludes zero. Results are given per dataset; no pooled verdict when datasets disagree.

Cost, from the measured times of the original runs: AV-MNIST 1.7 h (A1) and 2.2 h (54E), MM-IMDb 2.3 and 2.8 h, TriFeature 2.6 h for both: about 35 GPU-hours.
