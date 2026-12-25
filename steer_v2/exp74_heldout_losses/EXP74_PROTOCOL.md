# EXP74: does a preference improve its own objective, or does it only damage the others?

2026-12-25. Written before any value was computed. Existing checkpoints only, no training. Models: 54E, A1 (same without the removal penalty), P (no steering). Seeds 42, 43, 44. Final weights, dropout off.

## Measure
On pairs never used for training (test split; TriFeature: the 3,000 held-out pairs) and, for comparison, on training pairs, with the augmentations and batch size of the training pipeline:
- L_R, L_U1, L_U2 are computed **at all 16 preferences for all three objectives**, also where the training weight of an objective is zero.
- Same batches, views and negatives for all preferences of a model. The negative weights of L_U1 and L_U2 come from the model's own shared head at the centroid, as in training.
- A second version uses ordinary SimCLR for L_U1 and L_U2 (no weights). Only this version and L_R are comparable between models.
- TriFeature: L_U1 without the mined partner term, because held-out pairs have no mined partners.

## Quantities, in nats, positive = as named
- **own gain(q)** = L_q(centroid) - L_q(vertex q). Specialization needs this above 0.
- **other loss(q)** = mean over the two other objectives of L(vertex q) - L(centroid). Suppression or neglect.
- **own gain against P** = L_q(P) - L_q(vertex q), unweighted version.
- Rank correlation over the 16 preferences between the weight of q and -L_q.
- **54E minus A1** of the two first quantities separates the penalty from the simple fact that an objective with weight zero is not trained at a vertex.
- Link with downstream: rank correlation over the 16 preferences between -L_q and the test score of each task (four heads, 100 % of the labels).

## Reading, fixed now
| Pattern, in the three seeds | Reading |
|---|---|
| own gain above 0 | the preference specializes on held-out data |
| own gain not above 0, other loss above 0 | suppression without specialization |
| both above 0 | both; the ratio is reported |
| own gain above 0 on training pairs only | specialization does not generalize |

Intervals: resampling of batches. A lower contrastive loss is not evidence of more task information or of disentanglement.
