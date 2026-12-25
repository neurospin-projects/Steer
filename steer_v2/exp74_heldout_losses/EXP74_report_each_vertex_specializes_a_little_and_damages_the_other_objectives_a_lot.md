# EXP74: does a preference specialize the encoder, or only suppress information?

2026-12-25. Existing checkpoints, no training. The protocol was written before any value. AV-MNIST is not included yet.

**Question.** When we go from the centroid to a vertex, does the vertex's own contrastive loss improve on held-out pairs (specialization), or do the other two only get worse (suppression)?

## Answer: both, in very unequal amounts
| Over 12 sources x 3 vertices | 54E | A1 (no penalty) |
|---|---|---|
| Own loss improves on held-out pairs, three seeds | **31 of 36** | 30 of 36 |
| ... and the other two get worse, three seeds | 28 | 26 |
| Improves on training pairs only | 5 | 6 |
| Suppression without any specialization | 0 | 0 |
| Median own gain (nats) | 0.17 | 0.03 |
| Median damage to the other two (nats) | 0.47 | 0.20 |

The pure suppression hypothesis is therefore **not correct**: each vertex usually improves its objective. The exchange is unfavourable, however.

| Held-out, mean of three seeds | Own gain R, U1, U2 | Damage R, U1, U2 |
|---|---|---|
| TriFeature, 54E | +0.18, +0.20, +0.19 | +3.04, +1.41, +1.47 |
| TriFeature, A1 | +0.06, +0.00, +0.02 | +0.11, +0.05, +0.05 |
| MM-IMDb, 54E | -0.15, -0.00, +0.02 | +0.07, +0.13, +0.03 |
| MOSEI, own pipeline, 54E | -0.27, +0.04, +0.03 | +0.66, -0.16, +0.09 |
| MOSEI, CoMM pipeline, 54E | +0.38, +0.00, +0.13 | +3.06, +0.84, +1.31 |
| UR-FUNNY, own pipeline, 54E | +0.06, +0.00, +0.02 | +0.30, +0.01, +0.01 |
| UR-FUNNY, CoMM pipeline, 54E | +0.10, +0.12, +0.13 | +2.43, +0.86, +0.94 |

![gain and damage](figures/EXP74_own_gain_and_damage.png)

## Three further facts
1. **On TriFeature the 54E gain at U1 and U2 is a recovery, not a progress over P.** The centroid of 54E is worse than P (-0.20 and -0.14 nats), and the vertices stay below P (-0.09 and -0.06, three seeds each). Only the R vertex is better than P (+0.09). Yet deformation and texture are read better there: the benefit comes from what is removed around them, not from a better contrastive objective.
2. **The penalty makes most of the damage.** On TriFeature the damage is 27 to 31 times larger with 54E than with A1. The own gain also grows with it, from almost 0 to about 0.2.
3. **The R vertex overfits on MM-IMDb and on MOSEI in our own pipeline**: it improves on training pairs (+0.17 and +0.37) and worsens on held-out pairs. In the latter, held-out L_R (5.64) is above chance (4.85). The shared objective does not generalize there, so an "R preference" has little meaning in that pipeline.

## Does a lower loss mean a better task?
Rank correlation over the 16 preferences between a low loss and the task score, all labels, 54E:

| Task | L_R | L_U1 | L_U2 |
|---|---|---|---|
| TriFeature shape | **+0.88** | -0.47 | -0.61 |
| TriFeature deformation | -0.46 | **+0.90** | -0.09 |
| TriFeature texture | -0.73 | +0.21 | **+0.93** |
| MOSEI happiness, own pipeline | +0.78 | +0.89 | +0.05 |
| MOSEI happiness, CoMM pipeline | -0.31 | +0.52 | +0.64 |
| UR-FUNNY, CoMM pipeline | -0.32 | +0.22 | +0.74 |

On TriFeature each factor follows its own objective. On real data the relation changes from one pipeline to another. Full tables: [gain and damage](tables/EXP74_table_own_gain_and_damage.md), [link with the tasks](tables/EXP74_table_link_with_downstream.md).

## Limits
- A contrastive loss is not a measure of information: a lower loss does not prove task information or disentanglement, and a higher one does not prove that the encoder lost it.
- The losses are read through the heads. With exclusive routing a head receives little training at the vertices of the other objectives, so part of the damage may be in the heads. The four heads are the representation we use, so it matters, but it is not purely an encoder effect.
- Losses have different scales; gain and damage in nats compare only roughly.
- Sixteen preferences are not independent points; the correlations are descriptive.

## What it suggests, without deciding
The missing part is not steering but **improvement of the own objective without losing the others**. If an architecture is changed later, the success criterion can be written now: own gain above P on held-out pairs, with the damage of A1 rather than that of 54E.
