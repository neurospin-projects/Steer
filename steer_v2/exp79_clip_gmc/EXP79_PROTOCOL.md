# EXP79 protocol: CLIP and GMC as baselines on every dataset

Written before any score of these runs was computed. Requested on 2026-12-25: GMC and CLIP, three seeds, all datasets and tasks evaluated so far.

## Why
V1 called "SimCLR" on the real datasets what is in fact a cross-modal loss (`clip`). The current SimCLR trains each modality alone. The two are different baselines and both are reported, under their own names.

## Methods
| Name | Loss | Representation |
|---|---|---|
| CLIP (cross-modal) | symmetric InfoNCE between the two modalities, first view of each, temperature 0.1. This is L_R of STEER alone, plain encoders, no adapters (configuration `shared`) | encoders [h1, h2]; trained heads [r1, r2] |
| GMC | V1 formula (`pareto_ssl.losses.gmc_loss`): NT-Xent between each modality and the joint embedding, first view of each, temperature 0.1 | encoders [h1, h2]; trained joint head |

GMC, joint embedding: V1 form, one linear map of the concatenated encoder outputs to the width of one encoder, L2-normalised. On TriFeature: V1's fusion network, existing checkpoints of Exp30 (not retrained). Unlike the published GMC, the encoders of the joint embedding are those of the single modalities and there is no shared projection, as in V1.

## Pipelines
Data, augmentation, encoder, optimiser, schedule, epochs and batch of each pipeline are those of the SimCLR and STEER runs already reported there. Nothing is tuned.

| Dataset | CLIP | GMC |
|---|---|---|
| TriFeature | trained and scored, 3 seeds | trained, 3 seeds; scored here |
| MM-IMDb | trained, 3 seeds; matched formats scored here | trained and scored here |
| AV-MNIST | trained, 3 seeds; joined format scored here | trained and scored here |
| MOSEI, UR-FUNNY, own pipeline | trained and scored here (seed 42 repeated: must agree with the run of Exp53) | trained and scored here |
| MOSEI, UR-FUNNY, MOSI, MUsTARD, pipelines F (FactorCL) and C (CoMM) | trained and scored here | trained and scored here |

Seeds 42, 43, 44.

## Evaluation
Unchanged: probes, labelled subsets, budgets (5, 10, 25, 100 %), released probes, test sets, bootstrap and the words better, worse, level of Exp69 and Exp75. MOSEI: six emotions, sentiment, and sentiment without neutral samples. Heads that were never trained are not evaluated. A baseline chooses its representation by the selection score, never on test labels. All seeds are reported.

The strongest baseline of a row is recomputed with CLIP and GMC included: the comparison can only become harder for STEER.
