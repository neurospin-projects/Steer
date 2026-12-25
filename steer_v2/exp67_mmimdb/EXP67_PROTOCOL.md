# EXP67 protocol: MM-IMDb with CoMM's pipeline and regional preference selection

2026-12-25. Written before any MM-IMDb test score was computed. The screening (tables/screening.md) read train and validation only.

## Question
Can one pretrained 54E model give competitive representations such that different genres benefit from different preferences, and can these be chosen reliably with limited labels?

## Configuration against CoMM (commit f1fc87f, README command)
| Item | Released CoMM | CoMM run | STEER, SimCLR, specialists | FactorCL (extension) |
|---|---|---|---|---|
| Split | split.json, 15552 / 2608 / 7799, 23 genres | same | same | same |
| Images | original posters; RandomResizedCrop 224 (0.08, 1), jitter 0.8, grey 0.2, blur 0.5, flip, ImageNet normalisation | same code | same code | same code |
| Text | one plot drawn per film, the same in both views; 15 % of word pieces masked per view inside the encoder; DistilBERT dropout active | same code | same code | same code |
| Backbones | frozen timm vit_base_patch32_clip_224.openai (GELU), frozen clip-ViT-B-32-multilingual-v1; token outputs | same, pinned weights | same | same |
| Trainable | one block (class token, 8 heads, 768) on the tokens of both modalities; projection 512-512-256: 7.88 M | same | the same block once per modality, output L2-normalised; four heads 768-768-128: P 16.94 M, A1 and 54E 17.16 M (adapters rank 4, scale 2, on the six linear maps of the block) | the same block once per modality; released heads and critics |
| Padding mask | ignored in training, used at evaluation | same | used in both | used in both |
| Loss | CoMM, temperature 0.1 | same | STEER objectives, temperature 0.1 | FactorCL-SSL as released |
| Optimiser | AdamW 1e-4, 0.01 on matrices; warm-up 10 epochs from 1e-6, cosine to 1e-6; batch 64; 100 epochs; no clipping | same | same, adapters at 1x | Adam 1e-4 constant, as released by FactorCL |
| Checkpoint | best TEST macro-F1 over epochs | all epochs kept | last epoch | last epoch |

Deviations of the CoMM run: torch 2.6, timm 1.0.24, transformers 4.44, sentence-transformers 3.0 (released: 2.1, 0.9.7, 4.24, 2.2.2); one GPU; 22 loader workers; probe computed after training; one fixed plot per film at evaluation, the same for every method; stored evaluation tokens in half precision.
The README table says "after 70 epochs"; its command trains 100 with the schedule; the notebook trains 70 without a schedule. Epochs 70 and 100 are both reported.
Methodology of 54E: unchanged (15 preferences per update, exclusive routing, first 15 % of training without conditioning, 5 % ramp, then the encoder penalty with its calibration). Specialists: R = L_R alone; U1, U2 conditional on the frozen R specialist of the same seed.

## Track A, official
Features: CoMM's fused output; ours: joined encoders (primary) and the four heads joined. Released probe: scikit-learn logistic regression per genre, C in 1e-6 ... 1e6 by validation macro-F1, refit on train + validation, threshold 0.5. Weighted-F1 and macro-F1. For CoMM: epoch 70, epoch 100, best on test (released rule), best on validation (strict), checkpoints every 5 epochs.

## Track B, one task per genre
- 16 preferences (step 0.25 and the centroid), an independent linear probe for each. Main metric: average precision (AP). Also AUROC, and F1 with a threshold from validation scores.
- Representations: h1 (poster), h2 (plot), joined encoders, shared heads, unique heads, all heads. **Steering analysis: joined encoders, fixed.** P, SimCLR, CoMM, FactorCL, raw features may choose their best representation on validation, per genre.
- Budgets 5, 10, 25 % (three nested random subsets, the same for all) and 100 %. Below 100 %, C, threshold, representation and preference come from 5-fold cross-validation inside the labelled films; at 100 % from the validation split. A genre is scored at a budget only with at least 20 labelled positives in every subset.

## Choice of the preference
V1 consensus unchanged. Regional consensus (regional67.py, frozen today): near-optimal set = regret at most tau, tau = the V1 tolerance; support = seeds with a near-optimal preference within one grid step (distance 0.25); among the most supported points smallest worst regret, then mean regret (both up to 0.25 tau), then closest on average to the near-optimal sets. No consensus is declared, and the centroid is used, if two thirds of the seeds are flat (at least 75 % of the grid near-optimal) or if the point itself is not near-optimal in two thirds of the seeds or loses more than 2 tau in one. Secondary tolerance: one standard error of the paired difference to the best preference (bootstrap over validation films).
Development on data already examined (TriFeature, MOSEI, UR-FUNNY): the regional rule does not score higher than V1 there (deformation +1.0 against +2.2 over the centroid, texture +4.6 against +4.7). Its use is to describe agreement and to abstain. It was not tuned further.
Every gain is computed leaving one seed out: the preference comes from the two other seeds.

## Criteria (over the genres eligible at the budget; 100 % and the mean of 5 and 10 % separately)
1. Competitive: mean AP of 54E with the selected preference not more than 1 point below CoMM, and official macro-F1 not more than 1 point below our strict CoMM run.
2. Span: signed span on the left-out seed at least 1 point on average, positive in the three seeds, larger than in A1. The part above the centroid is reported separately and must itself be at least 1 point to speak of useful specialisation.
3. Different tasks, different preferences: AP with a genre's own preference minus the mean with the preferences of the other genres at least 1 point, positive in the three seeds.
4. Stability: mean rank correlation between seeds above 0.5, and a regional consensus declared for at least half of the genres.
Seeds 42, 43, 44 are launched whatever seed 42 gives.
