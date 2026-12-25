# EXP73: audit of the first neuroimaging experiments and plan for STEER V2

2026-12-25. Audit and plan only. **Nothing is launched.** The numbers marked (new) were computed today on existing frozen embeddings, without any training; only aggregated values are given.

## Recommendation
**Predict sex and age of UK Biobank subjects from cortical folding (modality 1) and tractography (modality 2) of the central sulcus region.** Both are established benchmarks, both modalities carry different parts of the information, and thousands of unseen subjects are available for the test. The three tasks used until now cannot decide any of our three criteria.

## What exists
- Two frozen 3D encoders: Champollion (folding, 256 values) and ALMA (tractography, 128 values on the right side, 512 on the left), with R and U adapters and four heads. 36,937 paired UK Biobank subjects for training. Code runs on Jean Zay. Checkpoints of the first STEER version: 5 to 10 seeds.
- Baselines with the same encoders and adapters: GMC, CoMM, CLIP, FactorCL.

First-version results, 5 seeds:

| Method | Prematurity (AUC) | Cognition (r) | Folding shape, Isomap (r) |
|---|---|---|---|
| STEER, first version | 0.679 ± 0.050 | 0.093 ± 0.015 | 0.710 ± 0.003 |
| GMC | 0.698 ± 0.030 | 0.054 ± 0.005 | 0.719 ± 0.004 |
| CoMM | 0.686 ± 0.013 | 0.057 ± 0.003 | 0.713 ± 0.006 |
| CLIP | 0.614 ± 0.012 | 0.034 ± 0.003 | 0.445 ± 0.020 |
| Folding encoder alone, frozen | 0.731 | -0.024 | 0.753 |
| Tractography encoder alone, frozen | 0.582 | 0.148 | 0.264 |

## Problems found
1. **The preference was chosen on the scores that are reported** (same cross-validation). This does not satisfy "selected on validation data". A separate validation and test version exists, but it cannot work for prematurity.
2. **The frozen encoders alone are better than every trained method** on all three tasks: folding on prematurity and Isomap, tractography on cognition. They must be in the main table.
3. **Prematurity has 33 positive subjects.** Differences below about 0.1 AUC cannot be resolved. Larger definitions do not help (new): birth before 37 weeks, 581 positives, AUC 0.58; gestational age, 807 subjects, r 0.02.
4. **Cognition**: 730 subjects, r below 0.15.
5. **Isomap** labels are computed from the folding image itself. The task can only favour modality 1.
6. Handedness is at chance (AUC 0.51-0.53).
7. The baselines had other weight decay and gradient clipping than STEER, and batches of 16 give only 15 negatives.
8. The tractography adapters collapsed to rank one or two in most settings.

## Which target has enough signal (new)
Ridge regression on frozen embeddings.

| Target | Subjects (test) | Folding | Tractography | Both |
|---|---|---|---|---|
| **Sex, UK Biobank** (AUC) | 36,928 (7,000) | 0.72 | 0.80 | **0.83** |
| **Age, UK Biobank** (r; SD 7.5 years) | 36,928 (7,000) | 0.23 | 0.35 | **0.42** |
| Sex, ABCD (AUC) | 4,783 (5-fold, families together) | 0.63 | 0.56 | 0.64 |
| Age, ABCD (r; SD 7.6 months) | 4,784 (5-fold, families together) | 0.04 | 0.18 | 0.16 |

Both modalities are better than either alone in UK Biobank, which is the situation STEER is made for. This does not say that STEER will win: a linear classifier on both frozen encoders is already a strong baseline.

## Protocol
- **Side:** right hemisphere, where the table above was measured.
- **Split by subject, fixed before training:** 25,000 for self-supervised training and probe fitting, 5,000 validation, 7,000 test. Test subjects are never used to train adapters or heads. Limit to state in the paper: the two encoders were pretrained earlier on UK Biobank images without labels, which may include test subjects; this holds for all methods.
- **Models:** P, A1, 54E, SimCLR, CLIP-style, CoMM, FactorCL, and both frozen encoders alone and joined. Same optimiser settings for all, seeds 42, 43, 44.
- **Evaluation:** Exp69 rules: four heads, 16 preferences, 5, 10 and 100 % of the labels, choice on validation, V1 and regional consensus, score on the third seed. Head size and intracranial volume explain part of sex: results also after removing volume, if the values are available for these subjects.
- **External check:** sex in ABCD with families kept together, without new training. Cognition and prematurity only in the appendix.

## Changes in the code (3D architecture unchanged)
1. Port the V2 objectives: exclusive routing, conditional negatives, encoder variance penalty. They already work on any encoder that gives a vector (sequences, films, AV-MNIST).
2. **Compute the frozen part once.** Today the whole encoder runs again for every preference, although everything before the first adapter is the same.
3. Batch 64 instead of 16.
4. Adapters on the last stage and final layer, one common learning rate, no tuning per modality.
5. Checks as in Exp72: merged weights, gradients against the reference code, health rule.

## Cost, from measurements on an H100 (random inputs, 16 subjects, 2 views)
| | Folding | Tractography |
|---|---|---|
| Frozen part, once | 22 ms | 15 ms |
| Adapted part, 15 preferences, forward and one backward | 145 ms | 375 ms |

A1 needs about two backward passes and 54E three. Estimate per epoch of 25,000 subjects: A1 about 0.4 h, 54E about 0.55 h. Data loading is not included; it was not the limit in the earlier runs.

| Runs, 10 epochs | GPU hours |
|---|---|
| A1, 54E, 3 seeds | about 29 |
| P, SimCLR, CLIP, CoMM, FactorCL, 3 seeds, 1 to 1.5 h each | 15 to 23 |
| Extraction at 16 preferences and probes | about 5 |
| **Total** | **about 50 to 60** |

With 5 preferences per update instead of 15, the first line falls to about 10 h.

## Order
1. Port and checks. 2. One dry run and time measurement. 3. Seed 42 of P, A1, 54E and CLIP-style, about 13 GPU hours. 4. Health check, then the other seeds and baselines. Step 3 needs the approval of the project lead.
