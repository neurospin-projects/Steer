# EXP94 protocol: completing the external comparison for the paper

Written on 2027-01-02, before any score of the new runs. STEER V2 (54E) and its training are not modified.

## 1. What exists (audit of the workstation and of Jean Zay)
A: trained and scored with the common evaluation. B: trained, evaluation missing. C: implemented, training needed. D: new implementation. E: not applicable. Seeds 42, 43, 44 (neuroimaging 42-46).

| Method | TriFeature | MM-IMDb | MOSEI, 8 tasks | AV-MNIST | UR-FUNNY | Neuroimaging (corrected protocol) | MOSI, MUsTARD | Code |
|---|---|---|---|---|---|---|---|---|
| CLIP-style | A | A | A | A | A | C, queued (Exp93) | A | ours: the cross-modal loss alone, from scratch |
| GMC | A | A | A | A | A | C, queued | A | adapted |
| FactorCL-SSL | A | A | A (own, official) | A | A (own, official) | C, queued | A (official) | official on FactorCL's data, adapted elsewhere |
| CoMM | A | A (official) | A (own, official) | A | A (own, official) | C, queued | A (official) | official on CoMM's data, adapted elsewhere |
| SimCLR, per modality | A | A | A | A | A | C, queued | A | ours |
| Cross+Self (added later, section 6) | D | D | D | D | D | D | D | adapted, loss equal to the released code |
| DeCUR | D | D | D | D | D | D | D | adapted, loss equal to the released code |
| FOCAL, complete | E | E | D | E | E | E | E | adapted, loss equal to the released code |
| FOCAL-noTemp | D | D | D | D | D | D | D | variant of the paper, adapted |
| SupCon (supervised): archived, not in the paper (section 8) | D | - | - | - | - | - | - | ours, loss checked against the definition |
| Input features / frozen encoders | none: images from scratch | A | A | A | A | B, evaluation ready | A | - |
| P, A1, 54E | A | A | A | A | A | running (Exp93) | A | ours |

The CLIP-style and GMC results on MOSEI and UR-FUNNY were complete since Exp79 (2026-12-25). They were missing from the summary tables, not from the experiments. Old neuroimaging checkpoints of the external methods were trained with frozen encoders on all subjects: not compatible with the corrected protocol, kept as historical. None of the self-supervised methods, GMC included, receives a label.

## 2. New methods
**DeCUR** (Wang et al., ECCV 2024). Loss, weights and lambda as released. Common dimensions 80 %: the authors tune this value per dataset and recommend about 80 % without a search; no method is tuned here, STEER included. Sensitivity, seed 42, TriFeature and MM-IMDb: 50 %, 90 %, and two separate projectors. These are reported and never used to choose.
**FOCAL** (Liu et al., NeurIPS 2023). Three of its four terms need no time. The fourth ranks distances inside and outside a sequence of consecutive samples. MOSEI has such sequences (segments of one video with their times): complete FOCAL. The other datasets have no order between samples: only the published variant FOCAL-noTemp, under that name, never as FOCAL.
**SupCon** (Khosla et al., NeurIPS 2020). TriFeature, one model per factor, labels of the 9,600 training pairs (the probes use 2,400). Supervised reference, outside the comparison.

| Kept from the publication | Changed, and why |
|---|---|
| all losses, weights, temperatures, margin, projector shapes | encoders, data, views, batch size, number of updates: those of each of our pipelines, the same for all methods |
| first view only in DeCUR's cross-modal term | optimiser of the pipeline instead of LARS (DeCUR) or AdamW 1e-3 with decay 0.05 (FOCAL). DeCUR's authors also use AdamW |
| FOCAL: runs of 4 segments, negatives at the same position | the offset of the runs changes at each epoch. Videos with fewer than 4 segments (780 of 2,247) cannot be used by complete FOCAL |
| DeCUR: one projector for both modalities, as released (the paper describes two) | two projectors on neuroimaging, where the encoders have different widths |

On our own MOSEI pipeline the other methods use batches of equal length, which removes a length shortcut; complete FOCAL cannot, because its batches are made of videos.

## 3. Evaluation
Unchanged functions of Exp55, 58, 63, 64, 67, 69, 72, 75, 78 and eval93. Blocks scored for each method: encoders, trained projections, both joined. Official representation: encoders for DeCUR and FOCAL. On AV-MNIST and MOSEI the projections of DeCUR (16,384 columns) do not fit in the probe: each one passes through a fixed random orthogonal map to 1,024 columns, without labels. Labels: 100 % (main), 25, 10, 5 %. A method may choose its representation by its selection score, never on test data. STEER is fixed to [r1, u1, r2, u2]. TriFeature: 3,000 held-out images and the 200-image test set; common and unique parts of DeCUR and FOCAL scored separately for the three factors.
**Version of STEER in the main tables:** the existing 54E runs with 15 preferences per update on the general datasets (the main paper results since Exp69, unchanged), and 5 preferences on neuroimaging, as requested for that dataset. The Exp85 runs with 5 preferences on the general datasets are in the supplement. Fixed here, before any score of the new methods.

## 4. Statistics
Exp69/Exp78: paired bootstrap over images, films (genres for the mean), videos, clips, recordings or subjects; better / worse only if the 95 % interval excludes 0 and all seeds agree. New: Holm correction over all comparisons of STEER with an external method at 100 % of the labels. The strongest baseline is recomputed with the new methods included, whatever the outcome.

## 5. New runs
| | Runs | GPU hours (estimate) |
|---|---|---|
| DeCUR, 13 dataset-pipelines x 3 seeds | 39 | 20 |
| FOCAL-noTemp, the same | 39 | 20 |
| FOCAL, MOSEI, 3 pipelines x 3 seeds | 9 | 3 |
| SupCon, 3 factors x 3 seeds | 9 | 7 |
| DeCUR sensitivity | 6 | 6 |
| DeCUR, FOCAL-noTemp on neuroimaging, 5 seeds | 10 | 40 |
| Total | 112 | about 95 |

Estimates from the measured times of Exp30, Exp79 and Exp93. No valid run is stopped or left out because of its score.

## 6. Addition of Cross+Self (2027-01-02, requested by the user, before any score of this method)
The usual baseline of the FactorCL and CoMM papers, absent from our earlier experiments. Objective as released with CoMM (commit f1fc87f, `losses/cross_self_loss.py`): NT-Xent between the two modalities + 1/2 (NT-Xent between the two views of modality 1 + the same for modality 2), temperature 0.1, scale 1, one head per modality (two hidden layers of 1024, output 256) shared by both terms. Loss and gradient equal to the released class (`check94.py`). Official representation: both encoders.
Changed: encoders, data, batch, budget and optimiser of each pipeline, as for DeCUR and FOCAL; the cross-modal term takes the first augmented view, as the other methods of our pipelines, where the released code takes the original sample.
Not the same as our control P: P has separate shared and unique heads, equal weights of 1/3, no within-modality negatives in its cross-modal term, and conditional negatives in its unique terms.
Runs: 13 dataset-pipelines x 3 seeds and neuroimaging x 5 seeds = 44, about 25 GPU hours from the measured times of FOCAL-noTemp and CLIP. Same evaluation, statistics and Holm family as the other external methods.

## 7. Incidents
DeCUR, MOSEI, seed 42: training complete, scoring out of memory with 16,384 columns. All three seeds are scored with the fixed orthogonal map of section 3; the partial seed 42 scores on the full projection are kept aside and not used. Runs of other methods cancelled by the scheduler because of this failure were resubmitted unchanged.

## 8. Extension of 2027-01-02: InfMasking; SupCon leaves the paper (requested by the user; written before any InfMasking score)
**SupCon.** The nine runs were already complete. They stay in the archive with their scores; they appear in no paper table and no further run is made.

### 8.1 Is Cross+Self the same as our P? No
| Property | Cross+Self (released CoMM code) | P (Exp58, 67, 72; TriFeature: Exp48/55) |
|---|---|---|
| Cross-modal term | NT-Xent, 2(N-1) negatives: both modalities | InfoNCE in the two directions, N-1 negatives of the other modality only |
| Within-modality terms | NT-Xent between the two views | the same form |
| Weights cross : self 1 : self 2 | 1 : 1/2 : 1/2 | 1/3 : 1/3 : 1/3 |
| Negatives of the within-modality terms | all equal | weighted by a kernel on the other modality after 15 % of the epochs (conditional negatives) |
| Additional positives | none | TriFeature: mined partners for modality 1 |
| Heads | one per modality, used by both terms: d-1024-1024-256 with batch normalisation | four: shared and unique for each modality, d-d-128, unit norm |
| Temperature | 0.1 | 0.1 |
| Gradient routing | none | none in P (no adapters) |
| Encoder, views, batch, updates | those of the pipeline | the same |
| Read downstream | both encoders; projections also scored | four heads [r1,u1,r2,u2]; encoders also scored |

The losses have different values and gradients, so no P checkpoint can be reused. A1-standard (Exp86-N) has ordinary negatives but has adapters and preferences. The Cross+Self runs of the first version of STEER belong to other data loaders and optimiser settings. Cross+Self is therefore trained separately (section 6) and has no conditional negative, preference, adapter, penalty, mined positive, standardisation or routing.
**Text against code.** The appendix of the CoMM paper describes another model: the linear projectors and CLIP loss of `Cross`, plus separate heads for the within-modality terms. The released class uses one head and NT-Xent for all three terms. We follow the code; the variant of the text (`CrossSelf2h`) is a sensitivity run, seed 42, TriFeature and MM-IMDb, never used to choose.

### 8.2 Origin of the published Cross+Self numbers
| Table | Cross+Self number | Source |
|---|---|---|
| CoMM, MultiBench (V&T regression, MIMIC, MOSI, UR-FUNNY, MUsTARD) | inherited | FactorCL paper (Liang et al. 2023), marked by the authors |
| CoMM, bimodal TriFeature; V&T contact | run by the CoMM authors | training class and configuration released |
| InfMasking, TriFeature, MultiBench, UR-FUNNY | inherited | from CoMM and FactorCL, marked by the authors |
| InfMasking, V&T contact | not marked as inherited | presumably run by the authors |
| InfMasking, CoMM rows | run again by the InfMasking authors | stated in the text |

The FactorCL repository used here holds no Cross+Self training code: those numbers cannot be traced to a released script. No published number enters our tables.

### 8.3 InfMasking (Wen et al., NeurIPS 2025; repository commit 3e10249)
Tokens of each modality -> one fusion transformer (1 layer, 8 heads, class token) -> 3-layer head. Loss = mean of five terms: L_mask(view a), L_mask(view b), and CoMM's three NT-Xent terms (modality 1, modality 2, joint output of one view against the joint output of the other). L_mask = NT-Xent between the joint output z and K fusions of randomly masked tokens, all modalities masked independently; with the masked outputs taken as Gaussian N(mu, S), the average over infinitely many masks has the bound  -z'mu/t + log[exp(z'mu/t + lambda_e z'Sz/(2 t^2)) + sum over negatives exp(z'z_neg/t)], where mu and S come from the K draws and lambda_e = mask_lambda (e+1)/E grows with the epoch. Downstream: joint output.

| Method | Mathematical difference from InfMasking |
|---|---|
| CoMM | InfMasking without the two L_mask terms; same fusion, head and remaining terms |
| Cross+Self | no fusion: modality 1 against modality 2, and each modality against itself; nothing is asked from the joint output |
| FactorCL | separate projections for shared and unique terms, InfoNCE lower bounds and CLUB upper bounds with trained critics; no fusion, no masking |
| DeCUR | cross-correlation matrix instead of contrast between samples; a fixed split of the dimensions in common and unique; no fusion |
| STEER V2 | no fusion; separate shared and unique heads; a preference vector changes the encoders through adapters, and a variance penalty depends on it. One network gives a family of representations; InfMasking gives one |

Differences between the paper and the released code, kept as in the code: the negatives of L_mask are the other samples in all K draws plus the other joint outputs of the same view; the padding of sequences is ignored during training; the covariance weight grows with the epoch; the five terms have weights (1,1,1,1,5) on some datasets.

**Verification.** `checkinf94.py`: our use of the released modules against the complete released model, same weights, tokens and random masks, five settings: loss and gradient differences exactly 0.

| Pipeline | Kind | Settings | Deviations |
|---|---|---|---|
| CI: MOSI, UR-FUNNY, MUsTARD | **official recipe**, authors' entry point and script | theirs, per dataset | last epoch. The released code keeps the epoch with the best **validation** probe (see the second correction below); that epoch is stored and reported beside the last one |
| CI: MOSEI | extension with the authors' code | those of MOSI | not evaluated by the authors; configuration block of Exp62 |
| mmI: MM-IMDb | **official recipe**, 70 epochs | theirs | last epoch, as above; our storage of the same images and plots |
| tri `InfMaskingO` | official recipe on our data | batch 64, 100 passes over the pairs, constant rate 3e-4, K 6, ratio 0.7 | our TriFeature images; no early stopping on labels. 15,000 updates against 3,600 for the other methods: outside the matched comparison |
| tri `InfMasking` | controlled | same, with the common batch 128, 3,600 updates and cosine rate | budget of all methods |
| own: MOSEI, UR-FUNNY | controlled | theirs (MOSEI: MOSI's) | our encoders, loader and padding mask; optimiser of the released configuration, as our CoMM |
| av: AV-MNIST | controlled | defaults of the code | not in the paper. The encoder ends in a 1 x 1 map: a single token cannot be masked, so the tokens are the 3 x 3 positions before the last pooling |
| neuroimaging, seeds 42-46 | controlled | defaults of the code | not in the paper. Tokens: last convolution maps of the two pretrained encoders, 175 + 175; the flattening and last linear layer are not used |
| F (FactorCL's pipeline) | not run | | as CoMM, which was never run there either |

None of these settings was tuned here. The authors tuned K, ratio, lambda, temperature and weights for each dataset; STEER has one setting everywhere. This favours InfMasking and is stated in the paper.
No unlabelled data beyond the training split is used by the InfMasking runs (the mark for additional unlabelled data in their MM-IMDb table concerns the SimCLR, SLIP and CLIP rows).

### 8.4 TriFeature is not the authors' TriFeature
| | CoMM, InfMasking | Ours |
|---|---|---|
| Shared / unique | shape, 10 classes / texture of each image, 10 | shape, 15 / deformation (image 1), 10; texture (image 2), 10 |
| Chance | 10 / 10 % | 6.7 / 10 / 10 % |
| Synergy | texture-colour rule, separate biased training set, chance 50 % | **none** |
| Training pairs | up to 10,000 | 9,600 |
| Views | crop 0.08-1, colour jitter, grey, blur, flip | the same family |

Their scores are never placed beside ours. Our data set has no synergistic label: the interaction components of Exp89 describe variance, not a task that needs both images. InfMasking's claimed advantage, synergy, cannot be evaluated here; the comparison says only how well it keeps the shared and the unique factors.

### 8.5 Runs
| | Runs | GPU hours (estimate) |
|---|---|---|
| Official recipe: CI 4 datasets, mmI, tri `InfMaskingO`, 3 seeds | 18 | 14 |
| Controlled: own 2, tri, av, 3 seeds | 12 | 8 |
| Neuroimaging, 5 seeds | 5 | 15 |
| Cross+Self as in the text, seed 42 | 2 | 2 |
| Total | 37 | about 39 |

### 8.6 Geometry
Exp89's measures (`geom89.py`, unchanged) on the joint output of CrossSelf, InfMasking, InfMaskingO, DeCUR (encoders) and FOCAL-noTemp (encoders), three seeds, no new training. Main paper column for InfMasking: official recipe where it exists on the same data (MM-IMDb, MOSI, UR-FUNNY and MUsTARD in CoMM's pipeline), controlled run elsewhere.

**Second correction (2027-01-02, Exp96 audit).** The first correction made on the same day was itself wrong for InfMasking. What the released code does: InfMasking (`evaluation/linear_probe.py`, `val_linear_probing`) scores the **validation** split after each epoch and `ModelCheckpoint` keeps the best one. This is a clean rule on MOSI, UR-FUNNY, MUsTARD and MM-IMDb. On Vision & Touch and TriFeature the released loaders return the same samples for validation and test, so there the rule selects on the test set. CoMM probes the **test** split after each epoch; its MM-IMDb script keeps the epoch with the best of these scores (`monitor='f1_mean'`), its MultiBench script has no score-based choice. Our results use the last epoch in every case; the validation-selected epoch of InfMasking is stored and is a legitimate variant of it.
