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
| DeCUR | D | D | D | D | D | D | D | adapted, loss equal to the released code |
| FOCAL, complete | E | E | D | E | E | E | E | adapted, loss equal to the released code |
| FOCAL-noTemp | D | D | D | D | D | D | D | variant of the paper, adapted |
| SupCon (supervised) | D | - | - | - | - | - | - | ours, loss checked against the definition |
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
Unchanged functions of Exp55, 58, 63, 64, 67, 69, 72, 75, 78 and eval93. Blocks scored for each method: encoders, trained projections, both joined. Official representation: encoders for DeCUR and FOCAL. On AV-MNIST the projections of DeCUR (16,384 columns) do not fit in the probe: each one passes through a fixed random orthogonal map to 1,024 columns, without labels. Labels: 100 % (main), 25, 10, 5 %. A method may choose its representation by its selection score, never on test data. STEER is fixed to [r1, u1, r2, u2]. TriFeature: 3,000 held-out images and the 200-image test set; common and unique parts of DeCUR and FOCAL scored separately for the three factors.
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
