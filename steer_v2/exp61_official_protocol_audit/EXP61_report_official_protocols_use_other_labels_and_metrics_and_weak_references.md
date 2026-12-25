# EXP61: the official FactorCL and CoMM protocols use other labels, metrics and probes than ours, and their references are weak

2026-12-25, Stage 1 (audit, no training). Sources read directly:

| Source | Version |
|---|---|
| FactorCL code | `pliang279/FactorCL` @ `0f9f740` (2023-11-13, last commit) |
| MultiBench code | `pliang279/MultiBench` @ `49f9be2` (2024-01-27) |
| CoMM code | `Duplums/CoMM` @ `f1fc87f` (2025-05-06) |
| FactorCL paper | arXiv 2306.05268, LaTeX source (`main.tex`, `supp.tex`, `tables/`) |
| CoMM paper | arXiv 2409.07402, LaTeX source (`main.tex`, `appendix.tex`) |

**[C]** = confirmed by reading or running the code. **[P]** = stated in the paper only. **[H]** = hypothesis. **[?]** = cannot be verified. Numbers marked *measured* come from the official pickles, from Exp62 (official code executed) or from Exp63 (their probes on our features).

## 1. Main findings

1. **"MOSEI accuracy" in FactorCL is ordinary accuracy on sentiment alone, with neutral counted as positive** [C, `multibench_model.py:413-419`]. 71.0 % of the test set is then positive (*measured*). The published SimCLR (71.0-71.9), Cross+Self (71.0-71.1) and SupCon (71.0-72.7) are at the score of a constant answer. FactorCL-SSL (74.5-74.9) is 3.5-3.9 points above it.
2. **On MOSI and MUsTARD the published FactorCL-SSL scores are below the larger class** (MOSI 51.2-52.9 against 55.2 %; MUsTARD 55.8 against 57.2 %, *measured*).
3. **Trivial references were not reported.** With FactorCL's own probe on MOSEI, the time-averaged raw features score 79.3 % and an untrained encoder 73-75 % (Exp62, Exp63): above or at the published self-supervised results. The raw features also exceed the published supervised one (77.3-77.8).
4. **CoMM's "top-1 accuracy" is balanced accuracy** [C, `linear_probe.py:124,181`], with C chosen on validation and the probe refitted on train + validation. FactorCL uses ordinary accuracy, C = 1, train only. CoMM's table copies FactorCL's numbers (its footnote says so), so it compares two metrics, two probes, two label budgets and, on MOSI, two label definitions.
5. **CoMM does not report MOSEI**: the column is commented out in the LaTeX source, and there is no configuration for it. MOSEI is published by FactorCL only. Neither paper evaluates emotions, few labels, or several tasks per dataset.
6. **CoMM's released code always masks the two modalities independently** [C, executed: 0 identical masks in 1,209 draws]. The *shared* mask found in Exp53 is in our own loader `pareto_ssl/multibench/affect_data.py`, not in CoMM.
7. Zero padding is visible to the model in both official pipelines and no attention mask is used [C]. Sequence length is therefore available to them, as found in Exp53.

## 2. Datasets and preprocessing

Which dataset is evaluated where: FactorCL: MIMIC, MOSEI, MOSI, UR-FUNNY, MUsTARD (and IRFL). CoMM: Vision&Touch, MIMIC, MOSI, UR-FUNNY, MUsTARD (and MM-IMDb). MOSI and MOSEI are different datasets with different visual features.

All four affect files are the MultiBench pickles (Google Drive identifiers in notebook cell 4 and `CoMM/dataset/affect/get_data.py`). Measured on our copies:

| | MOSI | MOSEI | UR-FUNNY | MUsTARD |
|---|---|---|---|---|
| train / valid / test after dropping textless samples | 1,284 / 229 / 686 | 16,265 / 1,869 / 4,643 | 8,074 / 1,034 / 1,058 | 412 / 137 / 138 |
| visual / text features | 20 / 300 | 35 / 300 | 371 / 300 | 371 / 300 |
| stored length; mean length (test) | 50; 13.6 | 50; 25.1 | 20; 12.9 | 50; 11.5 |
| positive in test, label > 0 | 40.4 % | 49.0 % | 49.3 % | 42.8 % |
| positive in test, label >= 0 | 44.8 % | **71.0 %** | – | – |
| neutral in test | 4.4 % | 22.0 % | – | – |
| largest visual value | 1 | 40 | 1 | **5 x 10^7** |
| training samples without any visual frame | 1 | 82 | 407 (5 %) | 0 |

The papers speak of 16,000 (UR-FUNNY) and 23,000 (MOSEI) samples; the files used contain 10,166 and 22,777.

Common to both official loaders [C]: vision + text (audio unused), text = GloVe 300-d, sequences start at the first word (files are padded in front), zeros appended to the longest sequence of the batch, no truncation (50 is the stored length), no scaling, constant features kept, empty visual frames kept as zeros, only textless samples dropped, no mask.

## 3. Component by component

Importance: **Crit** critical, **Pot** potentially important, **Min** minor, **Unc** uncertain.

| Component | FactorCL official | CoMM official | Our original pipeline (V1) | Exp53/58 repaired | Potential impact |
|---|---|---|---|---|---|
| Target, MOSEI | sentiment >= 0 | not evaluated | sentiment > 0; seven tasks | seven tasks, > 0 | **Crit**: 71 % against 49 % positive; scores not comparable |
| Target, MOSI | >= 0 | > 0 | > 0 | not used | **Pot** |
| Metric | ordinary accuracy | balanced accuracy, called top-1 | accuracy; AUC for MOSEI tasks | balanced accuracy | **Crit** on MOSEI, small elsewhere |
| Average over | 5 runs, one task | 5 runs, one task | 5 seeds | 3 seeds x 7 tasks | **Crit** for MOSEI: the emotions are harder than sentiment |
| Label budget | all of train | all of train + validation | validation only (or train) | mostly 1-25 % of train | **Crit** for our few-label tables |
| Probe | scikit-learn logistic, C = 1, at most 200 iterations, no scaling | own L-BFGS logistic, C in 1e-6..1e6 chosen on validation, refit on train + validation, no scaling; penalty is the norm, not its square | logistic, 4 values of C, standardised | same + balanced class weights, C by cross-validation | **Pot** (Exp63: at most about 2 points for trained encoders) |
| Evaluated representation | 5 projection heads per modality joined (400-d; 3,200-d on MOSI in the notebook) | 40-d class token of the fusion block, projection removed | read-out depending on lambda | encoders, heads, joined | **Pot** |
| Encoder | MultiBench Transformer, 5 layers, 5 heads, width 40, **post-norm**, last position | same sizes, **pre-norm**, all positions kept | CoMM's encoder, last position | pre-norm, masked, mean of valid positions | **Unc** (Exp64) |
| Positional encoding | none | none | none | none | – |
| Fusion | none | 1 self-attention layer, 8 heads, class token | none | none (CoMM baseline: same block) | **Pot** |
| Projection heads | 2 layers, width of the encoder | 3 layers, 512-512-256, batch norm | 2 layers, 40-64 | 2 layers, 40-64 | **Unc** |
| Dropout | 0.1 (PyTorch default) | 0.1 encoders, 0 fusion | 0.1 | 0.1 | **Min** |
| Parameters (measured) | 3.7 M (28.4 M on MOSI in the notebook) | 2.2 M | about 2.1 M | 2.1 M | **Min** |
| Objective | 4 InfoNCE + 2 CLUB with 6 joint critics, temperature 1, no normalisation, one critic step per update | InfoNCE of vision, text, joint against joint, temperature 0.1 | L_R, L_U1, L_U2, temperature 0.1 | same, conditional | the method itself |
| First view | clean | augmented | augmented | augmented | **Unc** |
| Augmentation | one of {permute frames, noise 0.1, zero 20 % of the frames, nothing}, per modality, **after padding** | drop U(0,80 %) with p = 0.5, then noise 0.1 with p = 0.5; masks independent, the two coins shared | same text; in `affect_data.py` the mask is **shared** | always drop + noise, independent, noise relative to the feature SD | **Pot**; shared mask **Crit** for L_R in the runs that used it |
| Order of frames | destroyed for 1/4 of the views | kept | kept | kept | **Min** (no positional encoding) |
| Batch | 32 (MOSI), 128 (UR-FUNNY, MUsTARD); MOSEI [?] | 64 | 128 | 128, equal length | **Pot** |
| Updates (MOSI / UR-FUNNY / MOSEI) | 4,100 / 6,400 / 50,900 with batch 32 | 2,100 / 12,700 / – | – / 5,900 / 25,000 | – / 5,900 / 25,200 | **Min** |
| Epochs | 100 | 100 | 100-200 | 100, 200 (MOSEI) | **Min** |
| Optimiser | Adam 1e-4, constant | AdamW 1e-3, weight decay 1e-2 on matrices, constant | AdamW 3e-4, clipping 1 | AdamW 3e-4, cosine, clipping 1 | **Unc** (Exp64) |
| Feature scaling | none | none | none | training statistics, clipped at 5 SD | **Crit** on MUsTARD, **Pot** elsewhere |
| Checkpoint | last epoch | last epoch; test score printed after every epoch | last | last | **Min**; [?] whether the last epoch was always the one reported |
| Seeds | none set in the notebook | `seed: 42`; five not listed | 42-46 | 42-44 | – |

## 4. What is actually executed

**FactorCL**: `Multibench/multibench_example.ipynb` is the only entry point. Loader (cell 11, 25, 53) -> `FactorCLSSL` -> `train_ssl_mosi` / `train_ssl_sarcasm` (`multibench_model.py:481`) -> cell 18: `get_embedding` on frozen weights -> `LogisticRegression(max_iter=200).fit(train)` -> `.score(test)`. Validation is loaded and never used. The encoder is frozen; no fine-tuning.

**CoMM**: `main_multibench.py` -> `trainer.fit` -> `LinearProbingCallback.on_validation_epoch_end` (`linear_probe.py:103`) -> `evaluate_linear_probe` after **every** epoch, on test. The demo notebook uses another probe (`LogisticRegressionCV`, balanced accuracy, train only) and one run gives MOSI 65.1, UR-FUNNY 62.2, MUsTARD 64.9.

## 5. Paper against code

| Topic | Paper | Code | Status |
|---|---|---|---|
| FactorCL "SimCLR" | SimCLR (Chen et al.) | `SupConModel(use_label=False)` contrasts **vision with text**, without views. CoMM lists the same numbers as "Cross" | [C] not unimodal SimCLR |
| FactorCL, MOSI text width | 40 | 600 in the notebook | [C] both run in Exp62 |
| FactorCL augmentations | word masking, noise on (silent) frames, conditional "unique" augmentation | permute / noise / drop / nothing at random, both modalities alike | [C] differs |
| FactorCL two tables | main: MOSEI 74.88, MOSI 52.91; appendix: 74.5 ± 0.1, 51.2 ± 1.6 | – | [P] two sets of numbers |
| FactorCL Cross+Self, Cross+Self+Fact, OurCL | reported | not released | [C] cannot be reproduced from official code |
| FactorCL on MOSEI | reported, 100 epochs, 1e-4 | no notebook cell; batch size unknown | [?] |
| FactorCL ablation, S on MUsTARD | 57.25 % | equal to the share of the larger class (79/138) | *measured* |
| CoMM "top-1 accuracy" | top-1 | balanced | [C] |
| CoMM drop and multi-drop | compared in a figure | `multi_drop+noise` executes independent masks (the lambda reads the last loop value, `multibench.py:315`) | [C] the composed multi-drop and multi-crop cells probably show the independent version [H] |
| CoMM Cross, Cross+Self on MOSI, UR-FUNNY, MUsTARD | copied from FactorCL | configurations have no projection heads for these datasets; `models/siamese.py` is missing | [C] not executable |
| CoMM Cross+Self row | Cross+Self | equals FactorCL's Cross+Self+**Fact** row | [C] |
| CoMM fine-tuning | early stopping on validation | separate supervised model, not in the linear table | [P] |

## 6. Published results

Linear probe on frozen encoders, all training labels, two modalities, 5 runs. FactorCL appendix table / main table.

| Self-supervised | MOSEI (>= 0, acc) | MOSI | UR-FUNNY | MUsTARD |
|---|---|---|---|---|
| "SimCLR" = Cross | 71.9 ± 0.3 / 71.03 | 47.8 ± 1.8 / 46.21 | 50.1 ± 1.9 / 50.09 | 53.5 ± 2.9 / 53.48 |
| Cross+Self | 71.1 ± 0.2 / 71.04 | 48.6 ± 1.2 / 46.92 | 56.5 ± 0.7 / 56.52 | 53.9 ± 4.5 / 53.91 |
| Cross+Self+Fact | 71.9 ± 0.2 / 71.07 | 49.0 ± 1.1 / 52.37 | 59.9 ± 0.9 / 59.91 | 53.9 ± 4.0 / 53.91 |
| OurCL-SSL | 71.2 ± 0.2 / 71.16 | 49.0 ± 0.8 / 48.98 | 58.8 ± 1.3 / 58.79 | 54.0 ± 2.5 / 53.98 |
| **FactorCL-SSL** | **74.5 ± 0.1 / 74.88** | 51.2 ± 1.6 / 52.91 | **60.5 ± 0.8 / 60.50** | 55.8 ± 0.9 / 55.80 |
| **CoMM** (balanced, train + validation) | not reported | **67.5 ± 1.3** | **63.1 ± 0.65** | **63.9 ± 3.0** |
| CoMM, three modalities | – | – | 64.6 | – |
| *constant answer, ordinary accuracy* | *71.0* | *55.2* | *50.7* | *57.2* |

| Supervised (not comparable with STEER) | MOSEI | MOSI | UR-FUNNY | MUsTARD |
|---|---|---|---|---|
| SupCon | 71.0 / 72.71 | 47.2 / 47.23 | 50.1 / 50.98 | 52.7 / 52.75 |
| OurCL-SUP | 71.1 / 71.15 | 65.3 / 65.32 | 58.3 / 58.32 | 65.1 / 65.05 |
| FactorCL-SUP (labels in the objective) | 77.8 / 77.34 | 69.1 / 70.69 | 63.5 / 63.52 | 69.9 / 69.86 |
| CoMM fine-tuned (SupCon) | – | 74.98 | 65.96 | 70.42 |

Tables: FactorCL `tables/fusion.tex`, `tables/fusion_appendix.tex`; CoMM Table 1 (`tab:multibench_linear_eval`). No semi-supervised or few-label result exists in either paper.

## 7. Why our numbers looked low, ranked

1. **We measure something harder** (critical, confirmed). The MOSEI value near 61 is the mean balanced accuracy of seven tasks with 5-10 % of the labels. It cannot be set beside 74.5.
2. **The datasets are read mostly from text, and simple references are strong** (critical, confirmed). Averaged raw features reach 79.3 (MOSEI, FactorCL probe) and 64.2 (UR-FUNNY, CoMM probe). The room a self-supervised method can gain is small.
3. **Vision carries little** (critical for steering, confirmed). Vision alone gives 50.4-53.5 balanced accuracy on MOSEI (>= 0) and 56-57 on UR-FUNNY, trained or not.
4. Optimiser, batch, normalisation and pooling (uncertain): tested by Exp64.
5. Augmentation strength: ours always drops and adds noise, CoMM does each half of the time (potentially important): tested by Exp64.
6. Probe regularisation and scaling (minor): Exp63.

**The official protocols do not explain our difficulties.** On UR-FUNNY our P model already scores 64.2-64.4 under both official probes (seed 42), above FactorCL-SSL (60.5) and CoMM (63.1). The difficulty that remains is the one of Exp58-60: the preferences do not improve downstream tasks. No protocol difference found here predicts that this would change; Exp64 tests it.

## 8. Were our previous comparisons fair?

- **Exp58, between methods: yes.** Same data, encoder, probes and labels. They are matched re-implementations, not reproductions, as the file header says.
- **Against published numbers: no.** None of our MOSEI numbers could be compared with FactorCL's, and nothing should have been read into that gap.
- **Wrong in our notes:** the shared mask was attributed to the CoMM reference; it is ours.
- **Exp59:** unimodal specialists were joined with an untrained partner. An untrained encoder is not neutral (73-75 % on MOSEI with the FactorCL label), so the matrix mixes two effects. Stage 4 corrects this.

## 9. What evaluation alone can correct, what needs training

| Evaluation alone (Exp63) | Training (Exp62, Exp64) |
|---|---|
| label rule, metric, probe, label budget, representation | encoder form, augmentation, scaling, optimiser, batch |
| raw, untrained, constant and length references | the published numbers themselves |

## 10. Reproduction plan (Stage 5)

| Run | Entry point | Data | Checks passed | Peak memory | Time on one H100 | Published |
|---|---|---|---|---|---|---|
| FactorCL ssl, simclr, sup: MOSI, UR-FUNNY, MUsTARD | `run_factorcl.py` (notebook cells) | on both machines | yes | 1-3 GB | 1-9 min | table above |
| FactorCL on MOSEI | same, MOSI settings, width 40 | yes | yes | 1 GB | about 1 h | 74.5; batch size is our choice |
| CoMM: MOSI, UR-FUNNY, MUsTARD | `run_comm.py` -> `main_multibench.py` | yes | yes | 1-2 GB | under 1 h | table above |
| CoMM on MOSEI | one configuration block added | yes | yes | 2 GB | about 1 h | none: **extension** |
| FactorCL Cross+Self, Cross+Self+Fact, OurCL; CoMM Cross, Cross+Self | not released or not executable | – | – | – | – | cannot be reproduced |
| P, A1, 54E, SimCLR in both pipelines | `exp64_matched_pipelines` | yes | yes | up to 40 GB | 0.2-6 h | – |

Published checkpoints: none in either repository. Dependencies added in a separate folder: pytorch-lightning 2.1.3, hydra 1.3.2, torchmetrics, timm, h5py.

Compatibility changes, none of them scientific: empty modules for `torchtext`, `sentence_transformers`, `lavis`, `gdown` (never used on this path); paths; seeds; the plain ("math") attention kernel, because the fused kernels of recent PyTorch overflow in the backward pass on MUsTARD (visual values up to 5 x 10^7).

## 11. Recommendation

1. **Track A** (published benchmark): each method with its own label, metric and probe, and always with four references beside it: constant answer, raw averaged features, untrained encoder, length.
2. **Track B** (main results of the paper): balanced accuracy, label > 0, probes with C chosen without test labels, label budgets counted in full, all methods on the same data.
3. One common table should use **CoMM's metric** (balanced accuracy): a constant answer scores 50 on every dataset. Ordinary accuracy with neutral = positive should appear only in the row that reproduces FactorCL's MOSEI.
4. A claim of competitiveness on these datasets needs a margin over the raw averaged features, not only over FactorCL and CoMM.

## 12. Not verifiable

FactorCL's MOSEI batch size and exact script; which of its two tables is final; its MOSI width for the published numbers; its seeds; CoMM's five seeds and whether the last epoch was always reported; the implementation of the unreleased baselines.
