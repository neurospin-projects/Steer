# EXP72: STEER on AV-MNIST

Frozen on 2026-12-25 before any training run of this experiment. Objectives: `STEER_PAPER_OBJECTIVES_AND_ROADMAP.md` (three criteria), decision rules: `EXP69_PROTOCOL_2_three_criteria.md`. **Already known:** the earlier AV-MNIST results of the first STEER version (69.7 % at the preference R) and of Exp33/34 (older objectives, 40-value read-out). They used other models and another validation split.

## Audit of published protocols
- **CoMM and FactorCL have no AV-MNIST experiment**, neither in the paper nor in the released code. There is no official protocol to reproduce and no published score of these methods. Their results here are ours, on matched data and encoders.
- The reference is **MultiBench**: 55,000 / 5,000 / 10,000 samples, LeNet encoders, pixel values divided by 255, top-1 accuracy, supervised training. Its paper gives 65.1 ± 0.2 (best single modality), 72.8 ± 0.2 and 72.3 ± 0.2 (best multimodal methods). It warns against comparison with AV-MNIST numbers of other papers, because the data were generated again.
- Published numbers are supervised. Ours are self-supervised with a linear probe: shown as context, not as a matched comparison.

## What the data contain (found by this audit)
- The 60,000 training images use only **1,601 different audio recordings**; the 10,000 test images use 401. Two recordings are in both.
- **The official validation split repeats training recordings** for 4,999 of its 5,000 samples, while test recordings are new. A choice made on it would favour audio features that recognise recordings.
- **The recording shows the digit of its image for 44 % of the samples** (43 % in test), equally for all digits. This is how the release is built. Audio alone is therefore limited to about 44 %, and the information shared by both modalities is weak.
- Linear classifier on pixels (12,000 samples): audio 32 %, image 57 %, both 62 %.

## Data used here
Test: official, untouched. Validation: 160 recordings (16 per digit) with all their images, 5,996 samples. Training: the other 1,441 recordings, 54,004 samples. The same division for all methods. Difference from MultiBench: 1.8 % fewer training samples and an honest validation split. Batches never contain a recording twice, for all methods: two copies would be false negatives.

## Models, seeds 42, 43, 44
| Model | Training |
|---|---|
| P (plain, no steering) | L_R + L_U1 + L_U2, equal weights, no adapters |
| A1 | adapters, 15 preferences per update, exclusive routing |
| **54E** | A1 + encoder variance penalty: the method under test |
| SimCLR | each modality alone |
| CLIP-style | L_R only |
| CoMM, FactorCL | published objective and optimiser, same encoders and data |
| raw features | image pixels and audio averaged to 28 x 28 |

Encoders: MultiBench LeNet, then 40 values. Heads 40-40-64. Batch 128, 100 epochs for all. AdamW 3e-4, cosine; CoMM and FactorCL keep their published optimisers. No setting is tuned on this dataset.

## Evaluation
- Primary representation [r1, u1, r2, u2]; ablation [h1, h2]; also single blocks and single modalities. Baselines: their own output, chosen by the selection score.
- Softmax regression, top-1 accuracy. 5, 10, 25 % of the recordings with all their images (5 subsets), selection by 5-fold cross-validation with whole recordings per fold; 100 %: validation split.
- 16 preferences, V1 and regional consensus, choice on two seeds and score on the third.
- Intervals: resampling of test **recordings**, since samples with the same recording are not independent.

## Launch rule
Seed 42 starts when the technical checks pass (`check72.py`, dry run of the job). Seeds 43 and 44 start when seed 42 passes `health72.py`: finished, finite losses, no collapsed head, features above chance, adapters and penalty active. **No comparison between methods enters this rule.**

## Expected limits, written in advance
There is one task, so AV-MNIST cannot show that tasks need different preferences. As the shared signal is weak and images alone reach about 65 %, a stable optimum away from U2 is likely. A flat landscape is possible and will be reported as such.

## Addition of 2026-12-25, written while seed 42 was training and no AV-MNIST score of any trained model existed
Exp69 suggested, after looking at MM-IMDb test scores, that A1 read on its encoder outputs [h1, h2] can be better than all baselines, while the four heads cannot. This is tested here as a **secondary question fixed in advance**; the primary analysis (54E, four heads) is unchanged.
- Model A1, representation [h1, h2], digit, budgets few and all, preference by V1 consensus on two seeds, score on the third.
- Same three criteria and the same strongest baseline as in the primary analysis. 54E on [h1, h2] and A1 on four heads are reported beside it.
- Whatever the result, it is reported. A success on AV-MNIST and on MM-IMDb would be a reason to test it on new seeds, not a final claim.

## Event of 2026-12-25, 20:40, written before any AV-MNIST score of 54E on the test set was computed
**54E seed 42 failed `health72.py`.** One check failed: U1 loss on new recordings rises during training (0.360 at epoch 10, 0.570 at epoch 100). Its evaluation and the 54E trainings of seeds 43 and 44 are held.
- The other six checks pass: finished, finite, no collapsed head, features above chance, adapters and penalty active.
- The failed check is in the code since the start, but it is not in the list of the launch rule above. The code was stricter than the text.
- The rise is specific to 54E. U1 loss at the end: A1 0.245, P 0.245. On training pairs the U1 loss of 54E falls (0.216 to 0.096).
- Earlier runs that were evaluated would fail the same check: MOSEI in our pipeline (54E and A1, three seeds), UR-FUNNY in the CoMM pipeline (A1, three seeds). MM-IMDb passes.
- Digit accuracy on validation, seen in the training log: 54E and A1 are at the same level in h1, h2, r1, r2 (88.8 and 88.6 for h1).
- The rule is not changed here. Any continuation is a decision of the user and must be reported as a deviation.

## Decision of the user, 2026-12-25 night: protocol deviation
54E seed 42 is evaluated and seeds 43 and 44 are trained although the check "unique objectives lower at the end than at the first validation, on new recordings" failed.
- Threshold: the last value must be below the first. (Note added 2026-12-26: the code, unchanged, accepts a rise of up to 0.02.) Values at epoch 10 and 100: **U1 0.360 and 0.570 (failed)**, U2 0.165 and 0.155 (passed). R is not part of the check (4.714, 4.732).
- It is measured at the centroid only, on the heads u1 and u2. The vertices and [h1, h2] are not part of the check. Other checks passed: finite, effective ranks 14.9 to 37.0, features above chance, adapters and penalty active.
- For seeds 43 and 44 only this named failure is let through; any other failure stops the chain. The decision was taken before any 54E test score. All three seeds are reported.
