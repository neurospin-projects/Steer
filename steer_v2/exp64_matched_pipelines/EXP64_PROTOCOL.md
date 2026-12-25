# EXP64 protocol: STEER inside the official FactorCL and CoMM pipelines

Written on 2026-12-25, after launch, before any score of the matched models was read.

**Models.** Families F (FactorCL data, augmentation, post-norm encoder, Adam 1e-4, batch 32 or 128) and C (CoMM: two augmented views, pre-norm encoder, AdamW 1e-3, batch 64), 100 epochs, seeds 42, 43, 44, on MOSEI, MOSI, UR-FUNNY, MUsTARD. SimCLR (unimodal control), P (plain, L_R + L_U1 + L_U2), A1 (conditioned adapters, exclusive routing), 54E (A1 + variance penalty). The official FactorCL-SSL and CoMM runs are those of Exp62.

**Kept from Exp58, unchanged code:** objectives, 15 preferences per update with the same schedule, exclusive routing, adapters at the learning rate of the base, penalty, calibration, removal schedule in fractions of training (15 % / 5 %).

**Remaining differences with the official methods:** embeddings L2-normalised at the encoder output; projection heads of 64 dimensions; incomplete last batch dropped; in family C the last position is read, because the fusion block that pools CoMM's tokens belongs to CoMM; text width 40 on MOSI (the notebook uses 600, the paper 40).

**Track 1, official score.** Family F: FactorCL probe (C = 1, train, ordinary accuracy, neutral positive on MOSEI and MOSI); family C: CoMM probe (balanced accuracy, C on validation, refit on train + validation, label > 0). One representation fixed in advance: the four projection heads joined in family F (FactorCL reads its projection heads), the two encoders joined in family C (CoMM discards its projection). Preference: centroid. Balanced accuracy is always given beside ordinary accuracy.

**Track 2, STEER score.** Balanced accuracy, 16 preferences, V1 consensus, 5, 10, 25, 100 % of the labels, representation and preference chosen without test labels; the official models get the same choice of representation. Tables of Exp66.

**Five effects:** reproduction (Exp62 - published); pipeline (P in F or C - P of Exp58, UR-FUNNY and MOSEI); conditioning (A1 - P); removal (54E - A1); preference (consensus - centroid).

**A gain is claimed** if it is at least 1 point on average and positive in the three seeds; on MOSI, MUsTARD, UR-FUNNY and MOSEI separately. The test sets of MUsTARD (138) and MOSI (686) are small: one MUsTARD sample is 0.7 point. Nothing is chosen on test.
