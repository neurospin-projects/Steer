# EXP93 audit of the neuroimaging runs against the original Exp54E

2027-01-02. Original code: `steer_exp54/train54.py`, `steer_exp50/train50c.py`, `exp48_conditional/` (TriFeature) and `exp53_realdata/`, `exp67_mmimdb/` (real data). Neuroimaging: Exp87 / 87b (hybrid: losses of Exp54E, training of V1), Exp92 (pilots), Exp93 (this experiment).

Type: **V1** = inherited from V1 without need, **mine** = my deviation in Exp92, **N** = needed for these data, **=** identical.

| Component | Original Exp54E | Exp87 / 87b (hybrid) | Exp92 pilots | Exp93 | Remaining difference |
|---|---|---|---|---|---|
| Encoder | AlexNet; attention block on frozen features (MM-IMDb) | 3D convolutional networks | same | same | N |
| Initialisation | random | pretrained | pretrained | pretrained, adapters at zero | N |
| Base weights | trained | frozen (V1) | trained in 1 of 4 | trained in both encoders | = |
| Adapter placement | all convolutions and the final map | last stage and final map (V1) | last stage or all | all convolutions and the final map | = |
| Adapter rank | 4 in every layer | 15 % of the width, 5 to 77 (V1) | 15 or 30 % (V1) | 4 (A), 8 (B) | = |
| Adapter scale | 2 (alpha 8 / rank 4) | folding 0.1-0.8, tractography 0.003-0.05 (V1) | 2 | 2 for both ranks | = |
| Adapter start | A = 0, B normal 0.01 | same | same | same | convolution adapters factor the 3D kernel over channels (N); original: over channels x one kernel side |
| Preferences per update | 15, annealed from the centroid; 5 since Exp85 | 5, annealed | 5 | 5 | = |
| Conditioned computation | base + scale (l_R A_R B_R + l_U A_U B_U) | same | same, merged kernels | same, merged kernels (equal to 1e-15) | = |
| L_R, L_U1, L_U2 | InfoNCE and SimCLR, temperature 0.1 | same functions | same | same | TriFeature also has mined positives for U1; the real-data runs do not |
| Conditional negatives | (1 - rho) + rho w, w from the other modality's r | same functions | same | same | = |
| Reference | r of the other modality at the centroid, detached | same | same | same | = |
| Kernels and bandwidths | half the effective sample size, every 6 updates; median distance of up to 3,000 clean training samples | same | same | same | = |
| V, W, B and penalty | gamma (l_R W + l_U B) / (V + eps) on the normalised output | same functions | same | same | = |
| Routing | base: all; adapters: own objective; penalty: whole encoder | base untouched because frozen | same | original | = |
| Calibration of gamma | 20 updates, then every 50, ratio 0.5, bounds 2 and 10 | same functions, on a base that is never updated | same | original | = |
| Warm-up, ramp, penalty | 15 %, 5 %, from 20 %, ramp 5 % | same | 20 %, 10 %, from 30 % (mine: 10 epochs cannot be divided) | 15 %, 5 %, from 20 %, ramp 5 % | = |
| Optimiser | AdamW 3e-4 (1e-4 on MM-IMDb), decay 1e-4 | AdamW 1e-3, decay 1e-2 (V1) | 3e-4, 1e-4 | 3e-4, 1e-4 | = |
| Learning-rate schedule | cosine per epoch | constant (V1) | cosine | cosine | = |
| Gradient clipping | none on images | none | none | none | = |
| Batch | 128; 64 on MM-IMDb | 16 (V1) | 64 | 64 | = MM-IMDb |
| Batch normalisation | none (TriFeature) | pretrained statistics, frozen | same | pretrained statistics fixed, weights trained | N, see below |
| Dropout | none on images | off | off | off | = |
| Output given to the heads | divided by its norm | raw (V1); standardised in 87b | divided by its norm | divided by its norm | = |
| Heads | d - d - 128 | d - 128 - 64 (V1) | d - 128 - 64 (V1, missed) | d - d - 128 | = |
| Augmentation | of each dataset | V1 | V1 | V1 | N |
| Precision | 32 bits, TF32 in convolutions (TriFeature) | the same | bfloat16 (mine) | the same as the original | = |
| Representation | [r1, u1, r2, u2] | 64 selected values, shared heads averaged (V1) | four heads | four heads, 512 values | = |
| Choice of the preference | validation data | the reported scores (V1) | - | nested, never on the scored subjects | = |
| CLUB | none | none | none | none | = |

**Batch normalisation.** In training mode, one batch holds 2 to 5 preferences, and their statistics would be mixed: one preference would change the output of another, and evaluation would use averages belonging to none of them. With fixed statistics each layer is the same affine map for all preferences, in training and in evaluation. The pretrained statistics no longer describe the activations once the weights move; the trained scale and offset can compensate.

**Precision.** The normalised tractography output varies between subjects by 0.018, against 0.87 for folding, so rounding matters there. Relative error of the gradient on the shared tractography adapters against full 32 bits: bfloat16 convolutions 45 %: rejected. PyTorch default (TF32 in convolutions), used by the original TriFeature runs: 7.5 %, which is 0.5 % of the variance between mini-batches, and at most 0.04 % for every other group of weights: used. The four Exp92 pilots used bfloat16 throughout, where rounding reaches 17 % of the differences between subjects: **their tractography results are not reliable**. They are kept as historical pilots.

Exp87, Exp87b and V1 are kept as historical controls under the name "hybrid".
