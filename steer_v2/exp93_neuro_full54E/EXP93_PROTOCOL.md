# Exp93 protocol: full STEER V2 (Exp54E) on neuroimaging, five tasks

Requested by the user on 2027-01-02. Written before any training of this experiment. Audit: `EXP93_audit_*.md`. All earlier neuroimaging scores (V1, Exp87, 87b) were known.

## Models
| Name | Configuration | Seeds |
|---|---|---|
| **A, main model** | 54E, rank 4, scale 2, both encoders trained | 42-46 |
| B | the same, rank 8, scale 2 (more directions, same multiplier) | 42-46 |
| A1 | A without the variance penalty | 42-46 |
| P | no adapters, centroid, same start, losses, optimiser and budget | 42-46 |
| C, only if needed | rank 16, if the effective rank of the updates of B fills more than 90 % of the available rank in most layers | 42-46 |
A is the reference whatever the losses or the scores. B cannot replace it. No seed is dropped.
Other references: both pretrained encoders, alone and concatenated; GMC, CoMM, FactorCL, CLIP.

## Data
UK Biobank, left central sulcus region. 7,000 test and 5,000 validation subjects drawn once (`split93.py`), never used in this training; about 24,900 training subjects. 2,000 of the validation subjects monitor the self-supervised losses. Limits: the two encoders were pretrained earlier on UK Biobank images without labels, perhaps including test subjects; kinship is not available.

## Duration
40 epochs of about 388 updates: 15,500 updates, 1.0 million subject presentations (TriFeature 3,600 updates from random weights, MM-IMDb 24,300). Penalty from epoch 8. The checkpoint is always the last one.
Check with A, seed 41 (never reported as a result), 20, 40 and 80 epochs. Measure: mean over L_R (C, R), L_U1 (C, U1), L_U2 (C, U2) of loss / chance on the monitoring subjects, unweighted, 128 subjects. If 80 epochs improve it by more than 0.02 over 40, all main runs are continued as 80-epoch runs, before any downstream score is read.

## Health, reported for every run, never used to drop one
For each encoder: gradients and updates of base, R and U adapters; rho = |effective update| / |base weight| per layer and preference; output of the update over output of the base; displacement of the base; held-out losses below chance and below their starting value; retrieval on unseen subjects; angular variance and effective rank of h, r and u at C, R, U1, U2 and two edges; V, W, B; gradient norms and cosines; gamma. "Concentrated" = angular variance of h below 0.05 at any monitored preference at the end (TriFeature-like models are above; tractography starts at 0.0003).

## Evaluation
Representation [r1, u1, r2, u2]. Secondary: h1, h2, [h1, h2], each head, [r1, r2], [u1, u2], [r1, u1], [r2, u2]. 15 grid points and the centroid.
| Task | Cohort | Score | Design |
|---|---|---|---|
| Sex | UK Biobank | AUC | probe on training subjects, regularisation and preference on validation, score on test |
| Age | UK Biobank | r | the same |
| Cognition | HCP, unrelated subjects | r | nested cross-validation: official outer folds; regularisation and preference inside each outer training set; age and sex removed with training-fold coefficients |
| Isomap | HCP | r | nested, families kept together |
| Prematurity | ABCD, 33 positive subjects | AUC | nested, stratified, families kept together; age, sex, income and site removed with training-fold coefficients |
Standardisation, confound coefficients, regularisation and preference are estimated without the scored subjects. Same folds for every method and reference.
Preference: (a) chosen for each seed, (b) one for the five seeds (V1 consensus: best mean inner score), (c) regional consensus (all preferences within one standard error of the best; its most central point). Reproducible span, rank correlation between seeds and leave-one-seed-out agreement as before.
Uncertainty: 95 % intervals from resampling subjects and seeds together; paired for differences. "Supported" = interval excludes zero. No correction for the number of comparisons; prematurity is not resolved below about 0.1.
Isomap coordinates were computed from the folding of all subjects together, test subjects included: a limit of the target, equal for all methods.

## Hypotheses on the preferences, fixed now
Isomap: score at U1 above U2, and selected preference with more folding than tractography. Cognition: the reverse. Age and sex: both encoders are informative, tractography more (earlier frozen scores), so no vertex is expected to win and the selected preference should not exclude tractography. Prematurity: no prediction. A failure is reported as such; nothing is changed to obtain the expected preference.
To separate specialisation from preservation: CKA with the pretrained encoder, rho, and the scores of h1, h2 and each head at every preference, on these models and on Exp87.


## External methods (added 2027-01-02, before any result of Exp93)
`base93.py`: CLIP, SimCLR, GMC, CoMM, FactorCL, seeds 42-46, 40 epochs. Same starting encoders (all weights trained), training subjects, augmentations, batch of 64, optimiser (AdamW 3e-4, decay 1e-4, cosine, no clipping) and evaluation as STEER. No setting is tuned for any method, STEER included. Differences from the released code: one token per modality in CoMM; two augmented views instead of clean + augmented in FactorCL; optimiser of STEER for all. If the duration rule extends STEER to 80 epochs, the external methods are extended as well.
Main representation of each method: the one it is published with (CLIP and SimCLR: their two heads; GMC and CoMM: joint; FactorCL: its ten projections). Encoder outputs [h1, h2] are reported beside it for every method.
