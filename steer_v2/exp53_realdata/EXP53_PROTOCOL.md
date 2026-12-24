# EXP53 protocol: can shared and unique information be acquired on UR-FUNNY and MOSEI without the length shortcut?

Written on 2026-12-24, before any Exp53 training. No STEER component in Exp53: no adapters, preferences, variance removal, CLUB or mining. Seed 42. Official splits unchanged.

## Data pipeline (`data53.py`, `enc53.py`; the earlier loaders are untouched)

- Valid positions run from the first word to the end of the stored sequence. Padding is excluded from attention, pooling, normalisation and augmentation. Pooling is the mean over valid positions (before: last position).
- A valid frame whose raw vector is all zero (no face found, unknown word) stays a token with value 0. It receives no noise.
- Each feature is standardised with the mean and SD of the observed training frames, then clipped at 5 SD.
- Views follow CoMM: temporal drop of a fraction U(0, 0.8) of the valid positions, then Gaussian noise. Differences from CoMM: both are always applied (CoMM: each with probability 0.5); dropped frames are masked, not set to zero; one observed frame always stays; the noise is 0.37 SD of each feature. CoMM adds noise of SD 0.1 to raw features: that is 0.37 SD for text, but larger than most UR-FUNNY vision features (median SD 0.002). The choice uses input statistics only.
- All draws are independent between modalities and between views.
- Samples where one modality has no observed frame are left out of training batches (5 % of UR-FUNNY), and kept in every downstream evaluation.

Two sampling modes: STANDARD (random batches) and CONTROLLED (batches of one exact length; the remainder of each length goes to batches of neighbouring lengths). Batch 128 pairs in both.

## Stage A: four runs

`shared_standard` and `shared_controlled` on each dataset. Only L_R. Same architecture, starting tensors, optimiser and number of updates (UR-FUNNY 100 epochs, MOSEI 200).

### Selection of the shared reference (validation split only)

Retrieval of the true partner among 32 candidates of exactly the same length, clean sequences, five fixed draws, both directions. Chance is 1/32 for top-1.

1. Checkpoint of each run: the saved epoch (5, 10, 20, 40, 60, 80, 100 %) with the highest equal-length MRR, averaged over directions.
2. A run **passes** if, at that checkpoint and in both directions, the equal-length top-1 is at least 1.5 x chance, the lower end of its 95 % interval (resampling videos) is above chance, and the equal-length retrieval loss is below ln 32. On MOSEI the negatives must also come from other videos.
3. Among the runs that pass, the one with the higher equal-length MRR is the reference. If they differ by less than 0.005, CONTROLLED is taken.
4. If no run passes on a dataset, Stage B is held for that dataset and the failure is reported.

Retrieval among clips of the same video is reported but is not part of the rule: passing the rule on MOSEI can still mean matching a speaker or a topic.

`length_share` = (L_random - L_same length) / (L_random - L_true). It is called unstable when the denominator is below 0.05.

## Stage B: six runs, only after the review of Stage A

`vision` (L_U1 alone), `text` (L_U2 alone), `joint` ((L_R + L_U1 + L_U2)/3). Trainable encoders start from scratch. The unique losses are conditional from the first update, on the frozen reference of Stage A. Sampling: that of the selected reference.

## Evaluation

- Retrieval and losses as above on validation and test, clean and augmented; length predicted from frozen representations.
- Held-out acquisition losses with native heads, and with heads refitted in a standard way for comparisons between objectives.
- Linear probes with balanced class weights; balanced accuracy, accuracy, macro-F1, AUROC; each MOSEI task separately. Comparisons: raw features, untrained encoders, length alone. 5, 10 and 100 % of the labels, five nested subsets of whole videos.
- Strict budget: 5-fold cross-validation inside the labelled training rows, folds of whole videos.
- Uncertainty: videos are resampled on MOSEI. UR-FUNNY has no grouping variable in the released file, so clips of the same talk may be in one bootstrap unit each; this cannot be corrected.

## Deviation, decided by the user on 2026-12-24 after Stage A was seen

No MOSEI run passed the rule: both failed the loss condition (equal-length loss above ln 32), although their equal-length top-1 was well above chance. By the rule, Stage B was held. The user asked to launch it anyway. The thresholds are unchanged and MOSEI remains recorded as a failure of the rule. Its Stage B uses the checkpoint with the highest equal-length MRR, `shared_controlled` epoch 120, with controlled sampling. Results of MOSEI Stage B must be read with this in mind.
