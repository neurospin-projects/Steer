# EXP55 protocol: downstream use of one frozen STEER model through preference-specific linear probes on concatenated representations

Written 2026-12-24. **Order of events, stated openly:** the first table (100 % of labels, two concatenations, vertices and centroid) was computed and seen before this text was finished. The selection rules, label budgets, comparisons and statistics below were fixed before the other results were read.

Evaluation only. No encoder or head is trained. Seed 42 is the matched comparison. **Everything is exploratory:** the same held-out images were used in earlier experiments of this project.

## Data

Trifeature V2, clean images. Probe training 2,400 pairs, validation 200, test 200, held-out 3,000. The four sets do not overlap. Held-out is the main score; the test set is always given next to it (its standard error is about 3 points).
Tasks: shape (15 classes, chance 6.7 %), deformation (10, chance 10 %), texture (10, chance 10 %).

## Models

| name | role | comparison |
|---|---|---|
| P | plain joint encoder, same objectives, no preference | strictly matched |
| S | specialists: encoder 1 trained by L_U1 only, encoder 2 by L_U2 only | strictly matched |
| A1, C1, 54E, 54B | STEER without removal, with head removal, encoder removal, both | strictly matched |
| F | Exp48 F, fixed centroid objective, continued from a 30-epoch start | contextual |
| V20 | earlier STEER reference (512-d encoders, 256-d heads), 3 seeds | contextual |
| SimCLR, CLIP, CoMM, FactorCL | trained baselines of Exp30, 3 seeds each | contextual |

Strictly matched: same start weights, data, number of updates, dimensions (256/128) and losses. The baselines share data, augmentations, number of updates, splits and probes, but have their own objectives and larger representations: SimCLR, CLIP and FactorCL 1,024, CoMM 512. No trained baseline has 256-d encoders: this is a **missing** comparison. Numbers published by their authors use other data and are not compared.
S has no shape specialist. Its shape score is not a specialist score.

## Representations

h1, h2 (256), r1, r2, u1, u2 (128), and concatenations. Primary: **encoders** [h1, h2] and **heads** [r1, u1, r2, u2], both 512-d. All heads are used at every preference, without weighting by the preference.
Order: block as returned by the model -> L2 normalisation per block -> concatenation -> standardisation of each feature, fitted on the labelled training images only -> classifier.

## Probes

Logistic regression, C in {0.01, 0.1, 1, 10}, at most 1,000 iterations, the settings of the earlier experiments. MLP (one hidden layer of 256, early stopping on validation) is secondary.

## Preferences

The 15-point simplex grid (step 1/4) and the exact centroid: 16 points.

- **A, centroid.**
- **B, intended:** R for shape, U1 for deformation, U2 for texture.
- **C, global:** one point with the best mean validation score over the tasks.
- **D, task-selected:** the point with the best validation score for that task.

For each point C is the best validation accuracy (ties: smallest C). Between points, ties in validation accuracy are broken by the lower validation loss. Test and held-out labels are never used. An oracle on held-out is reported only as an optimistic bound.
The selection code reads only validation scores and task names. The intended map is used by setting B only.

## Label budgets

1, 5, 10, 25 and 100 % of the 2,400 pairs: 24, 120, 240, 600, 2,400 images. Nested, close to balanced per class, the same images for all models, preferences and representations. Five subset seeds below 100 %.

- **Main reading:** the 200 validation labels are used by every method to choose C, and by STEER also to choose the preference. So the true budgets are 224, 320, 440, 800 and 2,600 labels. No method gets more labels than another, but STEER makes more choices with them.
- **Strict reading (5 and 10 %):** no validation labels. C and the preference are chosen by 5-fold cross-validation inside the labelled images, then the probe is refitted on all of them.

Change made during the run, before any strict result was read: the strict reading was planned for 25 and 100 % too, but the cross-validation was too slow there (about 10 minutes per model) and was dropped.

At 1 %, shape has only one or two images per class.

## Statistics

Differences in points, with 95 % paired bootstrap intervals over the held-out images (10,000 draws, same images for both sides). For several subset seeds the score of an image is averaged over the seeds, and the spread between seeds is given separately. Intervals describe the images, not the training seed: with one training seed no claim about the method in general is possible. No correction for the number of comparisons.

A difference is called **clear** only if the interval excludes 0, the test difference has the same sign, and it is at least 1 point. Otherwise it is "not clear".

## Normalisation check

All steer blocks already have length 1, so "as returned" and "per-block normalisation" are the same for them. The informative check is the same probe **without** feature standardisation (C from 1 to 1,000). There, small directions stay small.

## Not done

Real data (the acquisition pipeline must be repaired first). PCA versions (optional diagnostic). New training.
