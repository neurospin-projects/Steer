# EXP57 protocol: why does 54E need fewer labels? Geometry of the frozen representations

Written on 2026-12-24, before any Exp57 result. Evaluation only: models P, A1, C1, 54E, 54B (Trifeature V2, seed 42), features already extracted in Exp55. The scripts take any model folder, so seeds 43 and 44 can be added.

**Hypothesis (not assumed):** the variance penalty reorganises the geometry, so that the requested factor is easier to read with few labels even if the other factor stays decodable.

What would support it, fixed now:
1. at U1 / U2, 54E has a larger share of variance explained by the requested factor than A1 in the encoder of that modality;
2. the requested factor is readable from fewer principal components in 54E than in A1;
3. the advantage of 54E over A1 at 5 and 10 % labels shrinks to less than half once both representations are whitened. If it does not shrink, the advantage is not a matter of variance scaling.

What would speak against it: the advantage is the same with all labels, or the same after whitening, or is present at the centroid as much as at the vertex.

Rules
- PCA, whitening, scalings and alignments are fitted on the 2,400 training representations, without labels. Dimensions are never chosen with test labels: all sizes are reported.
- Representations: h1, h2, r1, r2, u1, u2 at C, R, U1, U2. The models return unit vectors, so "original" and "L2-normalised" are the same thing here.
- Truncation: first k components and the complementary discarded subspace, k = 4, 8, 16, 32, 64, 128. Two bases: one per preference, and one common to the four preferences.
- Probes: linear (C on the 200 validation images) and MLP, all labels. Few labels: linear, strict 5-fold cross-validation inside the labelled images, five nested subsets. At 1 % (24 images, 10 classes) cross-validation is very noisy; it is reported but not interpreted alone.
- Noise: the same Gaussian noise for every model, relative to the unit norm, in training and test images. It is a diagnostic of scale only. It says nothing about separation of subspaces.
- Alignment: orthogonal Procrustes between the same training images at two preferences, evaluated on unseen images.
- The Exp54 criteria are not changed by anything found here.
- Results on the 200 test and the 3,000 held-out images. Texts separate observations, hypotheses and supported explanations.
