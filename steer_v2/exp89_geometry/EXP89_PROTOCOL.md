# Exp89 protocol: what the variance penalty does to the geometry of the representations (TriFeature)

Requested by the user on 2027-01-01; committed before the computations. No representation is trained. Code: `geom89.py` (measures), `analyse89.py` (tables, tests), `theory89.py` (checks of the propositions), `fig89.py`.

Already known from the same checkpoints, hence not blind: accuracies and landscapes (Exp55/56/69/78), the training estimator of B/V and the share of variance explained by each label (Exp80, 83). New: unbiased factorial decomposition, subspaces, interference, few-label theory and the attribution below.

## Data
Models, seeds 42, 43, 44: P, A1, 54E, FactorCL, CoMM, GMC, CLIP-style, SimCLR (internal diagnostic). A1 and 54E at 16 preferences. Stored frozen outputs of Exp55/56, clean images.
Outputs: four heads [r1,r2,u1,u2] (main), [h1,h2], each block alone, [r1,r2], [u1,u2]; for the other methods their joint output, each encoder, and the heads of FactorCL. Head-level and encoder-level comparisons are kept apart; the other encoders have 512 dimensions per modality, ours 256.
Every block has unit norm, as in the frozen probe. A joined output is divided by the square root of its number of blocks: mean squared norm 1 for every method. "Absolute" variance below is in this unit.

**Design of the labels (audited before choosing the estimator).** Held-out set: all 15 x 10 x 10 = 1,500 combinations of shape, deformation and texture, each exactly twice: a complete balanced factorial. Training set (2,400): every pair of factors exactly balanced. 200-image test set: deformation and texture exactly balanced, shape nearly; most triples absent.

## 89.2 Variance decomposition (ground-truth labels only, no kernel, no neighbour graph: independent of the training estimator)
Held-out set: three-way analysis of variance summed over dimensions. For each of the 7 effects e, with SS_e, df_e and the mean square MS_0 between the two copies of a triple: V_e = (SS_e - df_e MS_0) / N, unbiased under independent images; residual V_0 = MS_0 (size, position, colour and everything not labelled); total V = sum V_e + V_0. Values may be slightly negative and are not clipped. Additivity holds here because the design is balanced; the sum is not forced.
200-image set: one-way unbiased estimates for each factor only, not added up.

## 89.3 Class geometry, for each factor f
Between scatter V_f; within scatter V - V_f; ratio J_f; mean and smallest distance between class centres; margin of the frozen linear probe (distance to the closest wrong boundary); 1- and 10-nearest-neighbour accuracy from the training images; linear CKA with the label kernel; linear discriminant fitted on training images (Ledoit-Wolf) and its ratio on held-out images. Linear probe accuracies: stored scores of the frozen protocol.

## 89.4 Factor subspaces
U_f: first 9 left singular directions of the class means of the TRAINING images (9 for all factors: equal dimension). On held-out images:
- own capture psi_f = V_f(U_f)/V_f; leakage phi_f = V_notf(U_f)/V_notf; in-subspace ratio J_f^sub = V_f(U_f)/V_notf(U_f); interference split into the other factors, interactions, residual;
- overlap O_fg = |U_f' U_g|^2 / 9, principal angles, canonical correlation between the projection on U_f and label g.
Controls: subspaces from permuted labels (chance level given the same spectrum), split-half reliability of U_f. Orthogonality alone is not called disentanglement.

## 89.5 Concentration
Effective rank (definition of Exp80), participation ratio, spectrum, first components, angular variance, mean cosine; norms before normalisation from Exp80. Main measures repeated (i) after standardising each feature with training statistics, (ii) after centring and renormalising each row. Shares and ratios are unchanged by a global scale.

## Attribution (the central question)
Exact identity on held-out images: log J_f^sub = log V_f + log psi_f - log V_notf - log phi_f. Changes from the centroid to the vertex of the factor, and from A1 to 54E at the same preference, are split into these four terms:
A. amplification, D log V_f;  B. suppression, - D log V_notf;  D. less interference by direction, - D log phi_f (and own capture D log psi_f);  C. net separation, the sum.
A mechanism is called present if its term has the same sign in three seeds, and dominant if it is also the largest in each seed. If J_f^sub rises but accuracy does not, the verdict for that factor is F.

## 89.6 Link with accuracy
Per model, seed and factor: Spearman correlation over the 16 preferences between each quantity (V_f, V_f/V, V_notf, J_f, J_f^sub, phi_f, overlap, effective rank, few-label signal-to-noise below, training estimates B/V and W/V) and the accuracy of the frozen probe at 100, 10 and 5 % of labels. Preferences are not replicates: the unit is the seed; mean and the three values are given, no p-value from 16 points. Two controls: correlation after removing, at each preference, the mean over seeds (association beyond the common landscape), and 54E - A1 differences at the same preference and seed. Ranking of quantities: error when a line fitted on two seeds (logit accuracy) predicts the third.

## 89.7 Theory. Predictions fixed before the computations
P1. In a linear additive model with free parameters, the gradient of B/V rescales each factor's loading without rotating it. Hence suppression should dominate and the overlap between subspaces should change little.
P2. With many labels, removing a competing factor helps only if its directions overlap those of the target. With few labels it helps even when they are orthogonal. Hence the gain should be larger at 5 % than at 100 %, where J rises.
P3. The penalty at a unique vertex also amplifies the residual V_0 (it is in W). Hence no gain is expected where V_0, not shape, limits the target.
P4. Few-label signal-to-noise (nearest class mean, m labels per class; D difference of class means, N within covariance): |D|^2 / (2 sqrt((1 + 1/m) D'ND + (2/m + 1/m^2) tr N^2)). It should explain few-label accuracy better than V_f or V_f/V.
Each prediction is reported as confirmed, contradicted or undecided.

## Uncertainty
Mean and standard deviation over three seeds; differences paired by seed with 95 % t intervals. "Consistent" = same sign in three seeds; "supported" = interval excludes zero. Choice of the preference, where one is needed: validation consensus of the frozen protocol; vertices are fixed by design.

## Added after the first look at the results (exploratory, 2027-01-01)
1. Split of the change of the few-label signal-to-noise into signal and noise, with tr N^2 and tr N; absolute changes by component; ratio target / residual.
2. **Post-hoc removal.** At the centroid, the 14 directions of the shape class means (training labels) are projected out of every block, which is then renormalised; the frozen probe is refitted. If this matches the vertex, removing shape is sufficient to explain the gain. It uses all shape labels: a diagnostic, not a competing method.
3. Check of the training estimator against the true shape share (`estimator89.py`).
