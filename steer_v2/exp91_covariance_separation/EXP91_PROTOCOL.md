# Exp91 protocol: covariance separation diagnostic

Fixed and committed on 2027-01-01, before any overlap, correlation or gradient of this experiment was computed. No representation is trained and no weight is changed. Training experiments that are running are not touched. The factorial training experiment described at the end is NOT launched.

## Question
54E moves variance between factors but does not separate their subspaces (Exp89). Would a penalty on the overlap of the predictable and the residual covariance be justified, estimable without labels, and useful beyond the shares B/V and W/V?

    omega(B, W) = tr(Sigma_B Sigma_W) / (||Sigma_B||_F ||Sigma_W||_F + eps)

## Data and models
TriFeature, P, A1, 54E (seeds 42, 43, 44), all 16 preferences for A1 and 54E, P at its only preference; FactorCL and CoMM where a modality output exists. Stored outputs, each block with unit norm (Exp89). Representations: h1, h2 primary; r1, r2, u1, u2, [r1,r2,u1,u2], [h1,h2] secondary. Controls of Exp89/Exp80: standardised columns, and centred with unit rows. Held-out 3,000 images (complete 15 x 10 x 10 design, two images per cell) for the truth; the 200 test images are reported with their uncertainty. For concatenations only the label-based overlap is defined (no single reference).

## 1. Truth (labels)
Each cell of the design has two independent images, so the 3,000 images give two complete designs a and b. For every effect e in {S, D, T, SD, ST, DT, SDT}: Sigma_e = symmetric part of mean(f_e^a f_e^b'), unbiased without any correction; residual Sigma_0 = half the covariance of the difference of the two images.
- Sigma_B = Sigma_S; Sigma_W = the sum of all the others. tr(Sigma_S), tr(Sigma_W) must reproduce the shares of Exp89.
- omega uses the positive part of Sigma_B. Finite-sample bias: omega on halves of the images against the whole.
- **Who makes the overlap?** tr(Sigma_S Sigma_e) / tr(Sigma_S Sigma_W) for own private factor, other private factor, interactions, residual.
- Also: absolute overlap tr(Sigma_B Sigma_W), principal angles and projection overlap between the 14 shape directions and the 9 directions of the own private factor, effective ranks, traces, spectra.

**References.** (i) Haar rotation of Sigma_B, same spectrum: expected omega = sqrt(PR_B PR_W)/p (Proposition in the report), PR = participation ratio. (ii) Random labels: between-covariance of 15 random groups, the chance level of Exp89; only drawn inside the variation that the representation has. (iii) Shuffled reference. (iv) Oracle neighbours.

## 2. Estimators without labels
Reference: shared head of the other modality at the centroid, soft neighbours of 54E (effective number 1/16 of the batch). Every estimator is a pair of matrices (M_B, M_W) acting on the rows: Sigma = H' M H / n. The same pair with a Gram matrix K gives the RKHS version; the kernel is that of 54E.

| Name | M_B, M_W | Positive | Sums to Sigma_V |
|---|---|---|---|
| smoother | P'JP, (I-P)'J(I-P) | yes | no: the cross term is measured |
| graph | (P+P')/2 - O, I - (P+P')/2, O = uniform on other images | B no; W only if P is doubly stochastic | yes, and the traces are exactly the B, W, V of 54E |
| graph, positive part | eigenvalues below 0 removed | yes | no |
| projection | orthogonal projector Q on the eigenvectors of (P+P')/2 with eigenvalue above 1/2 (the closest projector in Frobenius norm), and I - Q, centred | yes | yes |
| projection, corrected | Sigma_B - (q-1)/(n-q) Sigma_W, positive part | yes | up to the correction |
| cross-fitted | (Pa'JPb + Pb'JPa)/2, neighbours split in two random halves; W = V - B | no, then positive part | yes before the positive part |

Batches of n = 64, 128 (training size), 256, 512, 1,024 and 3,000 images; neighbourhood 1/64 to 1/4; corruption of the oracle and of the learned neighbours, random or sharing the private factor, 0 to 100 %, as in Exp83. Scores: absolute error, Pearson and Spearman over the 16 preferences inside each seed and encoder, agreement of seeds.
**Choice of the estimator:** highest mean Spearman with the truth at n = 128 on seed 42 (A1 and 54E, both encoders). It is then judged on seeds 43 and 44. All estimators are reported.

## 3. Accessibility
Units: preference x seed, separately for model and encoder; h1 and h2 primary. Outcomes: linear probe accuracy on the 3,000 images at 100 % and 5 % of the labels (Exp83 D), Fisher ratio and margin (Exp89), shape read in u1 and u2, effective rank, mean cosine.
Explanatory models: (1) share of shape, (2) omega, (3) both; linear, standardised inside the training part. **Out of sample: fitted on two seeds, tested on the third**, and also preferences left out by blocks (the five levels of lambda_R). Score: R2 out of sample, with one intercept per seed removed (within-seed variation only). Secondary: the same with the factor's own share added to (1) and (3). Duplicates Exp89? Correlation of omega with the overlaps already published there. Dependence between preferences: intervals from the three seeds, never from the 48 points. No causal reading.

## 4. Gradients (Jean Zay, one GPU, no optimiser)
Checkpoints A1, 54E (16 preferences), P (centroid); three seeds; training batches of 128 images with two augmented views, as in training. At the encoder output, in the base, in the R and in the U adapters: penalties graph, projection, projection in the RKHS, each with learned and with oracle groups; the share B/V of 54E; L_R; L_U. For every pair, the cosine on the same batch and between batches. Time and memory. eps from 0 to large.
**First-order effect without any step.** For a quantity q measured on other, held-out images: change of q per unit step along -grad(L) = - <grad q, grad L> / |grad L|. Quantities: true overlap, share of shape, share of the own and of the other private factor, total variance, participation ratio, shape-own overlap.
Virtual steps on copied representations: small steps, then a long descent on free vectors, to see what the penalty does when nothing restrains it (rotation, loss of a component, loss of rank).

## 5. Decision rule
Each condition is judged as written, for h1 and h2; "supported" = same sign in the three seeds and 95 % t interval over seeds without zero.

| | Condition for GO |
|---|---|
| G1 | the statements needed are proved, and no counterexample destroys the intended use |
| G2 | chosen estimator, n = 128, seeds 43 and 44: Spearman with the truth at least 0.8 in each of A1 and 54E x encoder 1, 2 (mean of the two seeds), and mean absolute error below half the range of the truth over the preferences |
| G3 | room: at the centroid and at the own private vertex of 54E, the labelled private factor makes at least 25 % of the numerator, or omega exceeds reference (ii) |
| G4 | adding omega to the share raises the out-of-sample R2 by at least 0.05 for the own private factor in both encoders of 54E, at 100 % or 5 % of the labels, with a lower omega going with a higher accuracy |
| G5 | cosine learned-oracle at least 0.5 in the base on average, positive in all seeds; gradients of two batches agree (cosine above 0.2) |
| G6 | the first-order effect on the own private share is not supported negative at the own private vertex, and the descent does not lower the participation ratio or one of the two traces by more than half |

GO only if all six hold. Otherwise NO-GO, with the conditions that failed. The numbers 0.8, 25 %, 0.05, 0.5 and 0.2 are conventions fixed here, not theory.

## Predictions
1. The residual, not the private factor, makes most of the numerator (below-chance overlap of the labelled factors in Exp89).
2. The plain estimators are biased upward when the share of shape is small, because B then contains a part of W; the ranking is worse in 54E than in A1.
3. omega adds little to the shares for the private factor.
4. Projection and oracle gradients agree (above 0.5); the gradient of omega is not parallel to that of the share.
5. At a private vertex, lower omega makes shape cleaner, which is against the purpose of that vertex.

Exploratory results added later will be marked as such.

## Additions after the protocol was fixed (2027-01-01, same day)
The six conditions, their thresholds and the rule that chooses the estimator were not changed. The verdict was NO-GO, with G2, G5 and G6 failing, both before and after these additions.
1. The first gradient run held the estimators graph, projection and projection corrected, but not the positive-part version that the rule of section 2 then selected (graph+). The gradients were recomputed on the same batches with graph+ added (analytic gradient, checked numerically). G5 and G6 are judged on graph+.
2. The virtual descent was rerun with graph+ added, 200 steps instead of 400, and a line search that accepts only steps lowering the objective: the first fixed-step version could overshoot. The variant with free row norms was dropped.
3. Exploratory, not part of the rule: effective rank as a competitor of the overlap in section 3, the same analysis without the preferences where shape exceeds 90 % of the variance, and a simulation of the accuracy of the label-based truth when shape holds under 1 % of the variance.
