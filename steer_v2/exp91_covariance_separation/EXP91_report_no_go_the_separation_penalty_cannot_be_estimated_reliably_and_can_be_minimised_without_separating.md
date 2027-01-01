# Exp91: should shared and residual covariance be pushed apart? NO-GO

Diagnostic on existing TriFeature models (P, A1, 54E; seeds 42-44; 16 preferences). No representation was trained. Full report with proofs, all tables and references: [PDF](latex/exp91_covariance_separation.pdf). Protocol: [EXP91_PROTOCOL.md](EXP91_PROTOCOL.md), committed before any computation.

Candidate penalty: overlap = tr(Sigma_B Sigma_W) / (|Sigma_B| |Sigma_W|), with Sigma_B the covariance explained by shape (shared) and Sigma_W the rest. It is 0 when the two occupy orthogonal directions and 1 when they are proportional.

## Decision
GO needed six conditions. Three fail, so the training experiment is **not recommended and was not launched**.

| | Condition | Outcome | Reason |
|---|---|---|---|
| G1 | mathematics sound | holds, with limits | zero overlap means orthogonal directions, not independence, disentanglement or accessibility |
| G2 | estimable without labels at 128 images | **fails** | ranking good (Spearman .80 to .88), but in A1 the error (.034, .119) exceeds half the range (.012, .010) |
| G3 | room for improvement | holds | the own private factor makes 33 to 65 % of the overlap at the centroid and own vertex of 54E |
| G4 | explains accuracy beyond the share of shape | holds | R2 on a new seed .84 to .93 (deformation), .88 to .95 (texture) in 54E |
| G5 | reliable gradients | **fails** | agreement with the true groups .10 and .06 at R; agreement of two batches .04 and .01 at the private vertices of 54E |
| G6 | no damage, no collapse | **fails** | free descent of the selected estimator: participation ratio falls to .35 and shape grows from 24 to 63 % in A1 encoder 2 |

## Main findings
1. **54E changes the overlap, A1 does not.** A1: .28 to .31 (encoder 1) and .05 to .08 (encoder 2) at every preference. 54E: .18 / .06 at the centroid, .23 / .19 at the own private vertex, .96 / .97 at R, where almost no residual is left.
2. **The overlap is already at or below that of random groups of images** (.30 to .97). In 54E, 47 to 55 % of it at the centroid comes from the unlabelled residual.
3. **The estimator can be gamed.** The residual covariance of the neighbour graph is not positive, so the objective can become negative. Minimising it on free vectors raised the true overlap from .07 to .95 in the worst case (54E encoder 2, centroid). The estimator that cannot be gamed this way is the most biased at the training batch size.
4. **The link with accuracy is an association with limits.** With the estimated overlap the gain in R2 is .04 and .03. Without the preferences where shape exceeds 90 % of the variance, and with effective rank in the model, it is .03 and -.02 (exploratory).
5. **Mostly complementary to the variance penalty** (cosine -.23 to .27 in the trunk), except at the other modality's vertex of 54E, where both are the same (.94, .97).
6. **Originality.** The measure is one minus the correlation matrix distance (Herdin et al. 2005). We found no penalty applying it to the explained and residual covariance of one representation, but the search was limited.

## Shape in the unique heads (54E, 3,000 held-out images, linear / MLP; chance 6.7)
u1 at U1: 57 / 67 %. u2 at U2: 46 / 48 %. A low overlap at a vertex is therefore not disentanglement.

## Recommendations
- Keep 54E unchanged; no separation term in the ICML experiments.
- For the paper: one sentence and one appendix figure. The rest is future work.
- Before reconsidering: a bias-corrected estimator with a positive residual, tested in the same descent; statistics over several batches; no action where shape or the residual holds under about 2 % of the variance.

## Limits
One synthetic data set, three seeds, thresholds chosen by convention. Free descent is a worst case, not a forecast of training. The label-based overlap is .05 to .08 too high when shape holds .3 to .7 % of the variance (54E encoder 2 near U2). Changes made after the protocol are listed at its end; the same three conditions failed before and after them.

## Figures
![Overlap over the preferences](figures/exp91_fig2_simplex.png)
![Gradients](figures/exp91_fig5_gradients.png)
