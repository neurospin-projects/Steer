# EXP51CPT protocol: within-group compactness to make PCA effective on the unique heads

2026-12-24. Trifeature V2, seed 42, pilot. Written before any result on Exp51BAL B. Code: `train51cpt.py`, `pca51all.py`, `bands51.py`, `analyze51cpt.py`.

## Question

The within-group penalty made r1 and r2 store shape in 12-14 strong directions and leave deformation and texture in tiny ones, which PCA discards. In u1 and u2, PCA keeps 90-115 of 128 components and shape stays ([report](EXP51PCA4_report_PCA_on_all_heads_cleans_shared_heads_but_not_unique_heads_and_no_variant_is_selective_in_all_four.md)). Does the same principle, applied to groups of similar deformation (u1) or texture (u2), push shape into directions that PCA discards?

## Configurations

Both start from Exp51BAL B (Gaussian + polynomial). Encoders, r1 and r2 are frozen; **only u1 and u2 are trained**. 1,000 updates, AdamW 3e-4, the same batches, views and samples for both.

- **A:** Exp51BAL B continued: same contrastive objectives, same between-shape-group penalty, same balancing rule. Its removal coefficients resume from their last values, and the cap keeps its first values.
- **B:** A plus, on each unique head,

  D(u) = E over pairs ||u_a - u_b||^2 / (2 V(u) + 1e-6)

V is the total variance of the anchors and partners of the batch, and gradients flow through it. D is 1 for random pairs and 0 if the members of every pair coincide.

**Balancing:** the rule of Exp51BAL, unchanged: coefficient = 0.5 x median acquisition gradient / median compactness gradient, from 20 batches before training, then every 50 updates, at most a factor 2 per step and 10 times the first value. In B, the two added terms can therefore reach the size of the acquisition gradient together; this is a difference between A and B that comes with the added term.

**Difference from Exp51BAL B:** there the shared heads were trained as well; here they are frozen in A and B, as requested. The optimiser state was not saved, so both restart it, with 20 warm-up updates.

## Partners (no labels)

- Existing hand-crafted descriptors of Exp47B: contour residual for deformation, texture statistics of the interior for texture. For each image they give the nearest image in each of the other 14 clusters.
- Partners in the same recovered shape group (Exp48 F, K chosen by the silhouette) are excluded. The **5 most similar** of the others are kept, and one is drawn at each update with a random augmented view.
- An audit with labels gives the precision by number of partners: 79 / 75 / 72 % for u1 and 78 / 75 / 73 % for u2 with 1 / 5 / 8 partners; true shape differs in 99 %. M = 5 was chosen for variety of shapes **after seeing this audit**, so the choice is not fully blind to labels; it was not tuned on any probe result.
- About 25 % of the pairs do not share the unique factor, so D cannot reach 0 without losing that factor.
- **Both descriptors were designed for this synthetic data. This is a proof of concept, not a general method.**

## Evaluation

All four heads of the start, A and B: as saved, in PCA coordinates with all 128 components ("before"), and after adaptive PCA ("after"; 99.5 %, 9,600 training images, no labels, one basis for r1 and r2, one for each of u1 and u2). Linear (primary) and MLP probes of shape, deformation and texture, held-out 3,000 and test 200.

Along the spectrum of u1 and u2: **dominant** components (90 % of the variance), **middle** (90 to 99.5 %), **discarded** (the rest). Also: components kept, precision of the partners, gradient norms and cosines between acquisition, removal and compactness, fresh critics.

## Decision rules, fixed now

Verdicts of the four-head PCA report are unchanged; the start "before" PCA is the reference for u1 and u2. **Near chance:** at most 20 for both probes. **Reduced:** MLP at least 10 points lower and linear not more than 3 higher. **Wanted factor lost:** more than 3 points lower (linear).

- **PCA is effective on a head** if, from before to after, the strongest shape leakage falls by at least 10 points with the MLP, does not rise by more than 3 with the linear probe, and the wanted factor loses at most 3 (linear). This is stricter than the earlier "helps", which u1 met through the linear probe alone.
- **Hypothesis supported for a head** if PCA is effective in B and not in A, and after PCA B is at least 10 points below A (MLP) with the wanted factor kept.
- **Unique head clean** if near chance for both probes with the wanted factor kept.
- Fewer components, or a lower D, without a fall in the MLP reading is not removal.
- Differences below 5 points are not interpreted (one seed).

## Test before launch

The numerical checks pass (`train51cpt.py --verify`): D is 1 for random pairs and 0 for identical ones, equals within-group / total variance for true pairs, its gradient matches finite differences, and the partners respect the rules. The whole chain was run for 120 updates **from other weights** (Exp51KERNEL), because those of Exp51BAL B are only on Jean Zay. That run tests the code and is not a result; the decision rules were coded before it and were not changed after it.

## What could go wrong

- D also lowers instance detail, so acquisition can suffer: watch deformation and texture.
- Compactness can fall by making the wanted factor stronger while shape stays readable from weaker directions that PCA keeps: the bands show it.
- A pair of similar deformation may be similar because of what the descriptor measures rather than the factor itself; the precision by class is reported.

steer_exp50 is not modified.
