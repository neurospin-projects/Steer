# STEER_EXP50_CD protocol: continuous conditioning (C), then independent head specialization (D)

Written before any C or D result. Seed 42. Code: `steer_v2/steer_exp50/` (`conditional.py`, `train50c.py`, `train50mbc.py`, `monitor50.py`, `pca50c.py`, `pca50mbc.py`, `analyze50c.py`, `analyze50mbc.py`). A and B are the existing runs, unchanged and not retrained.
This replaces `steer_exp50_heads` (fixed bandwidth, extra head-only pass at the centroid), which is not one of the variants below.

## 1. Two questions, one change each

| variant | removal | condition of the removal | heads | comparison |
|---|---|---|---|---|
| A | none (measured only) | k-means groups | preference-weighted | |
| B | Balanced B | k-means groups | preference-weighted | |
| C | Balanced B | **continuous neighbourhoods** | preference-weighted | B vs C: is the reference better, is the removal better, is the wanted information kept? |
| D | Balanced B | continuous neighbourhoods | **equal weight over active preferences** | C vs D: are the heads selective at the centroid, and does the encoder still steer? |

Everything else is that of B: random initialization, encoders and heads (Trifeature 256 / 128; MOSEI multitask and UR-FUNNY 40 / 64), acquisition losses, 15 PaLoRA preferences, exclusive routing, mined positives on Trifeature only, optimizer, budget, Gaussian-polynomial kernel, target 0.5 for removal / acquisition, coefficient rule (20 measuring updates, then every 50; change at most x2 per step, total x10). No added loss, critic, network or noise.

## 2. Continuous conditioning

For the heads of one modality, c = r of the **other** modality at the centroid preference, detached. In a batch of 128 images (two views, 256 rows):

- p_ij proportional to exp(-|c_i - c_j|^2 / (2 s_i^2)); zero between two views of one image; rows sum to 1.
- **Bandwidth without labels:** s_i is found by bisection for every row so that the effective number of neighbours 1 / sum_j p_ij^2 is 1/16 of the other rows: 15.9 of 254, about 8 images. No neighbourhood can be a singleton or uniform, by construction.
- V = 1 - mean K (total), W = 1 - mean_i sum_j p_ij K_ij (within), B = V - W (between).
- Shared heads minimize D_W = W / V, unique heads minimize D_B = B / V.

If p is constant inside hard groups, W is exactly that of variant B. The removal starts where it started in B (Trifeature: epoch 40, update 720; real data: 20 % of training), without any test of group agreement.

A guaranteed neighbourhood size does not make a neighbourhood meaningful: its quality is reported separately (overlap of the neighbourhoods of the two modalities, against its chance value; Trifeature also: weight on images of the same shape, label used for the report only).

## 3. Gradient routing of D

- Encoder: for each preference, lambda_o / 15 x (acquisition + coefficient x removal), as in C.
- Heads: the same objective with weight w_o at each of the n_o sampled preferences where lambda_o > 0 (10 of 15), and zero elsewhere. w_o = (sum of lambda_o / 15) / n_o = 1/30, so the total weight, 1/3 per objective, is that of C.
- The gradient of the heads does not enter the encoder. Heads do not receive the preference. No pass at the exact centroid: it is not a sampled preference.
- Head coefficients follow the same rule, on the gradients the heads receive. Encoder coefficients follow the rule of C.
- Real data clip the gradient norm at 1. In D the clipping factor is computed from the gradient that C would clip, so that the head weights cannot change the encoder step.

Equal total weight does not mean equal gradient norm: gradients of different preferences can add up more or less. Both norms are logged.

## 4. Monitoring and evaluation

Live: TensorBoard and one CSV per run; progress and estimated end; weights every 5 %. Quick validation at 10, 20, 30, 50, 75 and 100 %, just before the removal, just after it starts and at its full strength. **It uses validation data only** (Trifeature: 200 pairs, standard error about 3 points: for following, not for conclusions). Test data are read once, on the final model.

Final, Trifeature: encoders and four heads at 10 preferences; linear and MLP probes, refitted and fixed; whole heads, main and tiny directions; effective rank; fresh critics; steering of the encoder. Final, real data: acquisition losses over preferences, prediction of u from r of the other modality, CKA between vertices, tasks and their span, neighbourhood quality, gradient conflicts.
PCA (99.5 %), all data sets: fitted on training data without labels, one basis per head for all preferences (r1 and r2 share one). Before and after are reported separately. A, B, C and D get the same treatment.

## 5. Reading, fixed now

Trifeature, held-out 3,000 (the 200 test pairs are reported next to it). "Unwanted" is the highest reading over the whole head, its main and its tiny directions, also in PCA coordinates when available.

- **Reduced:** MLP at least 10 points lower and linear at most 3 points higher than the reference. **Near chance:** both at most 20 %. **Kept:** wanted factor at most 3 points lower, both probes.
- **B vs C:** continuous conditioning helps if at least one head is reduced at the centroid or at its own vertex, none is worse by 10 points (MLP), and all wanted factors are kept. Reference quality is a separate answer: weight on the same shape, continuous in C against groups in B.
- **C vs D:** success if all four heads are reduced or near chance **at the centroid** with the wanted factor kept, and the encoder steering is maintained (gain of the own vertex at most 3 points below C, span at least 80 % of C, for deformation and texture).
- An encoder steers a factor if own vertex minus centroid is at least +5 points (linear, held-out) and positive for the MLP and on the test pairs.

Real data (no factor labels): shared information in u is **reduced** if the R2 of predicting u from r of the other modality is at least 25 % lower, linear and MLP (and at least 0.02 in the reference). C helps if u1 or u2 is reduced at the centroid or its own vertex, none increases by a third, no own-vertex loss is more than 5 % higher, and no task loses more than 1 point. An objective steers if the gain of its own vertex exceeds 2 seed standard deviations and the rank correlation exceeds 0.5.

"Removed" is used only if linear probe, MLP probe and fresh critic all fall. A lower penalty or a lower contrastive loss alone is not evidence of disentanglement.

## 6. Limits known in advance

- One seed: differences of a few points are not conclusive.
- The estimate of B has a finite-batch bias: -7 % at 128 images against 2,048 in the simulated case; V and W below 1 %.
- When c carries no information on u, D_B fluctuates around zero and can be negative. Then the balancing rule can raise the coefficient up to its cap, on noise. The values with shuffled references are logged next to the true ones.
- **MOSEI multitask has no data augmentation in this code:** both views are the same input and differ only by dropout. This holds for A, B and all earlier STEER runs on it, and C keeps it. Its unique objectives are therefore very easy (losses near 0.05), which limits what they can teach.
- UR-FUNNY has about 1,000 test pairs: 2 standard errors are about 3 points.

## 7. Launch plan

Now: Trifeature C and D, UR-FUNNY C, MOSEI multitask C. Prepared, not launched: UR-FUNNY D and MOSEI multitask D.

## 8. Checks before launch

All passed: exact equality with the penalty of B for hard groups; V = W + B and W by an explicit loop; rows sum to 1; 15.87 to 15.88 effective neighbours for clustered, spread out, nearly collapsed and outlier conditions; shuffled references and unrelated variables give B = 0 on average (-0.0007 and 0.0000, against 0.268 with the true reference); finite differences; the gradient of C and D equal to the objectives written by hand; identical encoder gradients in C and D; zero gradient in heads of weight zero; clipping. Short trainings of C and D on Trifeature and UR-FUNNY and of C on MOSEI, one interruption and continuation, PCA, evaluations and tables ran to the end.
