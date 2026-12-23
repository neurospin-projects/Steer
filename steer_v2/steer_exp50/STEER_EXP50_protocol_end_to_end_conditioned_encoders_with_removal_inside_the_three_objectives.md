# STEER_EXP50 protocol: end-to-end conditioned encoders with removal inside the three objectives

Written before any result. Seed 42 is a pilot. Runs: `steer_exp50_A_s42` (control), `steer_exp50_B_s42` (updated STEER).

## 1. Question

Can one training run, from scratch, give encoders whose accessible information follows the preference **and** four selective heads?

## 2. Method

| Part | Choice | Origin |
|---|---|---|
| Conditioning | rank-4 R and U adapters in conv1-5 and the last layer of each AlexNet, adapter learning rate x10 | Exp27 D |
| Preferences | all 15 grid preferences at every update, PaLoRA annealing | Exp27 D |
| Routing | L_R: bases, R adapters, r1, r2. L_U1: base M1, U adapters M1, u1. L_U2: base M2, U adapters M2, u2 | Exp27 D |
| Sizes | encoders 256; heads 256 -> 256 -> 128 | Exp48 F |
| Acquisition | cross-modal InfoNCE; conditional SimCLR; mined partner for u1 | Exp48 F |
| Removal | D_W(r1), D_W(r2) in L_R; D_B(u1) in L_U1; D_B(u2) in L_U2 | Exp51BAL |
| Kernel | half Gaussian mixture, half squared polynomial (**provisional**: Exp51BAL has no results yet) | Exp51BAL B |

Nothing is frozen or pretrained, and CLUB is absent. A penalty belongs to its objective: it has the same preference weight and the same routing, so it also trains the encoder. The control A measures the penalties without applying them; everything else is identical, including the random streams.

**Four choices the request left open**

1. *Detached shared representations at the centroid* set both the groups and the weights of the negatives, so all preferences compare the same images in the same way. At a pure unique preference, the R adapters are off and r is not trained.
2. *Small-batch estimate.* Exp51BAL used 1,920 cached samples; here only the 128 pairs of the batch carry gradient. Its formula would then find group structure even in random groups (+0.09 in our check) and would work against the augmentation positives. We use the same decomposition without pairs of the same image; random groups then give 0.
3. *Balancing.* As in Exp51BAL: coefficient = 0.5 x median acquisition gradient / median removal gradient, both on the head parameters and summed over the 15 preferences; 20 calibration updates, then an update of the coefficient every 50; at most x2 per change and x10 of the first value. The resulting strength inside the encoder is not controlled, only logged.
4. *Bandwidths:* median squared distance of each head at the centroid, recomputed with the groups.

## 3. Schedule (200 epochs, 3,600 updates)

| Epochs | What happens |
|---|---|
| 1-30 | Preference conditioning, ordinary contrastive learning |
| 31-40 | Conditional negatives and mined partners ramp in |
| from 40 | Groups recovered every 10 epochs by k-means, K chosen by the silhouette, no labels |
| start of removal | First recovery where r1 and r2 give the same K and agree (adjusted Rand index >= 0.8); 20 calibration updates, then a 10-epoch ramp |

The start rule matters. In a short test that forced an early start, wrong groups confirmed themselves: the penalty merged shapes (10 -> 5 groups) while r1-r2 agreement rose. The agreement with the true shapes is logged to detect this, and is never used in training. If the rule is never met, no penalty runs and B says nothing about removal.

## 4. Evaluation

Ten preferences: 3 vertices, centroid, 3 points halfway from the centroid to a vertex, 3 edge midpoints. Held-out 3,000 (primary) and test 200, linear (primary) and MLP probes.

- **Refitted probes** at every preference: is the information there?
- **Fixed probes** (fitted at the centroid; or on images spread over the 10 preferences): is it readable in the same way?
- Unwanted factor in each head: whole head, main directions and tiny directions (variance below 1e-4); the highest reading counts.
- CKA between preferences, rank correlation with the preference, fresh-critic dependence, effective rank, retrieval.
- In training: removal / acquisition gradient strength in heads and encoder, cosines between objectives, collapse.

## 5. Decision rules

| Rule | Condition |
|---|---|
| Steering, for deformation in h1 and texture in h2 | refitted probes, own vertex minus centroid: linear held-out >= +5 points, and MLP and test both positive |
| Clean head, at the centroid **and** at its own vertex | highest reading <= 20 for both probes, **or** MLP at least 10 below A with linear not more than 3 above A |
| Wanted factor kept | each probe at most 3 points below A, at the centroid and at the own vertex |
| **Success of B** | both factors steer, four clean heads, four wanted factors kept |

"Near chance" and "reduced" are reported separately. A clean head is not called disentangled from one probe family alone; the fresh critics must agree. A change in CKA without a change in probe accuracy is not steering.

**B is also compared with A**: if A steers as much as B, the steering comes from the conditioning, not from removal. If the unique vertex wins only because the shared vertex loses information, the own-vertex-minus-centroid rule fails, as it did for Exp27 D.

**Known risks.** (i) D_B(u) reaches the shared base encoder and may remove shape that L_R needs; the cosines and shape in h and r will show it. (ii) Exp27 D used encoders of 512 and heads of 256, and reducing its heads to 64 cost 10 points of deformation; 256/128 has not been tested with conditioning. The reference for B is A, not Exp27 D. (iii) One seed cannot separate small differences; other seeds follow only after discussion.
