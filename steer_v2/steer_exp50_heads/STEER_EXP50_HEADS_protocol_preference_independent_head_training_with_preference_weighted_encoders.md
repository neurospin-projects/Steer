# STEER_EXP50_HEADS protocol: preference-independent head training with preference-weighted encoders

2026-12-24. Trifeature V2, seed 42, pilot. Written before any result. Runs: `steer_exp50_heads_A_s42`, `steer_exp50_heads_B_s42`. Code: `steer_v2/steer_exp50_heads/`; steer_exp50 is not modified.

## 1. Question

In [steer_exp50](../steer_exp50/STEER_EXP50_report_preferences_change_encoder_information_but_not_both_factors_pass_and_removal_works_only_at_the_U2_vertex.md), u2 loses shape at its own vertex (21.5 / 25.9 %) but not at the centroid (94.6 / 93.0 %). Do the heads stay selective at every preference if their training no longer depends on the preference, while the encoders keep the competition that makes them steer?

## 2. Two facts found while preparing this

- **The centroid is never a training preference.** The 15 preferences are the grid of step 1/4, which does not contain (1/3, 1/3, 1/3), and PaLoRA annealing moves the interior ones to the vertices: (0.25, 0.25, 0.5) becomes (0.04, 0.04, 0.93) at 70 % of training. In steer_exp50, both encoders and heads were therefore evaluated at the centroid without having been trained near it late in training. This is a possible cause of the failure there, not a tested one.
- **Continuous conditioning was not in the code for the removal.** In steer_exp50 only the weights of the negatives were continuous; the penalties used k-means groups. It is defined below and used in **both** A and B.

## 3. Method

Identical in A and B, and as in steer_exp50: encoders 256, heads 128 and preference-blind, PaLoRA conditioning and annealing, exclusive routing, acquisition objectives, mining, Balanced B kernel (half Gaussian mixture, half squared polynomial), balancing rule, 200 epochs, all random seeds.

**Continuous conditioning (A and B).** For a head z and the detached shared representation c of the other modality at the centroid, on the batch:

  p_ij proportional to exp(-|c_i - c_j|^2 / (2 m / 16)), zero for views of the same image, rows summing to 1

  V = 1 - mean K_ij,  W = 1 - mean_i sum_j p_ij K_ij,  B = V - W;  D(r) = W / V,  D(u) = B / V

W is the variance of z left once c is known. With hard groups it equals the W of steer_exp50 exactly; B and D differ slightly through V, which averages over pairs instead of groups. If c says nothing about z, B is 0 on average. The width m / 16 (m = median squared distance of c, refreshed every 10 epochs) is the narrowest scale of the existing kernel: no new value is tuned. On trained shared heads it gives about 16 effective neighbours of 254, with 90-94 % of the weight on the same shape (labels used for this check only). The removal starts at epoch 40, as it did in steer_exp50, without a rule on group agreement.

**Gradient routing**

| Parameters | A | B |
|---|---|---|
| Encoders (bases, adapters) | l_o / 15 x (acquisition + c x removal) | **the same** |
| Heads | l_o / 15 x (acquisition + c x removal) | 1 / n x (acquisition + c' x removal), at each preference where l_o is not zero, **and at the exact centroid** |

- n = 11 for each objective: 10 of the 15 preferences, and the centroid.
- **The centroid pass trains the heads only**, on detached encoder outputs. Adding the centroid to the 15 preferences would have changed the encoder objective. It is therefore part of the change tested in B.
- c' is calibrated by the same rule on the gradients the heads receive; c for the encoders stays calibrated as in A.
- Weights that are small but not zero count fully, as requested. Late in training, some active preferences have a weight below 0.01.
- The encoder objective is the same function of the parameters in A and B. The trajectories still diverge, because the encoder gradient passes through the heads.

## 4. Checks before launch

`verify50h.py`, double precision, all pass: the encoder gradients of A and B are identical (difference 0); A equals the preference-weighted objective written by hand; the heads of B equal the equal-weight objective written by hand; a head receives nothing from a preference where its weight is zero; the centroid pass gives no gradient to any encoder parameter; without removal, A equals the training step of steer_exp50. The whole chain, including interruption and resuming, was run on 5-6 epochs; those runs test the code only.

## 5. Evaluation

- **During training, every 10 epochs:** quick linear and MLP probes of both encoders and four heads at the centroid and the three vertices, printed in the log and in TensorBoard. Labels serve this display only. **At epoch 100:** the full evaluation, while training continues.
- **At the end:** the evaluation of steer_exp50 at 10 preferences (new probes, fixed probes, main and tiny directions, critics, CKA), held-out 3,000 and test 200.
- **Removal strength at each active preference:** removal / acquisition gradient in the head and in the encoder, and the gradient applied.
- **Adaptive PCA**, 99.5 %, no labels: one projection per head for all preferences, from the mean covariance over the evaluation preferences where the head is active; one basis for r1 and r2, one each for u1 and u2. Heads are also read in PCA coordinates with all components, because the MLP can find more there.

## 6. Decision rules, fixed now

| Rule | Condition |
|---|---|
| Head clean at a preference | strongest reading of the unwanted factor at most 20 for both probes, **or** MLP at least 10 below A with linear not more than 3 above A |
| Wanted factor kept | each probe at most 3 points below A |
| **Main question** | clean and kept **at the centroid**, head by head |
| All heads selective | clean and kept at the centroid and at the own vertex, four heads |
| Encoder steering maintained | for deformation in h1 and texture in h2: gain from centroid to own vertex at most 3 points below A, and span over preferences at least 80 % of A (new linear probes, held-out) |
| **Success of B** | all heads selective and encoder steering maintained |

The absolute steering rule of steer_exp50 is reported as well. "Reduced" is not "removed": the word removed needs both probes near chance and fresh critics that agree. Differences below 5 points are not interpreted.

## 7. Limits

- One seed.
- B combines equal weights with the centroid pass. If B succeeds, a further run would be needed to separate them.
- A differs from steer_exp50 B only in the conditioning of the removal, so that comparison shows the effect of continuous conditioning, on one seed.
- A head trained at preferences where the encoder barely holds its factor may lose some of that factor.
