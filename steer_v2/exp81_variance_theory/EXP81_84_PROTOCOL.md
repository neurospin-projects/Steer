# EXP81 to EXP84 protocol: what does the variance decomposition of 54E estimate?

Written on 2026-12-26 before any score of these experiments. 54E frozen, no SSL training, no change of architecture. Existing checkpoints only.
EXP81 theory, audit, literature. EXP82 latent-variable simulation (experiment C). EXP83 TriFeature: oracle (A), corruption (B), accessibility (D). EXP84 four datasets (E).

## Predictions fixed before the scores
Notation: phi feature map of the kernel k, k(h,h) = 1, 0 <= k <= 1; M(s) = E[phi(H)|S=s]; m(c) = E[phi(H)|C=c]; p row-stochastic weights; delta = weight on neighbours with another shared factor; K equally frequent classes.

- T1. B/V as implemented is the graph estimator of Deb, Ghosal and Sen with soft weights. It targets the variation *predictable from the reference C*, not from S.
- T2. Bias of W given the references: 1/2 mean_i sum_j p_ij |m(c_i) - m(c_j)|^2 (smoothing, >= 0) + 1/2 (mean_i |m(c_i)|^2 - sum_j q_j |m(c_j)|^2) (unequal use of the samples, q_j = mean_i p_ij). The neighbourhood is a fixed fraction of the batch: the smoothing term does not vanish when the batch grows.
- T3. W_C - W_S = E Var(E[phi|S,C] | C) - E Var(E[phi|S,C] | S): insufficiency minus leakage. If H is independent of C given S, the second term is 0 and B_C <= B_S.
- T4. Wrong neighbours drawn at random from the other classes: B_delta = B (1 - delta K/(K-1)), a linear loss; the expected gradient keeps its direction until delta = (K-1)/K and reverses after. Worst case for any contamination: |W_delta - W| <= delta.
- T5. Wrong neighbours sharing another factor T independent of S: B_delta = (1-delta) B_S + delta B_T. The gradient rotates.
- T6. S and U independent, any kernel: V = V_S + V_U + V_SU, B_S = V_S, W_S = V_U + V_SU. W is an upper bound of pure unique variation. V_SU = 0 for a linear kernel and an additive representation, in general not for our kernel or after L2 normalisation.

## EXP82
Implemented estimator, n = 128, effective neighbours n/16, 200 repetitions. Truth: analytic (linear) or Monte Carlo with 200,000 conditional pairs. Shares 0, 10, 25, 50, 75, 90, 100 %. Factors changed one at a time: reference noise, private variation of the reference, corr(S,U1), corr(U1,U2), nonlinearity, interaction, L2, neighbourhood fraction, n, dimension.
"Recovered": absolute error of B/V below 0.05 (a description, not a test).

## EXP83
P, A1, 54E, Exp70, Exp71; seeds 42 to 44; 16 preferences; held-out pairs, batches of 128 pairs with two views.
- A. Neighbours: learned (as in 54E), true shape, random (learned weights of another image), own private factor, private factor of the other modality. Kernels: linear, Gaussian, squared, composite. Primary: composite on normalised outputs. Oracle: (i) exact within-shape variance over all held-out images, (ii) same graph estimator with perfect neighbours.
- B. Corruption 0, 5, 10, 20, 30, 40, 50, 75, 100 %. Two kinds: random other shape; other shape with the same private factor. Size and weights kept. Gradient on the parameters of the encoder. Reference levels: oracle gradients of two different batches, learned and random neighbours.
- D. Linear probes per encoder and head, 5 % and 100 % of the labels, accuracy, cross-entropy, margin. Correlation over 16 preferences within each seed, then the range over seeds. Preferences are not independent samples: no p-values over preferences.

## EXP84
TriFeature, MM-IMDb, MOSEI, AV-MNIST. Label-free proxies: retrieval between modalities, B/V with learned minus random neighbours, stability of neighbours over seeds, over views and between modalities, effective rank, concentration, stability of the penalty gradient, sensitivity to corruption. MOSEI: same measures after control of sequence length. Four datasets: no causal claim, no test.

Labels are used for diagnosis only. Negative results are reported.
