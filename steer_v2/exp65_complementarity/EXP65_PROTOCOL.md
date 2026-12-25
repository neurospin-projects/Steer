# EXP65 protocol: does the second modality add anything? (Stage 4, no training)

Written on 2026-12-25 before any result of this experiment. Encoders are frozen; only linear probes are fitted.

**Models.** Specialists of Exp53 (text encoder, vision encoder), P, A1 and 54E of Exp58 at the centroid, seeds 42-44 (specialists: 42), UR-FUNNY and MOSEI (seven tasks). For the pipelines of Exp64 the SimCLR model gives the two specialists (its encoders share no gradient).

**Conditions**, from text (X = h2, partner = h1), and symmetrically from vision:

| name | partner |
|---|---|
| alone | none |
| paired | the matching embedding |
| shuffled | the same embeddings permuted inside each split (5 permutations) |
| untrained | the matching embedding of an untrained encoder |
| noise | Gaussian with the mean and covariance of the partner on the training split (5 draws) |
| duplicate | X itself |
| raw | the time-averaged input features of the partner |

**Differences:** Delta_raw = raw - alone; Delta_pair = paired - shuffled; Delta_learning = paired - untrained; Delta_noise = paired - noise; also paired - alone.

**Probe rules.** `existing`: rule of Exp58 (each block L2-normalised, standardised on the labelled rows, C in 0.01-10). `wide_C`: C from 1e-4 to 10. `no_block_norm`: standardised only. `block_weight`: the partner multiplied by 0, 0.1, 0.3 or 1 after standardisation. `pca`: the joined features reduced to the dimension of X, directions fitted on the training inputs without labels. Every choice is made by 5-fold cross-validation inside the labelled rows. `existing` is primary.

**Labels:** 1, 5, 10, 25, 50, 100 % (5 subsets); the other probe rules at 5, 10, 100 % (3 subsets, 2 draws). MUsTARD and MOSI from 5 %.

**Decision.** The partner adds paired information for a task if Delta_pair is at least 1 point, its 95 % interval (videos resampled) is above 0, and it is positive in every seed. It adds *learned* information if the same holds for Delta_learning. A gain of paired over alone without Delta_pair is not evidence of complementarity.
