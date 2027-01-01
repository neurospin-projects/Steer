# Exp88 protocol: preference-specific standardisation of the encoder output on AV-MNIST, MM-IMDb and TriFeature

Requested by the user on 2027-01-01. Written and committed before any training of Exp88. Code: `std88.py` (add-on, no trainer is modified), `check88.py`, `jeanzay/exp88.slurm`.

Question: does preference-specific standardisation let STEER keep its specialisation while preventing the concentration of the outputs and keeping useful information? Objectives unchanged: steering, reproducible preference, better than baselines. No minimum gain over the centroid is required.

Numbering: in this repository Exp86 is the AV-MNIST penalty study and Exp87/87b the neuroimaging study. No ordinary-negative or delayed-steering ablation exists here under these numbers; nothing of that kind is combined with Exp88.

## Step 0. Audit of the neuroimaging mechanism (Exp87b, variant `pref`)
Encoder i, preference l, rows a of the batch (two views of 16 subjects = 32 rows), feature d:

    mu_d(l) = mean_a h_ad(l)        var_d(l) = mean_a (h_ad(l) - mu_d(l))^2        (divided by n, not n - 1)
    z_ad(l) = (h_ad(l) - mu_d(l)) / sqrt( var_d(l) + 1e-3 * mean_d' var_d'(l) )

| Question | Answer | Code (`exp87_neuro_54E/`) |
|---|---|---|
| Where | on the output of the last adapted layer, before heads and penalty | `net87.py`, `encode_many` |
| Before or after the L2 norm | before. The penalty uses z / norm(z). The heads receive z itself, not normalised, because V1 has no norm there | `encode_many`; `O.shares = lambda ...` |
| Heads and penalty both | yes | the same |
| Reference | yes: r of the other modality from z at the centroid, without gradient | `train87.py`, `R = {...}` |
| Statistics | per modality, per preference, per feature | `h.mean(1)`, `h.var(1)` on (preference, row, feature) |
| Kind of statistics | of the current batch in training; no running average | the same |
| Gradient through mean and variance | yes | no detach |
| Epsilon | relative: 0.001 x mean variance over the features. A feature without variance is divided by about 0.03 x the typical spread: amplification limited to 32 times | the same |
| Checkpoint | a table: mean and variance for the 15 grid points and the centroid | `train87.py`, last lines |
| Inference | the table, from up to 3,000 clean training subjects with the final weights | `table` |
| Centroid | its own row, like any preference | the same |
| Preference not in the table | error; in training the annealed preferences use batch statistics, so none is needed | the same |
| `fixed` pilot | mean and standard deviation of the FROZEN encoder without adapters, computed once before training, constants | `train87.py`, `a.norm == "fixed"` |

It is not BatchNorm: no learned scale and offset, no running average, one set of statistics for each preference, relative epsilon.

**Batch statistics and contrastive shortcuts.** All rows of a pass share one mean and one variance, and the positive of a row is always in the same pass as its negatives, so the statistics do not tell which row is the positive (the known BatchNorm shortcut needs positives and negatives normalised apart). Two effects remain: rows of a batch become weakly negatively correlated (about -1/(n-1)), and the output of a row depends on its batch during training. Checks: the loss of unrelated pairs is that of chance with and without standardisation; held-out losses always use the stored statistics.

## Transfer to the three datasets
Same equation, epsilon, batch statistics with gradient, 3,000 clean training samples for the table. Differences that cannot be avoided:
1. These encoders end with an L2 norm that both heads and penalty receive. It is kept: raw h -> z -> L2 -> heads, references, penalty.
2. The bases are trained here, they were frozen in Exp87b.
3. Batch 128 (AV-MNIST, TriFeature) and 64 (MM-IMDb), 15 preferences per update.
4. **FixedStd.** "Statistics of the frozen encoder" has no equivalent when the encoder is trained from scratch: statistics taken before training would soon be wrong. Used instead: mean and variance of the same batch at the CENTROID, common to all preferences, without gradient (constants, as in Exp87b). Same epsilon and same evaluation table. Two differences from PrefStd: the preference at which the statistics are taken, and no gradient through them. With a gradient, the penalty of one preference would reach adapters that are not active at this preference, which breaks the routing rule. On AV-MNIST the centroid is added to the pass, so its batch-norm layers see 16 preferences instead of 15.
5. **P-Std.** P has one preference, the centroid. The same batch statistics with gradient; one row at evaluation.
6. TriFeature 54E continues from epoch 30 of an A1 run, as the original: here of an A1 run with the same standardisation. That run is not reported for FixedStd.

**Numerical checks (synthetic inputs, real architectures, before training).** All 27 checks pass for the three datasets, PrefStd and FixedStd. In the first run, two kinds of check failed on AV-MNIST and one on TriFeature: outputs changed by up to 0.007 with the composition of the evaluation batch. The same checks in double precision give at most 7e-15, so this is rounding in single precision and not a dependence between rows; these two checks are now judged in double precision, and the single-precision value is printed.

**Short tests (compressed training with the real launcher, 12 variant and dataset pairs).** All end without failure; peak memory 2.1 to 11.7 GB on AV-MNIST and 9.3 to 11.1 GB on MM-IMDb (not recorded for TriFeature). The Exp72 health rule fails there on adapter growth and on the penalty ramp, as it did for the original models at this length: 60 updates are too few. One error was found and corrected: the note on the standardisation was also written in ten configuration files of Exp53, reached through links. They were restored and are identical to the earlier copies; weights and scores were never touched.

## Design
P, A1, 54E: original checkpoints and scores (15 preferences, seeds 42-44) of Exp67/69/72/75/78. New: P-Std, A1-PrefStd, 54E-FixedStd, 54E-PrefStd. 4 x 3 datasets x 3 seeds = 36 trainings. Everything else is unchanged (encoders, heads, adapters, losses, mined partners, kernel, penalty, routing, calibration rule, schedules, optimisers, augmentations, batches, splits, probes). gamma is recalibrated by the same rule; its values are reported.
All seeds are reported. A run stops only for non-finite values. The Exp72 health rule is reported and gates nothing. Seeds 43 and 44 start after the smoke test and the numerical checks pass and seed 42 is numerically valid.

## Mechanistic analysis (after training, weights only)
Stages: A raw output, B standardised, C after L2. On clean test samples (TriFeature: 3,000 held-out), each modality, seed, 16 preferences; for the originals stages A and C.
- Norm, norm of the mean, mean cosine, total variance, angular variance (1 - |mean of C|^2), effective rank (entropy of singular values), participation ratio, share of the first component, spectrum, CKA between preferences.
- V, B, W, B/V, W/V, penalty, gamma, norms of acquisition and penalty gradients and their ratio. Also on the same weights with and without the standardisation.
- Dynamics: step logs, and held-out losses (Exp74 definitions, unweighted) on the saved epochs.
**Rule of reading:** variance after standardisation is high by construction. Concentration is called resolved only if effective rank at stage C, held-out acquisition losses AND a label-based score of the same output improve.

## Encoder or normalisation (54E-PrefStd)
A matching statistics; B preference-dependent encoder, centroid statistics; C encoder at the centroid, statistics of each preference; D no standardisation; E statistics of another preference (the next vertex, exploratory). Measures: CKA to the centroid, downstream span with probes refitted per preference and with one probe fitted at the centroid. B, C, D, E are inputs the heads never saw: a distribution-shift diagnostic, not a causal decomposition. Before the L2 norm, a refitted linear classifier without penalty cannot see an invertible standardisation; a penalised one and the heads can.

## Downstream
Frozen protocol of Exp69/78: primary [r1, r2, u1, u2]; secondary [h1, h2] before and after standardisation, [r1, r2], [u1, u2], single heads; 100 % labels first, then 5, 10, 25 % where they exist. Choices on validation only. Consensus, regional consensus, left-out seed, reproducible span, rank correlation, seed differences and confidence intervals with the existing functions. Comparison with P, P-Std, A1, A1-PrefStd, 54E and the trained baselines.

Main contrasts: (1) 54E-PrefStd - 54E; (2) 54E-PrefStd - 54E-FixedStd (is the preference in the statistics needed?); (3) 54E-PrefStd - A1-PrefStd (is the penalty still useful?); (4) P-Std - P; (5) 54E-PrefStd - best baseline. AV-MNIST: Exp72 check on L_U1 at the centroid (limit +0.02).
Three seeds: a contrast is called consistent if the three seeds agree in sign, and supported if its interval also excludes zero. A gain over a baseline does not by itself show that the choice of the preference caused it.

## Cost, estimated from the measured original runs
| Dataset | P-Std | A1-PrefStd | 54E (each of two) | three seeds |
|---|---|---|---|---|
| AV-MNIST | 0.6 h | 1.7 h | 2.2 h | 20 h |
| MM-IMDb | 1.3 h | 2.3 h | 2.8 h | 28 h |
| TriFeature | 1.0 h | 1.0 h | 1.5 h | 15 h |
About 63 GPU-hours with the evaluations, before the overhead of the standardisation. One H100 per run. Memory is measured in the smoke test. MOSEI is not launched.

## Addition during the runs (2027-01-01, before any score was read)
`eval50.py`, a secondary TriFeature evaluation inherited from the original runs, also reads three points halfway between the centroid and a vertex. They are outside the 16 points, so the PrefStd models have no statistics there and the step stopped with an error for the two PrefStd models of seed 42. Nothing else was affected: training, held-out losses, extraction at the 16 points and the Exp55, Exp69 and Exp75 evaluations had ended without error. PrefStd is now evaluated by `eval50.py` at the seven points of the grid (vertices, centroid, middles of the edges). Consequence: its "pooled" probe is fitted on 7 points instead of 10 and is not compared with the other models. `std88.py` is unchanged. Seeds 43 and 44 of these two variants were blocked by the error, had not started, and were resubmitted.
