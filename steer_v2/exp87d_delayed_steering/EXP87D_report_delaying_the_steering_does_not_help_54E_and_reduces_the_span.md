# EXP87D report: delaying the steering does not help 54E and reduces the span

12 new trainings (A1-delayed, 54E-delayed; TriFeature, MM-IMDb; seeds 42-44), all finished. Protocol fixed before training: `EXP87D_PROTOCOL.md`. Full report: `latex/exp87d_delayed.pdf`.

**Answer.** No. **Keep steering from the first update.**

**Blindness verified in every run.** During the first 15 % of the training the adapters are exactly zero, outputs do not depend on the preference (difference 0), and the weights are identical to those of P (plain, no steering).

| Selected score (span), 100 % of the labels | A1 | A1-delayed | 54E | 54E-delayed |
|---|---|---|---|---|
| Deformation | 76.0 (1.6) | 77.3 (1.7) | 79.1 (41.9) | 77.5 (39.8) |
| Texture | 65.4 (7.5) | 60.1 (6.0) | 67.8 (39.0) | 66.6 (34.6) |
| MM-IMDb weighted F1 | 61.2 (1.5) | 61.3 (1.5) | 61.4 (2.6) | 60.6 (0.9) |
| MM-IMDb mean AP | 60.2 (1.9) | 60.2 (1.8) | 60.0 (3.3) | 59.1 (2.2) |

- **54E-delayed minus 54E**: deformation -1.5 (supported), texture -1.1, weighted F1 -0.8, mean AP -0.8 (same sign in three seeds). Spans: texture -4.5, weighted F1 -1.7, mean AP -1.1, supported.
- **Reproducibility on MM-IMDb falls**: rank correlation .74 against .93 (mean AP), .66 against .92 (weighted F1).
- **A1-delayed minus A1**: nearly neutral on MM-IMDb; on TriFeature texture -5.3 (supported), deformation +1.4.
- **Losses on MM-IMDb**: L_R 3.80 against 3.63 and L_U1 .87 against .75 at the centroid. A1-delayed shows no such damage, so it needs the penalty.
- **Shape in the unique heads**, linear / MLP, chance 6.7: u1 at U1 59 / 68 (54E 57 / 67), u2 at U2 52 / 54 (46 / 48): slightly more.
- **External methods**: 54E-delayed falls below FactorCL in weighted F1 (-0.4) and below CoMM in mean AP (-1.0).
- **Limits**: three seeds; the delayed adapters also get 15 % fewer updates, so delay and shorter training are not separated. Hypothesis: the penalty is calibrated when the adapters have trained for only five epochs.

**Main paper:** one sentence in the method. **Appendix:** the table, effects per seed, validation losses.
