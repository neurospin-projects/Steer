# EXP86N report: conditional negatives are needed to lower shape in the unique heads, and cost little in score

18 new trainings (A1-standard, 54E-standard: ordinary negatives; TriFeature, MM-IMDb, AV-MNIST; seeds 42-44), all finished. Protocol fixed before training: `EXP86N_PROTOCOL.md`. Full report: `latex/exp86n_negatives.pdf`.

**Answer.** For the content of the unique heads they are necessary. For the scores they are redundant on AV-MNIST and cost a little on MM-IMDb and on TriFeature deformation. **Keep them.**

| | A1-standard | A1 | 54E-standard | 54E |
|---|---|---|---|---|
| Conditional negatives / penalty | no / no | yes / no | no / yes | yes / yes |
| Shape in u1 at U1, linear / MLP (chance 6.7) | 82 / 89 | 68 / 79 | 76 / 80 | 57 / 67 |
| Shape in u2 at U2, linear / MLP | 100 / 100 | 76 / 89 | 98 / 97 | **46 / 48** |
| Deformation, selected (span) | 79.6 (1.9) | 76.0 (1.6) | 80.0 (40.0) | 79.1 (41.9) |
| Texture | 63.2 (5.7) | 65.4 (7.5) | 67.5 (42.6) | 67.8 (39.0) |
| MM-IMDb weighted F1 | 61.5 (1.5) | 61.2 (1.5) | 61.7 (2.0) | 61.4 (2.6) |
| MM-IMDb mean AP | 60.5 (1.6) | 60.2 (1.9) | 60.5 (2.4) | 60.0 (3.3) |
| AV-MNIST digit | 71.4 (0.1) | 71.4 (0.3) | 71.5 (2.0) | 71.4 (2.0) |

Shape on the 3,000 held-out images; the 200-image test agrees (table T8). Scores at 100 % of the labels.

- **The two components work together.** In u2 the penalty alone changes almost nothing (100 to 98), conditional negatives alone remove a part (100 to 76), both give 46. Interaction -28.6 (linear) and -38.0 (MLP), supported. This is a reduction, not a removal.
- **Cost in score.** Mean AP -0.3 without and -0.5 with the penalty (-0.7 and -0.5 at 5 %), supported. The fixed rule calls this "interference", but the same cost exists without the penalty: we read it as a general cost, not as a conflict.
- **Steering does not need them**: spans and rank correlations of 54E-standard are as large as those of 54E on TriFeature.
- **AV-MNIST**: 54E-standard fails the stability rule in 3 of 3 seeds, as 54E. Conditional negatives are not the cause.
- **External methods**: both stay below SimCLR in mean AP on MM-IMDb (-1.4 and -0.9).
- **Limits**: three seeds; content can be measured on TriFeature only; no new critic was trained.
- Choosing 54E-standard now because its test scores are slightly higher would be a selection on test scores.

**Main paper:** the two-by-two table above and one sentence on the cost on MM-IMDb. **Appendix:** effects per seed, landscapes, all tables and verdicts.
