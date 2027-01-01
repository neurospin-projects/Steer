# EXP88 report: preference-specific standardisation reduces the AV-MNIST damage, but does not restore the rank and reduces the span

36 trainings (P-Std, A1-PrefStd, 54E-FixedStd, 54E-PrefStd; TriFeature, MM-IMDb, AV-MNIST; seeds 42-44), all finished without error. Protocol: `EXP88_PROTOCOL.md`, fixed before training. Full report with all tables and figures: `latex/exp88_standardisation.pdf`. Scores of P, A1 and 54E are reproduced exactly.

**Recommendation: keep 54E unchanged as the main model. Report standardisation as an ablation in the appendix. Do not extend to MOSEI.**

Four heads, linear probe, 100 % of the labels: score at the preference chosen on validation (reproducible span).

| Model | Deformation | Texture | MM-IMDb weighted F1 | MM-IMDb mean AP | AV-MNIST digit |
|---|---|---|---|---|---|
| P (plain, no steering) | 76.6 | 59.4 | 60.4 | 59.0 | 71.3 |
| P-Std | 78.0 | 61.6 | 61.3 | 60.4 | 71.0 |
| A1 | 76.0 (1.6) | 65.4 (7.5) | 61.2 (1.5) | 60.2 (1.9) | 71.4 (0.3) |
| A1-PrefStd | 77.1 (3.3) | 63.8 (5.7) | 61.2 (0.3) | 60.8 (0.4) | 71.2 (0.0) |
| 54E | 79.1 (41.9) | 67.8 (39.0) | 61.4 (2.6) | 60.0 (3.3) | 71.4 (2.0) |
| 54E-FixedStd | 29.4 (3.8) | 15.6 (4.4) | 62.2 (0.8) | 61.1 (0.6) | 71.3 (1.2) |
| 54E-PrefStd | 77.0 (32.9) | 67.1 (37.9) | 61.5 (0.8) | 60.5 (1.6) | 71.7 (2.1) |
| Strongest external method | 52.8 (FactorCL) | 70.5 (SimCLR) | 61.9 (SimCLR) | 61.4 (SimCLR) | 71.2 (FactorCL) |

## The twelve questions
1. **Concentration resolved? No.** The variance at R rises to .68-1.00, which the operation produces by construction. The effective rank at R does not rise: 3.2 / 1.6 on TriFeature (54E 4.4 / 4.7), 76 / 474 on MM-IMDb (139 / 450), 6.0 / 9.3 on AV-MNIST (9.5 / 13.5), encoders 1 / 2.
2. **Better acquisition? On AV-MNIST, in part:** held-out L_U1 at the centroid .630 to .339 (A1 .242). TriFeature: no consistent change. MM-IMDb: L_R improves, but equally in the plain model.
3. **Steering still in the encoder? Yes.** The encoder alone gives the full range of scores (deformation 29.5 of 30.6, texture 38.2 of 38.0); the statistics alone give 6.7 and 12.5.
4. **Reproducible preference?** TriFeature as before; AV-MNIST rank correlation .90 (54E .67); MM-IMDb at 100 %: lost (.01 against .93 for mean AP).
5. **Downstream against 54E:** deformation -2.1 (supported), texture -0.7 (mixed signs), weighted F1 +0.1 (mixed), mean AP +0.5 (supported), digit +0.3 (not supported).
6. **Per preference or fixed?** Not answered in general, because FixedStd fails for a reason of its own (below). On MM-IMDb FixedStd has the better score, PrefStd the larger span.
7. **Penalty still useful?** Yes: without it the span almost disappears (+29.6, +32.2, +1.1, +2.0 with the penalty).
8. **AV-MNIST instability fixed?** Reduced, not removed. The health rule of Exp72 holds in 3 of 3 seeds (54E: 0 of 3), but L_U1 stays .08-.11 above A1; the limit fixed in advance was .02.
9. **TriFeature alignment?** At least as good: consensus exactly U1 for deformation and U2 for texture. Shape in the unique heads at their own vertex, linear / MLP: u1 59 / 69 (54E 57 / 67), u2 48 / 48 (46 / 48), chance 6.7.
10. **Beats the stronger real-world baselines?** Not on MM-IMDb: SimCLR stays ahead on all three scores. Against the published methods: better on weighted F1 than all four, level with FactorCL, CoMM and CLIP-style on mean AP. AV-MNIST: ahead of every method at 100 %, by only 0.5 over FactorCL.
11. **General, neuro-specific or ablation?** An ablation here.
12. **MOSEI?** No.

## Two warnings
- **54E-FixedStd is not a clean control on TriFeature and AV-MNIST.** Its statistics carry no gradient, our own design choice. Its raw outputs grow without limit (10^13 to 10^17 on TriFeature, already about 6 x 10^8 before the penalty starts). The missing gradient is the likely cause, but no run isolates it. PrefStd minus FixedStd must therefore not be read as the value of preference-specific statistics on these two datasets.
- **On MM-IMDb the gain belongs to standardisation, not to steering.** P-Std minus P is +1.3 in mean AP and +0.8 in weighted F1 (supported); 54E-PrefStd adds nothing supported to P-Std.

## Status of the findings
Confirmed: 1, 3, 7, 8, the lower span, P-Std above P on MM-IMDb. Exploratory: rotated statistics, genres, the rank correlation on AV-MNIST (three pairs of seeds). Hypotheses: cause of the FixedStd failure; less over-fitting of L_R on MM-IMDb. Three seeds, no correction for the number of contrasts.

## Files
`std88.py` (the operation), `mech88.py`, `dyn88.py` (mechanism), `lib88.py`, `contrast88.py`, `an88.py`, `fig88.py` (analysis), `tables/`, `figures/`, `../jeanzay/exp88.slurm`.
