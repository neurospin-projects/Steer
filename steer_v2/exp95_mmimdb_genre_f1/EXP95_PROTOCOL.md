# EXP95 PROTOCOL: genre-wise F1 on MM-IMDb, and why F1 and AP disagree

Frozen on 2027-01-02 before any score below was computed. **Complementary analysis, motivated by a discrepancy that was already observed.** It cannot be read as an independent confirmation. No network is trained; STEER is not changed.

**Known beforehand:** the aggregates of Exp78 (weighted / macro F1: CLIP-style 60.3/54.0, GMC 60.2/52.8, FactorCL 61.0/53.1, CoMM 60.8/53.3, SimCLR 61.9/55.5, A1 61.2/54.0, 54E 61.4/54.3), the genre AP of Exp67-78 (mean AP: 54E 60.0, FactorCL 61.0, CLIP-style 61.0, CoMM 60.1, SimCLR 61.4) and "15 of 23 genres" with AP. **Never computed:** genre F1 comparisons, AP and AUROC of the released probe, F1 of our probe on the four heads.

## 1. Models
54E, A1 (16 preferences), P, CLIP-style, GMC, FactorCL, CoMM, SimCLR, DeCUR, FOCALnoTemp, CrossSelf, InfMasking, seeds 42-44, last epoch; frozen inputs (one). STEER, A1 and P: `[r1, u1, r2, u2]`. Other methods: their encoders or their trained joint output, whichever has the higher validation score of the metric in question (rule of Exp69), one choice for all genres. Models still in training are added when they end, with the same code. SupCon is not used.

## 2. The two evaluations of the past
| | Released CoMM probe (source of the F1 table) | Our probe (source of the AP table) |
|---|---|---|
| Inputs | blocks of unit norm, joined | the same, then standardised on training films |
| Classifier | logistic regression, scikit-learn, L2, 100 iterations | logistic regression, L2, L-BFGS |
| Class weights | equal | **balanced** |
| C | 7 values 1e-6 to 1e6, **one for the 23 genres**, best validation macro F1 | 5 values 1e-4 to 1, **one per genre**, best validation AP |
| Final fit | training + validation films | training films |
| Decision | probability 1/2 | none needed for AP |
| Measure | F1 | average precision |
| Preference | one for all genres | one per genre |
Test films are used in neither for C, threshold, preference or epoch. The released script of CoMM keeps the epoch with the best *test* F1; our runs never did (last epoch), so the reproduction is already free of it.

## 3. Probes computed
R0 released. R1: R0 without the final fit on validation films. R2: R1 with C per genre by validation AP. U: our probe with equal class weights. O: our probe. R0 and O must return the stored genre F1 and AP.
Measures for each: F1, precision and recall at probability 1/2; AP; AUROC; and, apart, F1 at a threshold chosen on validation scores (R1, R2, U, O; not R0, whose final fit has seen the validation films), the same rule for every method.
**Primary:** R0, F1 at probability 1/2.

## 4. Preference
Selection curves: validation score of the same probe and measure, fit on training films only. Rules unchanged: V1 consensus, regional consensus, and choice on two seeds applied to the third (leave one seed out), which gives every score reported for a selected preference.
A. Global: maximum of validation macro F1 (or weighted F1). B. One per genre. C. Centroid (internal diagnostic).

## 5. Statistics
- Paired bootstrap over the 7,799 test films (1,000 draws, those of Exp69), mean of three seeds; 95 % interval; number of seeds in favour of STEER. Aggregates use the same draws of films.
- p = two-sided normal test on the bootstrap standard error; Holm over the 23 genres, for each competitor and measure.
- **Numerically better**: mean difference above 0. **Supported**: Holm p < 0.05 and three seeds of three. The word of Exp69 (interval and seeds, no correction) is given too.
- "Better than all" compares with every external method of the main table; also with SimCLR included.
- The intervals do not contain the variation between seeds; seed values are printed.
- Steering and reproducible preference: criteria 1 and 2 of Exp69 unchanged (span on left-out seeds above 0 in three seeds with interval above 0; rank correlation between seeds at least 0.5 and landscape not flat).

## 6. Where the discrepancy comes from
Mean over genres of STEER minus each competitor in the cells {R0, O} x {F1, AP}, then along R0, R1, R2, U, O, each with (i) the preference of its own curve and (ii) the centroid, which removes selection. Reading, stated now:
- sign changes with the measure and not with the probe: the measure;
- changes with the probe and not with the measure: the probe, and the step of the chain where it happens names the component;
- F1 advantage gone with calibrated thresholds while AP is unchanged: the position of the scores around the threshold, not their order;
- advantage present with the preference and absent at the centroid: selection.
More than one may hold. AP and AUROC depend only on the order of films; F1 at 1/2 also on calibration.

## 7. Agreement between measures
Exact: same V1 consensus. Regional: V1 choices within one grid step (0.25). Rank correlation of the 16 preferences between measures (mean of seeds) and between seeds. Same for V1 against regional consensus.

## 8. Posters and plots
Strength of a modality = AP on test films of a probe on the frozen input of that modality alone (poster, plot), which shares no film with the choice of a preference. Plot minus poster, over 23 genres, against U2 minus U1 of the V1 consensus (F1): Spearman, 10,000 permutations, two-sided. Secondary: regional consensus; slope of the validation curve on U2 minus U1; AP curves; CLIP inputs. No direction is assumed; a null result is reported as such.

## 9. Output
Five tables (CSV, LaTeX), supplementary table with every method, five figures (PDF, PNG), report in LaTeX and PDF. Genres with few positive test films are marked. All results are kept, unfavourable ones included.
