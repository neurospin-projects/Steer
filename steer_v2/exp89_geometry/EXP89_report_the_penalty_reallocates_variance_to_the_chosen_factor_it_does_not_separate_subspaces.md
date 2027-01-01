# Exp89: the variance penalty reallocates variance to the chosen factor; it does not separate the subspaces

Full report with derivations, figures and tables: `latex/exp89_geometry.pdf`. Protocol: `EXP89_PROTOCOL.md`. TriFeature, existing checkpoints, seeds 42-44, no new training. P = plain model without steering.

## Answer
The penalty changes how a fixed budget of variance is shared. At a private vertex it takes variance from shape; the private factor and the unlabelled residual receive it. This helps reading the factor when shape was a large part of the competing variance, when labels are few, and when the factor exists in the encoder in its own directions.

## Confirmed (measures fixed in the protocol)
| | 54E, centroid | 54E, own vertex | A1, own vertex |
|---|---|---|---|
| Encoder 1: shape / deformation / residual (x100) | 9.4 / 20.6 / 49.2 | 1.9 / 23.0 / 63.1 | small change from its centroid |
| Encoder 2: shape / texture / residual (x100) | 11.7 / 22.6 / 17.7 | 0.3 / 54.0 / 29.7 | small change from its centroid |
| Deformation accuracy, 100 % / 5 % of labels | 75.7 / 53.2 | 79.0 / 58.5 | 76.8 / 53.8 |
| Texture accuracy, 100 % / 5 % of labels | 59.5 / 27.9 | 69.5 / 40.5 | 64.5 / 27.2 |

- Mechanism: combination of larger target variance (largest term for deformation and texture in the four heads) and suppression of competing variance (largest for shape). Class separation rises. Overlap between factor subspaces is already below chance and does not fall.
- The training estimate of B/V ranks the preferences like the true shape share (rank correlation .99 to 1.00), but its level is too low.
- Shape stays readable in the unique heads (held-out, linear / MLP; chance 6.7 %): u1 at U1 57 / 67, u2 at U2 46 / 48. 200 test images: 60 / 66 and 46 / 47. No removal, no disentanglement.
- A preference for the other private factor destroys an encoder's own one.

## Predictions fixed in advance
| Prediction | Verdict |
|---|---|
| The penalty rescales, it does not rotate | confirmed (imprecise subspaces) |
| Suppression dominates | contradicted in the four heads, partly true in the encoders |
| Gain larger with few labels | confirmed for texture against A1; same direction elsewhere, not supported |
| The residual is amplified; no gain where it limits | first part confirmed, second not |
| Few-label signal-to-noise explains accuracy best | undecided (texture yes, deformation no) |

## Exploratory
- Deleting the 14 shape directions after training gives 10.0 of the 12.7 points of the texture gain at 5 % of the labels, 1.2 of 5.3 for deformation, and little or nothing at 100 %. The rest needs training.

## Against external methods (54E, preference from the two other seeds, 100 % / 5 % of labels)
- Deformation: +26.3 / +37.9 points over FactorCL, +26.9 / +36.2 over CoMM (supported). But P alone is already 24 points above both at 100 %.
- Texture: +4.3 / +1.1 over FactorCL (not supported), +2.5 (not supported) / +7.2 over CoMM, -2.7 / +1.2 against SimCLR (not supported).

## Hypotheses, not tested here
Why A1 does not move (contrastive losses put no price on shape variance), and why texture is selected beyond passive reallocation while deformation is not (larger residual in encoder 1).

## Paper
Main: figure 1 (decomposition), figure 7 of the PDF (acquisition, suppression, deletion test), reduced class table, comparison with external methods, flow and few-label propositions in short form. Appendix: everything else, including the contradicted prediction.

Limits: one synthetic data set, three seeds, many comparisons without correction, theory for a linear model without the contrastive losses.
