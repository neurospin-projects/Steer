# EXP57 conclusions: why does 54E need fewer labels?

Trifeature V2, **one training seed (42)**, evaluation only. To be repeated on seeds 43 and 44.

**Short answer: the hypothesis holds for deformation and is only partly supported for texture, where most of the gain is.**

| | status |
|---|---|
| 54E gives the requested factor more variance and shape almost none (h2 at U2: texture 65 %, shape 0 %; A1: 34 %, 24 %) | observed |
| Shape is still there, in small directions (h2 at U2: 6 % from 8 components, 97 % from 256) | observed: **suppressed, not removed** |
| Deformation: the small gain comes from variance scaling, and mostly exists at the centroid already | supported |
| Texture: the gain (+7.2 over A1 with 5 and 10 % labels, 0 with all labels) comes from variance scaling | **prespecified test failed**: still +7.2 after whitening |
| Texture: shape is so low that few-label classifiers ignore it even after a regularised whitening | hypothesis, post hoc |
| 54E at R keeps shape but collapses to one direction and loses the other factors | observed, harmful except for shape |

**Shape in the unique heads** (linear/MLP, held-out [test]):

| seed | model | head | factor | at the centroid | at its own vertex | requested factor at its vertex |
|---|---|---|---|---|---|---|
| 42 | A1 | u1 | shape | 70/81 [72/84] | 65/75 [69/76] | 80/84 |
| 42 | A1 | u2 | shape | 79/91 [77/93] | 71/84 [73/86] | 62/69 |
| 42 | 54E | u1 | shape | 76/82 [81/85] | 57/64 [60/62] | 81/83 |
| 42 | 54E | u2 | shape | 96/96 [94/95] | 39/40 [39/39] | 70/72 |

What this does not show: disentanglement, separate subspaces, or removal of shape.

Details: [spectra](EXP57_SPECTRAL_ANALYSIS.md), [label efficiency](EXP57_LABEL_EFFICIENCY_MECHANISM.md), [consistency](EXP57_REPRESENTATION_CONSISTENCY.md).
