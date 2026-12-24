# EXP57: spectra and principal components

Trifeature V2, seed 42, frozen models. Accuracies: linear/MLP probe with all labels, held-out [test]. Encoder of modality 1 = h1 (shape, deformation), of modality 2 = h2 (shape, texture).

## Observations

**Share of the variance that lies between the classes of a factor (%), held-out**

| encoder, preference | factor | P (centroid) | A1 | C1 | 54E | 54B |
|---|---|---|---|---|---|---|
| h1 at U1 | deformation (requested) | 16 | 19 | 19 | **25** | 24 |
| h1 at U1 | shape | 40 | 33 | 30 | **2** | 3 |
| h2 at U2 | texture (requested) | 30 | 34 | 41 | **65** | 62 |
| h2 at U2 | shape | 30 | 24 | 12 | **0** | 0 |
| h1 at R | shape (requested) | 40 | 47 | 62 | 100 | 100 |
| h2 at R | shape (requested) | 30 | 38 | 95 | 100 | 100 |

**Shape is moved to small directions, not removed.** Shape read from the first k principal components of the encoder:

| | k = 8 | k = 16 | k = 256 |
|---|---|---|---|
| h1 at U1, A1 | 79/84 [76/84] | 92/92 [92/92] | 93/93 [94/96] |
| h1 at U1, 54E | 9/10 [10/11] | 19/37 [16/38] | 88/85 [86/84] |
| h2 at U2, A1 | 88/86 [86/84] | 99/99 [100/100] | 100/99 [100/100] |
| h2 at U2, 54E | 6/8 [11/6] | 34/47 [30/44] | 97/96 [98/96] |

The requested factor needs slightly fewer components in 54E: deformation with 8 components 55 against 50 (A1), texture with 4 components 61 against 56. From 32 components on, the models are close.

## The collapse at R (54E)

- Total variance falls from 0.71 (A1) to 0.02: the vectors of all images are almost the same. PC1 holds 99-100 % of what is left, the effective rank is 1.
- Shape is in the dominant directions (first 4 components: 96 % in h1, 100 % in h2) **and** in the tiny ones (everything after the first 4: 94 % and 100 %).
- For shape it is harmless when the probe is refitted. It is harmful for everything else: deformation falls to 37 %, texture to 26 %, and noise of 10 % of the norm takes shape in h1 from 98 to 52 % (A1: 98 to 98).

The Exp54 rule on rank is unchanged: 54E fails it at R.

Figures: `figures/fig1_spectra`, `fig2_wanted_unwanted_by_dimension`, `fig4_factor_variance_over_simplex` (PDF, PNG, CSV).
