# EXP53: is the length shortcut gone, and what is left?

Test split, seed 42, L_R alone, encoder at the epoch chosen on validation. `standard`: random batches; `controlled`: batches of equal length. Guessing: loss 4.85, top-1 of 32 = 3.1 %, of 8 = 12.5 %. `length only`: a model given nothing but the length. Intervals: 95 %, videos resampled on MOSEI.
Length share = how much of the advantage of the true partner over a random one a partner of the same length also gets.

## UR-FUNNY

Selected by the rule on validation (shared_standard: epoch 10, pass, shared_controlled: epoch 20, fail).

| model | sequences | direction | loss: true / random / same-length partner | length share | top-1 of 32 random | top-1 of 32 of equal length |
|---|---|---|---|---|---|---|
| untrained | clean | vision to text | 4.90 / 4.90 / 4.90 | unstable | 2.9 (2.1, 3.8) | 3.4 (2.3, 4.5) |
| untrained | clean | text to vision | 4.87 / 4.88 / 4.87 | unstable | 3.1 (2.4, 3.9) | 2.9 (1.9, 3.9) |
| untrained | augmented | vision to text | 4.91 / 4.90 / 4.90 | unstable | 3.1 (2.4, 4.0) | 2.8 (1.9, 3.9) |
| untrained | augmented | text to vision | 4.89 / 4.88 / 4.89 | unstable | 3.1 (2.3, 4.0) | 3.3 (2.3, 4.4) |
| shared_standard | clean | vision to text | 4.77 / 4.89 / 4.84 | 0.40 | 6.4 (5.2, 7.6) | 5.6 (4.3, 6.9) |
| shared_standard | clean | text to vision | 4.77 / 4.88 / 4.84 | 0.35 | 5.9 (4.8, 7.1) | 4.5 (3.4, 5.7) |
| shared_standard | augmented | vision to text | 4.77 / 4.95 / 4.81 | 0.77 | 5.4 (4.3, 6.5) | 3.9 (2.8, 5.1) |
| shared_standard | augmented | text to vision | 4.77 / 4.95 / 4.82 | 0.70 | 5.4 (4.3, 6.6) | 3.9 (2.8, 5.0) |
| shared_controlled | clean | vision to text | 4.80 / 4.89 / 4.89 | 0.03 | 5.7 (4.7, 6.8) | 6.0 (4.7, 7.4) |
| shared_controlled | clean | text to vision | 4.80 / 4.89 / 4.89 | -0.00 | 4.6 (3.7, 5.7) | 4.5 (3.4, 5.7) |
| shared_controlled | augmented | vision to text | 4.84 / 4.89 / 4.90 | -0.05 | 4.0 (3.2, 5.0) | 4.3 (3.2, 5.5) |
| shared_controlled | augmented | text to vision | 4.84 / 4.89 / 4.89 | unstable | 3.8 (3.0, 4.7) | 4.0 (3.0, 5.1) |
| length only | clean | vision to text | 2.32 / 10.83 / 2.32 | 1.00 | 19.1 (17.7, 20.4) | 0.0 (0.0, 0.0) |
| length only | clean | text to vision | 2.32 / 10.83 / 2.32 | 1.00 | 19.1 (17.7, 20.4) | 0.0 (0.0, 0.0) |

Length of the sequence predicted from the frozen representation (R2, linear/MLP):

| model | h1 | h2 | r1 | r2 |
|---|---|---|---|---|
| untrained | 0.07/0.15 | 0.49/0.60 | 0.07/0.14 | 0.38/0.44 |
| shared_standard | 0.15/0.16 | 0.58/0.66 | 0.16/0.19 | 0.53/0.57 |
| shared_controlled | 0.15/0.18 | 0.34/0.58 | 0.16/0.17 | 0.29/0.40 |

## MOSEI

Selected by the rule on validation (shared_standard: epoch 120, fail, shared_controlled: epoch 120, fail).

| model | sequences | direction | loss: true / random / same-length partner | length share | top-1 of 32 random | top-1 of 32 of equal length | other videos, equal length | same video, 8 |
|---|---|---|---|---|---|---|---|---|
| untrained | clean | vision to text | 4.88 / 4.88 / 4.88 | unstable | 3.1 (2.6, 3.6) | 3.1 (2.7, 3.5) | 3.1 (2.7, 3.6) | 12.5 (12.1, 12.9) |
| untrained | clean | text to vision | 5.03 / 5.03 / 5.03 | unstable | 2.9 (2.0, 4.1) | 2.8 (1.8, 3.8) | 3.0 (1.9, 4.1) | 12.9 (12.4, 13.3) |
| untrained | augmented | vision to text | 4.89 / 4.89 / 4.89 | unstable | 3.1 (2.7, 3.6) | 3.0 (2.6, 3.4) | 3.0 (2.6, 3.4) | 12.9 (12.4, 13.3) |
| untrained | augmented | text to vision | 5.04 / 5.03 / 5.03 | unstable | 3.0 (2.1, 4.1) | 3.0 (2.0, 4.0) | 3.1 (2.1, 4.2) | 12.5 (12.0, 12.9) |
| shared_standard | clean | vision to text | 5.72 / 7.55 / 7.22 | 0.18 | 12.6 (11.3, 13.9) | 10.3 (9.0, 11.6) | 10.4 (9.1, 11.8) | 16.7 (15.8, 17.7) |
| shared_standard | clean | text to vision | 5.78 / 7.57 / 7.28 | 0.16 | 13.1 (11.6, 14.6) | 11.0 (9.6, 12.4) | 11.3 (9.9, 12.8) | 17.0 (16.1, 17.9) |
| shared_standard | augmented | vision to text | 5.63 / 7.16 / 6.83 | 0.21 | 11.1 (10.1, 12.2) | 8.9 (7.9, 9.9) | 9.0 (8.0, 10.0) | 16.5 (15.5, 17.4) |
| shared_standard | augmented | text to vision | 5.60 / 7.10 / 6.81 | 0.19 | 11.7 (10.6, 12.9) | 9.2 (8.2, 10.3) | 9.3 (8.2, 10.4) | 16.9 (15.9, 17.9) |
| shared_controlled | clean | vision to text | 5.90 / 7.33 / 7.30 | 0.02 | 10.1 (9.0, 11.4) | 10.2 (8.9, 11.5) | 10.4 (9.1, 11.7) | 13.2 (12.3, 14.0) |
| shared_controlled | clean | text to vision | 5.91 / 7.34 / 7.30 | 0.03 | 10.8 (9.6, 12.3) | 10.3 (9.0, 11.8) | 10.6 (9.2, 12.1) | 13.1 (12.1, 14.0) |
| shared_controlled | augmented | vision to text | 5.90 / 7.01 / 6.97 | 0.04 | 8.5 (7.6, 9.5) | 8.5 (7.5, 9.6) | 8.5 (7.5, 9.7) | 13.6 (12.8, 14.6) |
| shared_controlled | augmented | text to vision | 5.89 / 6.97 / 6.94 | 0.03 | 8.8 (7.8, 9.9) | 8.7 (7.7, 9.9) | 8.8 (7.7, 10.0) | 13.5 (12.6, 14.4) |
| length only | clean | vision to text | 1.41 / 10.46 / 1.41 | 1.00 | 42.8 (42.0, 43.6) | 0.0 (0.0, 0.0) | 0.0 (0.0, 0.0) | 77.6 (76.0, 79.2) |
| length only | clean | text to vision | 1.41 / 10.46 / 1.41 | 1.00 | 42.8 (42.0, 43.6) | 0.0 (0.0, 0.0) | 0.0 (0.0, 0.0) | 77.6 (76.0, 79.2) |

Length of the sequence predicted from the frozen representation (R2, linear/MLP):

| model | h1 | h2 | r1 | r2 |
|---|---|---|---|---|
| untrained | 0.01/-0.03 | 0.30/0.48 | 0.01/-0.01 | 0.26/0.36 |
| shared_standard | 0.30/0.35 | 0.63/0.68 | 0.31/0.30 | 0.65/0.68 |
| shared_controlled | 0.02/-0.04 | 0.40/0.51 | 0.00/-0.06 | 0.40/0.44 |

## Observations

1. **Masks alone do not remove the shortcut.** With random batches the UR-FUNNY model still uses length: length share 0.35 to 0.40 on clean and 0.70 to 0.77 on augmented test sequences. A transformer can count valid positions.
2. **Equal-length batches remove it from the similarity**: length share near 0 on both datasets. Length can still be read from the text encoder, also in an untrained one, so it is not erased from the representation; it is no longer used to match.
3. **UR-FUNNY: almost nothing is left.** With equal lengths the right partner is found about 5 % of the time, against 3.1 %.
4. **MOSEI: something is left, but it is the video.** Against other videos about 10 %; between moments of the same video, close to 12.5 % once length is controlled. The shared signal is mostly speaker or topic.
5. On MOSEI the validation loss rises from epoch 10 or 20 on while retrieval still improves: the model becomes overconfident. This is why it failed the reference rule.
