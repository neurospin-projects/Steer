# EXP57: is the representation the same object at every preference?

Trifeature V2, seed 42, linear probes, all labels, accuracy on held-out [test]. A classifier trained at the centroid is applied at another preference: directly, after the best rotation (fitted on training images without labels), after a free linear map; then a classifier trained on several preferences together, and one refitted at the preference.

| encoder, preference, factor | model | fixed | after rotation | after linear map | pooled | refitted | CKA with the centroid |
|---|---|---|---|---|---|---|---|
| h1 at U1, deformation | A1 | 73 [74] | 73 [72] | 73 [73] | 73 [72] | 74 [76] | 0.99 |
| h1 at U1, deformation | 54E | 54 [55] | 68 [68] | 70 [65] | 74 [73] | 74 [76] | 0.90 |
| h2 at U2, texture | A1 | 73 [75] | 73 [72] | 74 [74] | 74 [77] | 74 [78] | 0.99 |
| h2 at U2, texture | 54E | 53 [54] | 66 [68] | 71 [72] | 75 [72] | 75 [72] | 0.89 |
| h1 at R, shape | A1 | 98 [98] | 98 [98] | 98 [97] | 98 [98] | 98 [99] | 0.95 |
| h1 at R, shape | 54E | 7 [6] | 26 [26] | 95 [95] | 97 [98] | 97 [98] | 0.10 |
| h2 at R, shape | A1 | 100 [100] | 100 [100] | 100 [100] | 100 [100] | 100 [100] | 0.97 |
| h2 at R, shape | 54E | 7 [6] | 40 [40] | 100 [100] | 100 [100] | 100 [100] | 0.24 |

## Observations
- A1 barely moves with the preference: a fixed classifier works everywhere. It also means A1 steers little.
- 54E moves a lot. At its own vertex, a rotation recovers most of the loss (54 to 68, 53 to 66). At R a rotation is not enough; a free linear map is, because it can rescale the tiny directions.
- One classifier trained on several preferences is as good as refitting at the vertices shown.

## Noise
Noise relative to the norm (0.4) at the unique vertices: the requested factor loses the same in 54E and A1 (texture 69 and 69, deformation 68 and 67), shape falls to 32 % (h2) and 59 % (h1) in 54E against 99 % and 91 % in A1. This measures **scale**. It is not evidence of separate subspaces or of disentanglement.

## Reading
- **Supported:** the preference changes the encoder of 54E strongly, and mostly in its scale and orientation.
- **Practical consequence:** in 54E a classifier must be trained at the preference where it is used, or on several preferences.

Figures: `figures/fig5_fixed_aligned_pooled_refitted`, `fig6_noise`.
