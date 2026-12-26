# EXP70 and EXP71: moving the penalty to the adapters or to the heads does not recover A1's quality

Exp70: the penalty changes the adapters only. Exp71: the penalties change the projection heads only. TriFeature and MM-IMDb, seeds 42, 43, 44, protocol committed before the scores. No new penalty and no search.

| 100 % of the labels, four heads | A1 | 54E | Exp70 | Exp71 |
|---|---|---|---|---|
| TriFeature deformation: centroid / selected / span | 76.8 / 76.0 / 1.6 | 75.7 / 79.1 / 41.9 | 64.7 / 74.1 / 31.0 | 75.3 / 75.7 / 8.0 |
| TriFeature texture: centroid / selected / span | 62.0 / 65.4 / 7.5 | 59.5 / 67.8 / 39.0 | 45.4 / 68.4 / 40.3 | 53.7 / 56.4 / 7.6 |
| MM-IMDb weighted F1: selected / span | 61.2 / 1.5 | 61.4 / 2.6 | 61.0 / 1.4 | 60.7 / 1.0 |
| MM-IMDb mean AP: selected / span / rank correlation | 60.2 / 1.9 / .94 | 60.0 / 3.3 / .93 | 59.3 / 2.0 / .47 | 59.3 / 1.5 / .69 |

**Exp70** steers on TriFeature, and its three expected vertices are the best ones with few labels. It loses 12 and 17 points at the centroid. On MM-IMDb it is below A1 and 54E on mean AP and its preferences are less reproducible (rank correlation .47, rule: inconclusive). At the MM-IMDb centroid L_R is at chance (4.13 of 4.16) and L_U1 is 3.68 (A1 0.72).

**Exp71** keeps the encoder's effective rank better than Exp70 but steers little, and loses texture (56.4). On MM-IMDb it is below A1 and 54E on mean AP. The heads do not receive the preference, so little steering was expected.

**Shape in the unique heads** (linear probe, held-out / 200 test): Exp70 u1 60/62 at U1 and 91/91 at the centroid, u2 47/46 at U2 and 99/98 at the centroid. Exp71 u1 65/68 and 75/77, u2 61/62 and 88/89. Chance 6.7 (15 shapes): shape is not removed.

**Penalty strength.** The same rule sets it, but it ends elsewhere: on TriFeature Exp70 stops at the limit (10 times the first value) for both images, 54E for image 1 only. A lower limit was not tried; the plan excluded a new search.

Full tables and figures: Exp78.
