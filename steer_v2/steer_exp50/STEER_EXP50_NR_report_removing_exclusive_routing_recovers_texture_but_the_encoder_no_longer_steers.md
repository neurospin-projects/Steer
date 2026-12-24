# STEER_EXP50 NR: removing exclusive routing recovers texture almost completely, but the encoder no longer steers

Trifeature V2, seed 42, from scratch. Held-out 3,000 [test 200], linear/MLP. Chance: shape 6.7, others 10. A = control with exclusive routing, C = continuous removal with exclusive routing; AN, CN = the same without routing. Protocol: `STEER_EXP50_NR_protocol_*.md`. All jobs finished; numerical checks passed on the cluster.

## Verdict (prespecified)

| criterion | AN against A | CN against C |
|---|---|---|
| 1. texture recovered | **yes** (94/96 % of the gap to Exp48 F closed) | **yes** (102/98 %) |
| 2. deformation and shape kept | yes, deformation also improves | yes, deformation also improves |
| 3. encoder steering kept | **no**, for both factors | **no**, for both factors |
| 4. selectivity not worse | **no** (r1, r2, u2) | **no** (r2, and u2 at its vertex) |
| overall success | **no** | **no** |

**Conclusion:** in this setting exclusive routing is a cause of the texture loss, with and without removal. It is also what produced the preference effect in the encoder.

## Wanted information

| quantity | A | AN | C | CN |
|---|---|---|---|---|
| texture in h2 at R | 14.2/10.0 [15.0/10.5] | 68.1/67.1 [63.0/62.5] | 12.3/10.6 [14.0/7.5] | 69.0/68.1 [66.5/64.5] |
| texture in h2 at C | 42.2/40.5 [41.0/41.0] | 70.8/68.7 [68.0/61.5] | 43.3/38.9 [40.0/38.5] | 73.3/69.4 [68.0/66.5] |
| texture in h2 at U2 | 49.9/45.7 [46.5/42.0] | 71.6/70.8 [68.0/67.5] | 49.4/45.5 [49.5/41.5] | 73.8/70.9 [72.0/67.5] |
| texture in u2 at C | 38.5/38.1 [37.5/41.5] | 55.7/65.2 [56.0/58.5] | 37.8/37.1 [35.0/35.0] | 55.6/66.3 [52.0/63.5] |
| texture in u2 at U2 | 43.8/42.5 [39.0/40.0] | 58.1/66.7 [55.5/59.5] | 42.7/44.0 [40.5/43.0] | 58.1/65.5 [55.0/63.0] |
| deformation in h1 at R | 43.6/55.7 [40.5/55.5] | 68.7/80.9 [70.5/81.5] | 40.2/51.1 [40.5/52.5] | 68.1/77.3 [66.0/80.5] |
| deformation in h1 at C | 55.6/72.6 [55.0/74.5] | 67.2/80.9 [66.5/82.0] | 51.5/69.1 [55.5/70.0] | 70.7/82.0 [74.5/83.5] |
| deformation in h1 at U1 | 62.3/72.7 [67.5/74.0] | 72.0/80.9 [71.5/81.5] | 62.5/74.0 [62.5/76.0] | 66.7/81.9 [68.0/84.0] |
| deformation in u1 at C | 69.3/76.4 [70.5/78.0] | 78.6/83.4 [77.5/84.0] | 65.5/73.5 [71.5/79.5] | 76.6/81.8 [76.0/87.0] |
| deformation in u1 at U1 | 73.0/77.7 [75.5/78.0] | 78.2/84.0 [77.0/87.0] | 71.2/77.0 [71.0/82.5] | 77.5/82.4 [82.0/85.5] |
| shape in r1 at C | 95.6/95.9 [95.0/94.5] | 97.7/97.5 [97.0/98.0] | 93.1/92.5 [93.0/92.0] | 97.8/97.8 [97.5/97.5] |
| shape in r1 at R | 98.3/97.9 [98.5/98.5] | 98.9/98.8 [99.5/99.0] | 97.2/96.4 [96.0/97.0] | 99.2/99.3 [99.5/99.5] |
| shape in r2 at C | 99.9/100.0 [100.0/100.0] | 100.0/100.0 [100.0/100.0] | 99.8/99.6 [100.0/100.0] | 100.0/100.0 [100.0/100.0] |
| shape in r2 at R | 100.0/100.0 [100.0/100.0] | 100.0/100.0 [100.0/100.0] | 100.0/100.0 [100.0/100.0] | 100.0/100.0 [100.0/100.0] |

Exp48 F (seed 42): texture h2 72.8/69.9, u2 55.0/65.8; deformation h1 74.0/82.9.

## Encoder steering

| factor | measure | A | AN | C | CN |
|---|---|---|---|---|---|
| deformation | own vertex minus C, linear | +6.7 | +4.8 | +11.0 | -3.9 |
| deformation | span over preferences, linear | 19.0 | 6.1 | 22.3 | 7.2 |
| deformation | steers (protocol rule) | False | False | True | False |
| texture | own vertex minus C, linear | +7.8 | +0.8 | +6.1 | +0.5 |
| texture | span over preferences, linear | 35.9 | 4.6 | 37.1 | 5.8 |
| texture | steers (protocol rule) | True | False | True | False |

With routing, most of the span came from the R vertex, where texture was almost absent (A 14.2/10.0, C 12.3/10.6), not from more texture at the U2 vertex. Without routing texture is about the same at every preference (AN 68-72, CN 69-74 linear at R, C, U2).

Similarity of the encoder between the R and U vertices (linear CKA; 1 = same representation): h1 R-U1 0.56 (A), 0.95 (AN), 0.38 (C), 0.86 (CN); h2 R-U2 0.20 (A), 0.93 (AN), 0.09 (C), 0.62 (CN). In AN the representation hardly changes with the preference. In CN it still changes in h2, but the texture and deformation that can be read do not.

## Unwanted information

Shape in the unique heads, whole head:

| quantity | A | AN | C | CN |
|---|---|---|---|---|
| shape in u1 at C | 79.4/84.9 [75.5/80.5] | 73.2/78.7 [76.0/80.5] | 72.2/81.4 [69.0/79.5] | 57.7/79.4 [60.5/79.5] |
| shape in u1 at U1 | 65.5/74.9 [69.0/75.5] | 67.8/76.1 [68.0/79.0] | 53.2/70.9 [51.5/71.0] | 49.0/73.8 [47.0/74.5] |
| shape in u2 at C | 97.6/97.1 [99.0/97.5] | 85.4/94.6 [82.0/94.5] | 94.9/93.3 [96.0/94.5] | 44.8/73.7 [47.0/70.5] |
| shape in u2 at U2 | 55.1/60.4 [55.5/60.5] | 78.8/90.6 [74.0/86.5] | 23.1/25.0 [23.5/25.0] | 29.0/52.3 [29.0/52.5] |
| deformation in r1 at C | 58.5/67.1 [59.0/64.0] | 64.1/73.6 [67.0/79.0] | 47.3/31.9 [49.5/35.0] | 45.8/44.5 [43.0/48.0] |
| deformation in r1 at R | 43.3/43.3 [41.5/47.5] | 62.0/71.9 [64.0/73.5] | 32.1/13.0 [31.5/10.0] | 40.4/31.1 [40.0/30.5] |
| texture in r2 at C | 35.9/35.5 [35.5/35.5] | 61.6/60.2 [57.5/58.0] | 31.1/24.1 [31.5/26.0] | 49.1/29.7 [45.5/29.0] |
| texture in r2 at R | 12.3/10.1 [14.5/10.5] | 57.8/57.4 [60.0/57.5] | 10.7/10.2 [11.5/8.5] | 39.0/10.0 [32.5/10.5] |

Strongest reading (whole head, main or tiny directions, PCA coordinates), held-out:

| head | A | AN | C | CN |
|---|---|---|---|---|
| r1 at C | 58.5/67.8 | 64.1/73.9 | 47.3/53.8 | 46.7/60.5 |
| r1 at R | 43.3/52.8 | 62.0/72.4 | 34.0/44.2 | 42.3/51.6 |
| r2 at C | 36.7/37.2 | 61.9/60.9 | 31.8/34.0 | 51.9/54.3 |
| r2 at R | 12.8/10.3 | 58.1/57.4 | 10.7/10.2 | 45.9/47.7 |
| u1 at C | 80.1/85.6 | 73.7/84.9 | 72.2/81.4 | 58.9/79.4 |
| u1 at U1 | 68.1/77.1 | 68.2/79.4 | 53.7/71.5 | 51.8/73.8 |
| u2 at C | 98.3/98.4 | 86.4/94.6 | 97.4/97.4 | 48.0/78.8 |
| u2 at U2 | 55.1/60.8 | 80.6/90.8 | 23.1/29.5 | 29.0/58.3 |

- Shape in u2 at the centroid is lower in CN than in C, but still far above chance: this is a reduction, not a removal.
- After adaptive PCA, CN: r1 12/18 at C and 12/23 at R, r2 14/12 and 12/10 (close to chance), but shape in u1 stays at 52/77 and 48/71, and in u2 at 36/78 and 24/58.
- r2 now carries much more texture at both points; shape in u2 at its own vertex is higher.

## Time course

| | epoch 10 | 20 | 30 | 40 | 100 | 200 |
|---|---|---|---|---|---|---|
| texture h2 at C, routing (C) | 11/12 | 13/11 | 16/17 | 25/27 | 36/38 | 39/41 |
| texture h2 at C, no routing (CN; AN is identical to epoch 40) | 21/23 | 34/32 | 42/45 | 48/56 | 61/67 | 62/69 |
| L_U2 at C, routing (C) | 3.29 | 2.99 | 2.69 | 3.02 | 1.25 | 1.31 |
| L_U2 at C, no routing (CN) | 2.88 | 0.89 | 0.52 | 0.68 | 0.28 | 0.18 |

(Ridge/MLP probes of the snapshots, comparable only within this table. From epoch 30 the loss uses conditional negatives.) Without routing, L_U2 leaves the shape-only level (2.83) between epochs 10 and 20; with routing it is still near it at epoch 30. This happens before conditional negatives and removal.

## Limits

- One seed. AN and CN are the same run until update 740, so the early effect was observed once, not twice.
- The size of the effect is much larger than in Exp29 (+3 points with preference weights, with CLUB and 512/256); that difference is not explained.
- The role of the x10 adapter learning rate is still open: STEER_EXP50_LR tests it, in particular whether routing with a x1 rate keeps the steering without losing texture.
