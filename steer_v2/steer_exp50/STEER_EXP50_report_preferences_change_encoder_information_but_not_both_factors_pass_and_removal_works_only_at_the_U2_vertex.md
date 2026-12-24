# STEER_EXP50 on Trifeature: preferences change what the encoders contain, but not both factors pass, and removal works only for u2 at its own vertex

2026-12-24. Seed 42, one run each: A = control, B = kernel removal inside the objectives. [Protocol and rules](STEER_EXP50_protocol_end_to_end_conditioned_encoders_with_removal_inside_the_three_objectives.md), written before any result; [full tables](STEER_EXP50_tables.md).

Values: linear / MLP, held-out 3,000 [test 200], in %. Chance: shape 6.7, deformation and texture 10. Encoders and heads are trained from scratch.

## Verdict

**B does not succeed.** Of the four conditions, none is fully met: neither factor passes the steering rule, one head of four is reduced, and two wanted factors of four are kept.

| Rule | A | B |
|---|---|---|
| Deformation steers in h1 | no | no (near miss) |
| Texture steers in h2 | **yes** | no |
| Clean heads, at the centroid and at the own vertex | reference | r1 only |
| Wanted factor kept against A | reference | r2, u2 yes; r1, u1 no |

## 1. Does the preference change the information in the encoders?

New probe at each preference, on the encoder outputs:

| run | factor | R vertex | centroid | own vertex | own vertex - centroid | passes |
|---|---|---|---|---|---|---|
| A | deformation h1 | 43.6 / 55.7 | 55.6 / 72.6 | 62.3 / 72.7 | +6.7 / +0.1 [+12.5 / -0.5] | no |
| A | texture h2 | 14.2 / 10.0 | 42.2 / 40.5 | 49.9 / 45.7 | +7.8 / +5.2 [+5.5 / +1.0] | **yes** |
| B | deformation h1 | 38.9 / 46.4 | 52.2 / 70.9 | 62.4 / 73.6 | +10.2 / +2.7 [+7.0 / 0.0] | no |
| B | texture h2 | 13.2 / 9.6 | 44.5 / 44.5 | 46.8 / 46.0 | +2.2 / +1.5 [+2.5 / -2.0] | no |

- **Yes, the encoder content changes.** Over the ten preferences, texture spans 35-38 points and deformation 19-27. Encoder CKA between the R and U2 vertices is 0.20 in A and 0.08 in B for h2.
- **Most of this span comes from the shared end.** Texture is close to chance at the R vertex and halfway to it, and changes little between the centroid and the U2 vertex. This is nearer to a switch than to a gradual trade-off.
- **Deformation in B misses the rule only on the test MLP** (exactly 0.0 on 200 images). With the MLP, the gain is small in both runs (+0.1 and +2.7).
- **Removal does not improve steering overall:** against A, the linear gain changes by +3.5 points for deformation and -5.5 for texture. One seed cannot separate these.
- **The same information moves in the space:** a probe fitted at the centroid loses 3.5-17 points (linear) at the own vertex although a new probe finds as much or more.

## 2. Are the heads clean?

Highest reading of the unwanted factor (whole head, main or tiny directions):

| head (unwanted) | A centroid | B centroid | A own vertex | B own vertex | clean |
|---|---|---|---|---|---|
| r1 (deformation) | 58.5 / 67.2 | 45.8 / 51.1 | 43.3 / 50.3 | 31.7 / 38.0 | reduced, not near chance |
| r2 (texture) | 35.9 / 35.5 | 34.4 / 27.6 | 12.6 / 11.1 | 12.2 / 11.3 | no: not at the centroid |
| u1 (shape) | 80.2 / 84.9 | 71.9 / 83.8 | 65.6 / 77.5 | 53.5 / 72.1 | no |
| u2 (shape) | 98.9 / 98.8 | 96.4 / 94.9 | 55.1 / 60.4 | **21.5 / 27.8** | only at its own vertex |

**Wanted factor in the unique heads and shape next to it, whole head:**

| run, preference | shape u1 | deformation u1 | shape u2 | texture u2 |
|---|---|---|---|---|
| A, centroid | 79.4 / 84.9 [75.5 / 80.5] | 69.3 / 76.4 [70.5 / 78.0] | 97.6 / 97.1 [99.0 / 97.5] | 38.5 / 38.1 [37.5 / 41.5] |
| B, centroid | 71.5 / 81.6 [64.0 / 81.0] | 66.8 / 71.6 [69.0 / 75.5] | 94.6 / 93.0 [96.0 / 93.0] | 40.7 / 41.5 [38.0 / 39.5] |
| A, own vertex | 65.5 / 74.9 [69.0 / 75.5] | 73.0 / 77.7 [75.5 / 78.0] | 55.1 / 60.4 [55.5 / 60.5] | 43.8 / 42.5 [39.0 / 40.0] |
| B, own vertex | 51.5 / 71.5 [48.5 / 67.5] | 69.7 / 77.5 [68.5 / 79.0] | **21.5 / 25.9** [23.0 / 31.5] | **43.4 / 42.6** [36.5 / 41.5] |

- **Best result: u2 at the U2 vertex.** Removal lowers shape by more than 30 points with both probes and keeps texture, from scratch and without labels. The fresh critic agrees in direction (AUC(u2, r1) 0.813 -> 0.716), but dependence remains.
- **It disappears at the centroid**, where shape in u2 is 95 / 93.
- **u1 again fails**, as in every Exp51 variant.
- **The preference itself cleans u2 in A too** (97.6 -> 55.1 from centroid to vertex), because the encoder then holds less shape.

## 3. What probably went wrong

These are observations and hypotheses, not tested causes.

- **The recovered groups were too coarse in B.** There are 15 shapes. From epoch 140, A finds 15 groups in both modalities; B mostly stays at 12, with an agreement with the true shapes of about 0.82 and 0.77. Shapes merged into one group are not separated by the penalty in u, and D_W pushes them together in r. The protocol named this risk. It fits the loss of shape in r1 (-2.5 / -4.3 at the centroid).
- **Shape at the centroid reaches the unique heads through the encoder.** The shared adapters are active there and off at the U vertices.
- **The penalty value is misleading:** D_B(u2) is about 0.003 at the end while shape is read at 93-95 % at the centroid. As in Exp51, a low penalty is not removal.
- **The unique information is modest:** texture in u2 is 38-44 %, against 57-60 % in the frozen-encoder Exp51 models. Deformation in u1 is 67-73 %, against 78-80 %. The protocols differ, so this is context only.

## Limits

One seed. Differences of a few points are not interpreted. Exp27 D differs in sizes and objectives and is not a matched reference.

## Status

Stop for discussion. Nothing in steer_exp50 has been changed.
