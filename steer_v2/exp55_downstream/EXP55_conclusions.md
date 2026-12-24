# EXP55 conclusions: one frozen model with a preference per task helps, mainly with few labels, but simply choosing the right head explains much of it

Trifeature, seed 42, frozen models, linear probes, held-out 3,000 [test 200]. Exploratory: these held-out images were used in earlier experiments.

## In short

1. **Per-task preferences pay off only when the encoder really changes.** 54E: 80.8 [80.7] at the centroid, 83.8 [84.5] at the selected points (four heads, all labels). A1: 81.3 to 81.6. C1: 78.7 to 78.9.
2. **The benefit is largest with few labels.** At 5 % of labels 54E gains +7.5 over its centroid and +8.7 over the plain model P, in every labelled subset.
3. **An important limit.** If P may choose its best head or encoder per task, it reaches 85.2 with all labels, and beats the steered concatenation of 54E at small budgets as well. With the same freedom, 54E is ahead by 4.2 to 4.5 points at 1 to 10 % of labels and level at 100 %.
4. **54E is the best STEER model here, not 54B.** Adding head removal costs 1.8 points (four heads, selected points).

## The twelve questions

1. **What does the full concatenation keep?** At the centroid, four heads: shape 96 to 100, deformation 74 to 80, texture 60 to 65. At R in 54E and 54B, deformation falls to 39 to 43 and texture to 28 to 30.
2. **Four heads or both encoders?** Close on average (-2.0 to +1.8). Heads are better for deformation (+3 to +8), encoders for texture (+2 to +10).
3. **Is concatenation better than the best single modality?** Not for the unique factors: it is often 2 to 5 points worse, and at best 1.5 to 3 points better. Shape is at the ceiling.
4. **Does concatenation keep the changes caused by the preference?** At R yes: in 54E deformation falls by 39 points and texture by 35 with four heads (33 and 46 in the single encoders). At U1 and U2 little: shape stays at 88 to 100.
5. **Are the intended vertices best for their tasks?** Nearly. The intended vertex is within 1.8 points of the best of the 16 points, except texture in the encoders of 54B (3.1). The point one step inside is often as good or better, clearly so for texture in the encoders (54E: 74.6 against 72.8).
6. **Does a preference per task beat the centroid?** 54E yes, +3.0 (+2.2, +3.8) [+3.8]; 54B yes, +4.7 [+2.3], from a lower centroid. A1 and C1: no clear mean gain with four heads.
7. **Does it beat one global preference?** 54E +2.0 [+3.0], 54B +3.0 [+4.0] with four heads. For each unique factor alone the difference to the global point is mostly not clear with the heads; the global point pays in shape.
8. **Does 54B beat A1 and P?** No clear advantage with all labels and four heads (+0.4 over A1, +0.8 over P). With both encoders +2.0 [+2.7] over P. **54E** beats both: +2.3 [+3.2] over A1, +2.7 [+5.3] over P.
9. **Specialists?** 54E at its selected points is above S: deformation +4.2 [+5.0], texture +4.0 [+8.0] with four heads. S had weaker shared references and is not an upper bound. When both may choose their representation, S is at 75.3 on texture and 54E at 74.1.
10. **Is the advantage larger with few labels?** Yes, see above. It holds without any validation label (5 and 10 %).
11. **FactorCL and CoMM?** 54E is +10.7 and +12.5 above them on average, P already +8.0 and +9.9. Most of it is deformation. Contextual comparison, other dimensions, one seed for ours.
12. **Which representation for real data?** The four heads concatenated, with the preference chosen on validation, as the main reading; the two encoders next to it. **Always report the control in which the plain model chooses its best single head**, because it is a strong and cheap competitor.

## Shape in the unique heads (linear/MLP, from the evaluation of Exp54)

| | A1 | C1 | 54E | 54B |
|---|---|---|---|---|
| u1 at C | 70/81 [72/84] | 60/78 [68/84] | 76/82 [81/85] | 86/87 [86/87] |
| u1 at U1 | 65/75 [69/76] | 52/74 [59/78] | 57/64 [60/62] | 56/66 [56/63] |
| u2 at C | 79/91 [77/93] | 41/65 [42/68] | 96/96 [94/95] | 85/88 [88/90] |
| u2 at U2 | 71/84 [73/86] | 20/37 [19/32] | 39/40 [39/39] | 19/20 [18/20] |

Cleaner heads did not give better downstream scores: C1 has the cleanest u2 at the centroid and the lowest texture with four heads.

## What this does and does not show

- It does not show that 54E is a success of Exp54: its preregistered verdict stays "no".
- One training seed. Intervals cover images only. The rule for "clear" has no correction for the many comparisons.
- The control with free choice of representation was added after the first results.
- The preference is chosen with 200 validation labels; at 5 and 10 % the result holds without them.

## Next, for the user to decide

Seeds 43 and 44 of P, A1 and 54E would turn the low-label result into a claim or remove it. The test to fix in advance: 54E against P, both with free choice of representation and preference, at 5 and 10 % of labels, mean over tasks. Nothing was launched.

## Files

Protocol, audit, probing, preference selection, label efficiency, baselines: the other `EXP55_*.md`. Numbers: `tables/` (`all_probes.csv.gz` has every fit). Figures (PDF): `figures/`: 1 and 2 simplex maps, 3 edges, 4 label efficiency, 4b the control, 5 suppression against gain, 6 the four settings, 7 single and concatenated representations.
