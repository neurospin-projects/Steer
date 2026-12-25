# EXP68B protocol: do the Exp68 conclusions depend on the evaluated representation?

Written on 2026-12-25, before the missing representations were evaluated. **Complementary and exploratory.** The primary results of Exp67 and Exp68 (joined encoders) stay unchanged. No SSL training, no change of architecture or objective.
Already known when this was written: all Exp68 results on the joined encoders, the AP of h1 and h2 alone at the vertices, and the released probe on the four heads of A1 and 54E at the centroid. The stored per-genre scores of the shared, unique and joined heads (5, 10, 100 %) had not been analysed across preferences.

## Models and representations
Strengths 0 (A1), 0.10, 0.25, 0.50, 1 (54E); seeds 42, 43, 44; the 16 preferences.
- Encoders (768 each): h1, h2, [h1, h2]. Heads (128 each): r1, r2, u1, u2, [r1, r2], [u1, u2], [r1, u1], [r2, u2], [r1, r2, u1, u2].
- Main comparison: [h1, h2] (1536 dimensions) against the four heads (512).
- The heads are functions of h1 and h2 at the same preference. They cannot contain more information than the encoders; they can only make it easier to use for a linear probe with few labels. "Accessible" is used in this sense.

## Evaluation
The Exp67 probe and budgets, unchanged: every block L2-normalised, joined, standardised on the labelled films, C and preference by 5-fold cross-validation inside the labelled films (validation split at 100 %), same subsets, same eligible genres. V1, regional consensus and leave-one-seed-out as in Exp68. The representation is fixed whenever preferences are compared. Stored scores are reused; only missing cells are computed. The joined encoders at 5 % (first subset) are recomputed as a check.

## Controls (5, 10 and 100 %)
- **Dimension:** [h1, h2] reduced to 512 dimensions, 256 per encoder, by PCA fitted without labels on the training films, and by a fixed random projection.
- **Normalisation:** the four heads without the L2 step (the encoder output is already normalised); [h1, h2] and the four heads centred and divided by one global scale instead of standardising each dimension.

## Questions and rules
Budgets 5-10 % (mean) and 100 % are read separately. "Better" = same sign in the three seeds and 95 % interval over genres (bootstrap) without 0. Comparisons are paired per genre and seed, on the left-out seed.
1. Absolute performance: four heads minus joined encoders, at the centroid and at the V1-selected preference.
2. Span: four heads against joined encoders, same definition as Exp68.
3. Task-specific selection: one preference per genre minus one common preference; size of the genre-by-preference effect; gain carried by this effect.
4. Seed agreement: rank correlation between seeds, regional consensus.
5. Best strength: the rule of EXP68_PROTOCOL.md applied unchanged inside each representation, on selection scores.
6. Redistribution: AP of every head and encoder at R, U1, U2 and the centroid as the strength grows. Redistribution would mean that a head gains against A1 while the joined encoders lose.
7. Robustness: the four conclusions of Exp68 are tested again for every representation: (a) no strength is better than A1 at the selected preference; (b) the span reaches halfway to 54E only when AP falls by more than 0.5; (c) one preference per genre is not better than a common one; (d) no strength satisfies all the frozen conditions of Exp68.
Preference information is called more accessible in the heads only if the span or the genre-specific effect is larger than in the encoders (rule above) AND also larger than in the encoders reduced to 512 dimensions.
Many cells are compared; intervals are not corrected.
