# EXP67B: stability and task dependence of the selected preferences (complement to EXP67)

Written on 2026-12-25 after the Exp67 results were seen: **exploratory**. No training. The Exp67 report and its verdicts stay unchanged. Existing models A1 and 54E, seeds 42, 43, 44. Budgets 5 %, 10 %, their mean, and 100 %, always reported separately. Selection scores = cross-validation inside the labelled films (5, 10 %) or validation split (100 %).

## A. Stability (stability67.py)
- Independent pick of a seed: its best preference on its own selection scores. Acceptable region: regret at most the V1 tolerance (mean over preferences of the SD between seeds), unchanged.
- Note: regional67.py (frozen) uses the sample SD, so its tolerance is 1.22 times the original V1 tolerance (population SD). It is left as it is; every acceptance count in this analysis uses the original V1 tolerance.
- Consensus support is not evidence of agreement by itself: a consensus always exists. Two safeguards: (1) chance level from the nulls below, (2) held-out acceptance: consensus of two seeds, accepted or not by the third.
- Category of a genre, first that applies: flat (at least 75 % of the grid acceptable in two seeds), exact (three equal picks), three-seed acceptance, two-seed acceptance with a regional consensus, no meaningful agreement.
- Dominant component: the largest coordinate of the pick (ties give a set, the centroid gives none); agreement if the three seeds share one.
- Null 1 (requested): preferences permuted at random, independently for each seed and genre, scores kept. It destroys the smoothness of the landscapes, so it is easy to beat.
- Null 2: each seed's simplex is turned or mirrored (the 6 symmetries), the same way for all genres. Smoothness, neighbours and the dependence between genres are kept. 36 combinations, exact test, smallest p = 1/36.
- Null 3 (genre-specific agreement): after removing the genre mean and the common preference effect, genres are matched at random between seeds. It asks whether seeds agree on WHICH genres prefer what.

## B. Task dependence (taskdep67.py)
- Requirements from raw frozen CLIP features on the VALIDATION split only: poster AP, plot AP, both; advantage = poster − plot; poster given plot = both − plot; plot given poster = both − poster. They are predictive diagnostics, not amounts of unique or shared information.
- Primary analysis: rank correlation over genres between the advantage and the position of the preference, permutation of genres (10,000).
- Groups for display, fixed now: poster-dominant (advantage ≥ 5 points), plot-dominant (≤ −5), balanced (between). "Combining" is an overlapping flag: both increments at least 5 points.
- Group preference: V1 consensus on the group's mean landscape (genre means removed), without the evaluated genre and without the evaluated seed. Null for the own-group advantage: random groups of the same sizes.
- Decomposition: AP(genre, preference) = mean + genre + common preference effect + interaction (double centering), per seed. Reproducible size = square root of the mean cross-seed product.
- Practical comparison: paired differences on the left-out seed, 95 % interval from a bootstrap over genres (mean of the seeds), and the three seed values. AP first, then AUROC and F1.
- Many quantities are examined; p-values are not corrected and describe strength of evidence only.
- Added after part A was run: the seeds share their labelled and validation films, so film noise could create agreement. Control: interaction of one seed on the selection films against the interaction of ANOTHER seed on the test films (disjoint films, different training), with null 3.
