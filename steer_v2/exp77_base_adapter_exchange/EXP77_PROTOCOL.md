# EXP77: exchange of base and adapters between A1 and 54E (existing checkpoints, no training)

Written 2026-12-25 before any result. Secondary diagnostic, requested by the user.

- For each seed, encoder = base of X + adapters of Y, X and Y in {A1, 54E}; base = everything in the encoder that is not a LoRA matrix. Heads of A1 or of 54E: 2 x 2 x 2 = 8 models per seed. The four unmixed encoder and head pairs must reproduce the stored scores.
- TriFeature (3,000 held-out images, 200 test images) and MM-IMDb (mean AP over 23 genres). Preferences: centroid, R, U1, U2. Encoders [h1, h2] (independent of the heads) and four heads. 10 and 100 % of the labels, probes of Exp69.
- Read-out: loss of 54E against A1 at the centroid, split in the effect of the base and of the adapters; span between vertices for each combination.
- **Limit:** the two parts were trained together. A poor mixed model does not show that a part is damaged; only a mixed model that keeps the quality is informative.
