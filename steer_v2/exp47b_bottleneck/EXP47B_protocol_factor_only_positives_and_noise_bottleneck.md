# EXP47 Step B protocol: symmetric factor-only positives and a Gaussian information bottleneck

Frozen 2026-12-23, before training. Trifeature V2, seed 42, 12 runs.

## Decision to run despite the gate

The prespecified Step A gate was **not passed**: r1 met its condition, but u2 kept less shape than texture in one of six comparisons (seed 44, linear probe, 0.53 vs 0.55). The user decided on 2026-12-23 to run Step B anyway. The rule was not changed. The failed condition concerned whether u2 needs new positives, not whether noise acts on the leak.

## Question

Does training under a common capacity limit, with positives that share only the unique factor, (1) make each specialist better than the centroid, in bits, and (2) give four selective heads at the centroid?

## Model and objectives

- Two plain AlexNet encoders and four heads (r1, r2, u1, u2). No preference input, adapters, CLUB, HSIC or residual.
- L_R = InfoNCE(r1, r2), unchanged. L_U1 = InfoNCE(u1, u1 of a mined partner). L_U2 = InfoNCE(u2, u2 of a mined partner).
- Unique objectives contain **no instance-augmentation positive**. The anchor's own other view is excluded from the candidates. It serves only as a second anchor.
- The unique losses are plain mean InfoNCE. The earlier "mineonly" form carried a factor 2, which is removed.
- Channel: h̃ = normalize(h) + σε, ε ~ N(0, I₅₁₂), a fresh draw for every view, applied before all heads. σ ∈ {0, 0.25, 0.35}, rising linearly from 0 over the first 60 of 200 epochs.
- Runs: R (1,0,0), U1 (0,1,0), U2 (0,0,1), C (⅓,⅓,⅓), each at 3 σ.
- Matched to the Exp29 recipe: AdamW 3e-4, weight decay 1e-4, cosine, 200 epochs × 2,400 of 9,600 pairs, batch 128, temperature 0.1, same augmentations, final weights. Initialisation, batches, augmentations and partners are identical across the 12 runs.

## Mining (label-free)

- U1: residual-profile descriptor on M1. U2: masked autocorrelation + LBP on M2.
- Shape clusters: KMeans(15) on the frozen Exp07 CLIP embedding. Each step draws a partner cluster uniformly among the 14 others and takes the anchor's nearest image in it.
- Audit, seed 42 (labels used only here): precision 0.588 (U1) and 0.689 (U2); I(U;U⁺) 1.30 and 2.15 bits; I(R;R⁺) 0.08 bits for both.
- Domain knowledge is used: both descriptors, and K = 15, which equals the number of shapes.

## Evaluation

- Every model is read clean (σ = 0) and through the channel at 0.25 and 0.35, with the same noise draws. Heads are read as head(h̃).
- Refitted linear and MLP probes, held-out 3,000 and test 200, bits as decoder lower bounds, fresh critics, HSIC, effective rank, collapse, retrieval.
- Heads whose objective had zero weight are not evaluated.
- The σ = 0 models read through the channel are the control: noise at evaluation without training under it.

## Success criteria, per σ > 0 (held-out)

1. **Specialisation:** specialist − centroid ≥ 0.5 bits on h̃, for shape (h1), deformation (h1) and texture (h2). Shape from h2 is reported but not used, because a random encoder already reads it.
2. **Retention:** each unique specialist keeps ≥ 80 % of the own-factor bits of the clean σ = 0 specialist.
3. **Head disentanglement at the centroid, in the noisy channel:** every head keeps ≥ 0.80 of its wanted factor and ≤ 0.25 of the unwanted one. This is the fraction of above-chance accuracy relative to the clean encoder of the σ = 0 centroid, and must hold for both probes.

- **PASS** needs all three at the same σ. Specialisation alone is not success.
- Criterion 3 is also computed on clean representations. Holding only with noise = **suppression in the channel**. Holding clean as well = **removal**, for these decoders.
- **Kill:** specialist − centroid ≤ 0.2 bits for both unique factors at both σ, or a unique specialist below 1 bit at both σ.
- One seed: any result is a pilot result.

## Known risks, stated before the run

- In units of the representation norm, σ = 0.25 and 0.35 are noise ratios of 5.7 and 7.9. Step A went up to 4.8, where models trained without noise had already lost much of every factor. Models must adapt to the channel; collapse is possible.
- Shape (3.9 bits) and one unique factor (3.3 bits) need 7.2 bits. The channel bound is 11.4 bits at σ = 0.25 and 5.8 at σ = 0.35, so at 0.35 the centroid cannot keep both in full. Criterion 3 is therefore hardest there.

## Step C (prepared, not launched)

`train47b.py --arm cond`: same objectives and channel with the original preference conditioning (convolutional and final adapters, PaLoRA schedule, 15 preferences per step) and exclusive routing. Arms: chosen σ, σ = 0, and chosen σ with uniform loss weights. Its bar must exceed what Exp27 D already shows under noise (1.1–1.6 bits between opposite vertices, Step A).
