# PID Estimation Plan for AMPL/PRISM

2026-09-17 · @Someone

## Why this matters

"PID-grounded" is currently supported only by linear-probe accuracy on R/U1/U2 (Table 3 of the report), which shows the axis is predictive, not that it is PID. A classifier can pick up shortcut correlations that have nothing to do with redundancy/uniqueness in the information-theoretic sense.

The project's own strategy notes already flag this as the decisive gap: measuring PID of z(λ) across the λ grid is the one experiment that resolves both the novelty question (differentiation from PaLoRA) and the empirical-payoff question at once. PaLoRA makes no PID claims and optimizes purely against task loss, so there is no a priori reason its preference axis should align with an information-theoretic R/U decomposition — but that argument is currently rhetorical. Running the same measurement on our axis and showing a clean, monotonic trend converts "we differ conceptually" into "we differ empirically, and here is the number."

## Which estimator, where

| Setting | Estimator | Why |
| --- | --- | --- |
| Trifeature-15Shapes — dataset PID | Exact (no estimator needed) | Generative factors (shape, deformation, texture) are discrete and independent by construction, so the joint distribution is fully controlled |
| Trifeature-15Shapes — model PID | CVX | Discretize/cluster the representation or the model's outputs, then solve the convex program over the affinity tensor |
| MOSEI, UR-FUNNY, AV-MNIST, neuroimaging | BATCH | Continuous, high-dimensional data — two encoder MLPs, outer-product affinity, Sinkhorn-Knopp marginal enforcement, 3-layer FFN hidden-32, Adam, batch 256, lr 1e-3, 10 epochs |

On real data, report trends and rankings across λ (ordinal), not precise absolute magnitudes — there is no ground truth to calibrate against.

## Step-by-step recipe on Trifeature-15Shapes (do this first)

Cheapest to run and the one place a clean result directly answers the novelty question — no estimator noise on the dataset side.

1. Freeze checkpoints across the 15-point λ grid (already available from training).
2. For each λ, extract the model's prediction ŷ(λ) from a probe trained on z(λ) for each of the three ground-truth targets (shape, deformation, texture).
3. Treat the two raw input modalities (X1, X2) as sources and ŷ(λ) as the target. Compute the four-way decomposition I(X1, X2; ŷ(λ)) = R + U1 + U2 + S using CVX. This is model PID (Liang et al.) — which interactions the model actually uses at each λ, not what it could use.
4. Plot R(λ), U1(λ), U2(λ), S(λ) as trajectories across the grid — a new figure alongside Table 3. Target claim: moving λ toward the R vertex increases model-PID-R and decreases model-PID-U1/U2, and symmetrically at the other vertices. This is materially stronger than "probe accuracy goes up."
5. If the trajectory is messy or non-monotonic here, that is important to know before spending BATCH-estimator effort on real data and neuroimaging, where noise and estimator error make everything harder to interpret.

## Extending to real benchmarks and neuroimaging

Repeat steps 2–4 with BATCH instead of CVX for MOSEI, UR-FUNNY, AV-MNIST, and the neuroimaging tasks (cognition, Isomap, prematurity), using the ordinal-not-cardinal framing already used elsewhere in the project: report trends and rankings across λ, not absolute magnitudes.

Cross-check while doing this: the cognition result is reported as r = 0.093 ± 0.016 in one table and restated as r = 0.087 ± 0.007 two paragraphs later in the current draft — resolve this before adding new PID numbers next to it, or the inconsistency will undercut trust in the new table too.

## Turning this into the PaLoRA differentiation argument

Even without running PaLoRA directly: state clearly why its axis has no reason to align with PID — it is optimized purely against task loss, with no objective that separates R from U. That framing becomes much sharper once there is an own PID-of-λ curve to contrast it against.

If PaLoRA can be run under the same protocol, the strongest version of this argument is: our λ axis produces a monotonic, PID-measured R↔U trajectory (steps above), and a PaLoRA-style label-driven axis does not show the same clean information-theoretic trend when the same measurement is run on it. That converts "we differ conceptually" into "we differ empirically, and here is the number."

## Bonus: matched-filter correlation

Liang et al. (§4.4–4.5) correlate a task's PID profile against a model's PID profile across architectures (ρ = 0.81 with accuracy on 10 synthetic datasets). Run the analogous thing across the λ grid instead of across architectures: for each downstream task with a known or estimable PID profile (easy on Trifeature; harder but doable on neuroimaging via cognition/Isomap/prematurity), correlate the task's PID profile against the λ\* it selects.

A strong correlation would be a second, independent piece of evidence that λ\* is doing something information-theoretically meaningful rather than winning a validation-accuracy race — and could stand as its own small contribution alongside the main PID-of-λ result.

## Practical ordering and other fixes

- [ ] Trifeature dataset PID (ground-truth, exact) and model PID (CVX) — run first
- [ ] Plot R(λ), U1(λ), U2(λ), S(λ) trajectories next to Table 3
- [ ] Decide, based on that plot, whether the trajectory is clean enough to proceed to real data
- [ ] BATCH-estimator PID on MOSEI, UR-FUNNY, AV-MNIST, and the three neuroimaging tasks
- [ ] Fix the cognition r = 0.093 vs 0.087 inconsistency before adding new numbers to that table
- [ ] Sharpen the PaLoRA argument once the λ-PID trajectory exists, ideally with PaLoRA run under the same protocol
- [ ] Optional: matched-filter correlation between task PID profile and selected λ\*
- [ ] Separately, general report hygiene: fix the section numbering reset after Section 7, and cite FiLM \[18\] and LoRA \[10\] inline where they are actually used (Sections 4.3 and 5)
