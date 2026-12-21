# EXP41 theory: when does linear cross-modal residualisation isolate unique information?

## 1. Model

```
h1 = A1 R + B1 U1 + n1,   h2 = A2 R + B2 U2 + n2
```

- R ∈ ℝ^r, U1, U2 ∈ ℝ^u.
- (R, U1, U2, n1, n2) are zero-mean.
- Initially they are mutually independent: Σ_R = I and Σ_U = I.
- The noise covariance is Σ_n.

**The population linear predictor of h1 from h2.** By independence:

```
C22 = A2 A2ᵀ + B2 B2ᵀ + Σ_n2,   C12 = Cov(h1, h2) = A1 A2ᵀ
P21 = C12 C22⁺ = A1 A2ᵀ C22⁺
```

Here ⁺ is the Moore–Penrose pseudo-inverse, or (C22 + εI)⁻¹ for ridge. The residual is:

```
e1 = h1 − P21 h2 = A1 (I − K) R + B1 U1 − A1 A2ᵀ C22⁺ B2 U2 + n1 − P21 n2,     K := A2ᵀ C22⁺ A2
```

So each term of e1 has an explicit coefficient:

| term | coefficient | meaning |
|---|---|---|
| R | A1 (I − K) | leftover shared |
| U1 | B1 | always kept exactly: Cov(P21 h2, U1) = 0 under independence |
| U2 | −A1 A2ᵀ C22⁺ B2 | injection from the other modality |
| noise | n1 − P21 n2 | noise |

K is the "shrinkage" of the best linear estimate of R from h2: E_lin[R | h2] = A2ᵀ C22⁺ h2, and K = Cov(E_lin[R|h2], R).

## 2. Conditions

**(a) Shared information removed: K = I.**
- K = I holds iff R is exactly linearly recoverable from h2. That requires:
  - A2 has full column rank;
  - col(A2) ∩ col([B2, Σ_n2^{1/2}]) = {0};
  - no noise along A2.
- In practice K = I − (residual error covariance of the regression R ← h2). The shared variance left is tr(A1 (I−K)² A1ᵀ) up to Σ_R.
- Noise (2a) and partial observability of R in h2 (2b) both make K ≠ I and leave R in e1. theory41: noise sd 1 leaves R² 0.04; half of R unobserved leaves 0.50.

**(b) Unique information preserved: always, in the population, under independence.**
- B1 U1 is never touched. Its *linear accessibility* from e1 can still drop, because the leftover R, the injected U2 and the noise act as nuisance in the same space.
- With correlated factors, Cov(R, U1) = Σ_RU1 ≠ 0. Then C12 = (A1 + B1 Σ_U1R) A2ᵀ (up to Σ_R), and P21 also subtracts B1 E_lin[U1 | R̂].
  - The part of U1 linearly predictable from R is removed: a fraction ρ² of U1's variance per coordinate.
  - theory41 scenario 3a: ρ = 0.5 keeps 0.75.
  - This removal is *by construction*: that part of U1 is not unique in the linear sense.

**(c) Injection from the other modality: A1 A2ᵀ C22⁺ B2 ≠ 0.**
- In the population with col(A2) ⟂ col(B2) (or merely separable) and no noise, A2ᵀ C22⁺ B2 = 0, so there is no injection.
- Injection appears when:
  - shared and unique directions of h2 overlap;
  - the predictor is rank- or capacity-limited (scenario 4: rank-2 P injects 0.50 of U2);
  - P is estimated from too few samples, i.e. overfitting fits sample covariance between U2 and h1 (scenario 5a: 0.64).
- Ridge regularisation trades injection against under-removal (scenario 5b: injection 0.29 but shared left 0.85).

**(d) Correlated R and U2 (scenario 3b).** With h2 separable in R and U2, P21 still estimates R correctly; the U2 component correlated with R is *not* injected (it is fully explained by R). Nothing is lost from U1. Ideal decomposition holds for e1, while e2 then loses the R-correlated part of U2 (by (b)).

**(e) Preference dependence (scenario 6).**
- If the preference changes only the unique gain of h1 (B1 → s B1), a predictor fitted at one preference stays exact at another: P21 does not depend on B1.
- If it changes the shared gains (A1, A2) or the overlap of h2's subspaces, P21 fitted at λ is wrong at λ′. The residual then leaves or over-removes R by A1(λ′) − P21(λ) A2(λ′) ≠ 0.
- In STEER the encoders *are* preference-conditioned, so the predictor must either be preference-specific or be trained on the pooled preferences. Exp41 trains it on the 15 preferences of every step (pooled). That is the least-squares compromise across λ, exact only when the shared part is preference-invariant.

**(f) Nonlinearity.**
- Real encoders are not linear in (R, U1, U2). E_lin[h1 | h2] removes only the part of h1 that is *linearly* predictable from h2.
- Any nonlinear encoding of R in h1 (or in h2) leaves shared information in e1, recoverable by a nonlinear probe. The Exp41 evaluation reports linear and MLP probes for this reason.
- Linear residualisation never guarantees statistical independence of e1 and h2, nor PID uniqueness. It guarantees only zero cross-covariance, Cov(e1, h2) = 0, at the fitted population optimum.

## 3. Why the earlier designs failed (hypotheses tested in Exp41)

**H37 (Exp37: distil the residual).**
- The student is trained on MSE(u1(X1), e1), so its optimum is u1* = E[e1 | X1].
- By §1, E[e1|X1] = B1 U1 + A1(I−K) R − (injected U2 term, which is unpredictable from X1 since U2 ⟂ X1) + E[n1|X1].
- The irreducible error is Var(A1 A2ᵀ C22⁺ B2 U2 + P21 n2): the injected part acts as label noise, not as a learnable signal.
- **Prediction:** the gap target → specialist is small if injection is small, i.e. if e1 is predictable from t1(X1).
- **Already measured (prep37):**
  - e1 ← t1 ridge R² = 0.94; e1 ← t2 R² ≈ 0;
  - e1 carries no texture (9 %, chance), so injection is ~0 for M1.
- So unpredictability cannot explain 85 → 74. The remaining candidates are augmentation (deformation = size × position, partially erased by crops: Exp05) and student optimisation; then conditional optimisation for 74 → 57. diag41_exp37 measures each.
- For M2, e2 keeps 72 % shape and gains 14 % deformation. Shrinkage (ridge α = 100) leaves shared R, case (a), plus some injection, case (c).

**H38 (Exp38: subtract P(r) from h).**
- Here P is fitted on r = g_R(h), a *function of h itself*. Write r = G h with G not restricted to the shared subspace.
- Then E_lin[h | r] = Σ_hh Gᵀ (G Σ_hh Gᵀ)⁺ G h: the projection of h onto the row space of G in the Σ_hh metric.
- The residual keeps U1 only in the directions G discards. Nothing forces r to discard U1.
- **Prediction:**
  - unique information removed = the unique content of r;
  - it varies with the preference if r's content does.
- **Measured (diag41_exp38):**
  - deformation removed is +6 to +8 pp at the U1 vertex, and also at the U2 vertex (+4 to +6), against ≈ 0 at the centroid;
  - r1 carries as much deformation as h1 at those points;
  - the removal tracks *low λ_R* (shared adapters off) rather than high λ_U1;
  - it explains 60–75 % of the M1 inversion, and the u head loses the rest.

**H41 (cross-modal residual inside STEER).**
- P21 acts on h2, which carries U1 only through dependence. Trifeature samples (R, U1, U2) independently, so by (b) the population residual keeps U1 entirely.
- Failure modes then predicted by §2:
  - (a) under-removal when shape is not linearly recoverable from h2 at a given preference;
  - (c) injection of texture when P21 is capacity-limited or overfit (pooled over 15 preferences, trained online with one Adam step per encoder step);
  - (e) preference mismatch of a pooled predictor.
- Each is measured: the predicted-component probes P1 / P2, the residual probes e1 / e2, texture accessible from e1, the counterfactual swaps, the per-preference R² of the trained predictor against the post-hoc ridge, and the labelled oracle residual (E[h1 | shape]), which isolates (a) from the contrastive objective.

## 4. Inference requirement

e1 depends on X2 and e2 on X1. The Exp41 unique representations therefore **require both modalities at inference**. They are not unimodal representations, and a gain from them is not evidence of modality-unique information unless the leakage tests (texture in e1, deformation in e2, counterfactual swaps) are null.
