# Model PID of PRISM across the preference simplex — Trifeature

PRISM-enc, lam_club = 0.5, `dim` read-out, 1-shot probe (5 pooled draws), out-of-fold predictions, BROJA/CVX decomposition of I(X1, X2 ; yhat).
Sources are the generative factors: X1 = (R, U1) of the M1 image, X2 = (R, U2) of the M2 image.
All values in **bits**, with the shuffled-target floor already subtracted. Vertices: 5 seeds (mean ± sd). Interior: seed 42.

Ceilings: log2(15) = 3.907 bits for R, log2(10) = 3.322 for U1 and U2. Chance accuracy: 0.067 (R), 0.100 (U1, U2).

## 1. Vertices — full decomposition (5 seeds)

| preference | task | probe acc | R | U1 | U2 | S |
|---|---|---|---|---|---|---|
| (1.0, 0.0, 0.0) | Y = R (shape) | 0.999 ± 0.002 | 3.886 ± 0.012 | -0.000 ± 0.000 | -0.000 ± 0.000 | 0.000 ± 0.000 |
| (1.0, 0.0, 0.0) | Y = U1 (deformation) | 0.116 ± 0.002 | 0.741 ± 0.018 | 0.029 ± 0.003 | 0.000 ± 0.000 | -0.000 ± 0.000 |
| (1.0, 0.0, 0.0) | Y = U2 (texture) | 0.127 ± 0.003 | 0.607 ± 0.043 | 0.000 ± 0.000 | 0.099 ± 0.012 | -0.000 ± 0.000 |
| (0.0, 1.0, 0.0) | Y = R (shape) | 0.529 ± 0.012 | 1.448 ± 0.041 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| (0.0, 1.0, 0.0) | Y = U1 (deformation) | 0.297 ± 0.020 | 0.287 ± 0.054 | 1.111 ± 0.067 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| (0.0, 1.0, 0.0) | Y = U2 (texture) | 0.099 ± 0.002 | 0.143 ± 0.011 | 0.000 ± 0.000 | 0.002 ± 0.001 | 0.000 ± 0.000 |
| (0.0, 0.0, 1.0) | Y = R (shape) | 0.356 ± 0.026 | 0.942 ± 0.087 | -0.000 ± 0.000 | -0.000 ± 0.000 | 0.000 ± 0.000 |
| (0.0, 0.0, 1.0) | Y = U1 (deformation) | 0.100 ± 0.002 | 0.142 ± 0.019 | 0.000 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| (0.0, 0.0, 1.0) | Y = U2 (texture) | 0.427 ± 0.033 | 0.175 ± 0.017 | 0.000 ± 0.000 | 1.317 ± 0.078 | 0.000 ± 0.000 |

The diagonal — each preference against its own task — is bold in effect: R = 3.886 at (1,0,0), U1 = 1.111 at (0,1,0), U2 = 1.317 at (0,0,1), while every off-diagonal unique component sits at 0.000-0.099.

## 2. Vertices — own component only (rows = preference, columns = task)

| preference | Y = R | Y = U1 | Y = U2 |
|---|---|---|---|
| (1.0, 0.0, 0.0) | 3.886 ± 0.012 | 0.029 ± 0.003 | 0.099 ± 0.012 |
| (0.0, 1.0, 0.0) | 1.448 ± 0.041 | 1.111 ± 0.067 | 0.002 ± 0.001 |
| (0.0, 0.0, 1.0) | 0.942 ± 0.087 | 0.000 ± 0.002 | 1.317 ± 0.078 |

(Cell = the component matching that task: R for Y=R, U1 for Y=U1, U2 for Y=U2.)

## 3. All 15 preferences — accuracy and own component (seed 42)

| preference (λ_R, λ_U1, λ_U2) | Y=R acc | Y=R : R | Y=U1 acc | Y=U1 : U1 | Y=U2 acc | Y=U2 : U2 |
|---|---|---|---|---|---|---|
| (1.0, 0.0, 0.0) | 0.999 | 3.890 | 0.113 | 0.027 | 0.124 | 0.109 |
| (0.75, 0.25, 0.0) | 0.995 | 3.857 | 0.141 | 0.143 | 0.111 | 0.043 |
| (0.75, 0.0, 0.25) | 0.972 | 3.742 | 0.107 | 0.003 | 0.173 | 0.292 |
| (0.5, 0.5, 0.0) | 0.949 | 3.592 | 0.169 | 0.312 | 0.108 | 0.015 |
| (0.5, 0.25, 0.25) | 0.940 | 3.586 | 0.138 | 0.091 | 0.175 | 0.195 |
| (0.5, 0.0, 0.5) | 0.850 | 3.174 | 0.104 | 0.003 | 0.236 | 0.531 |
| (0.25, 0.75, 0.0) | 0.727 | 2.332 | 0.238 | 0.679 | 0.105 | 0.006 |
| (0.25, 0.5, 0.25) | 0.788 | 2.661 | 0.182 | 0.307 | 0.178 | 0.150 |
| (0.25, 0.25, 0.5) | 0.725 | 2.461 | 0.140 | 0.075 | 0.266 | 0.492 |
| (0.25, 0.0, 0.75) | 0.582 | 1.934 | 0.104 | 0.005 | 0.311 | 0.864 |
| (0.0, 1.0, 0.0) | 0.532 | 1.462 | 0.287 | 1.050 | 0.097 | 0.001 |
| (0.0, 0.75, 0.25) | 0.530 | 1.385 | 0.264 | 0.710 | 0.167 | 0.103 |
| (0.0, 0.5, 0.5) | 0.513 | 1.346 | 0.199 | 0.265 | 0.288 | 0.440 |
| (0.0, 0.25, 0.75) | 0.421 | 1.113 | 0.142 | 0.062 | 0.360 | 0.871 |
| (0.0, 0.0, 1.0) | 0.349 | 0.960 | 0.100 | 0.002 | 0.370 | 1.184 |

## 4. Monotonicity

| task | Spearman(own λ, own component) | range (bits) | corr(component, accuracy) |
|---|---|---|---|
| Y = R (shape) | +0.968 | 0.960 → 3.890 | +0.993 |
| Y = U1 (deformation) | +0.968 | 0.002 → 1.050 | +0.969 |
| Y = U2 (texture) | +0.952 | 0.001 → 1.184 | +0.957 |

## 5. Reference rows (model-independent)

| target | R | U1 | U2 | S | I total |
|---|---|---|---|---|---|
| Y = R (shape) | 3.874 | 0.000 | 0.000 | 0.000 | 3.902 |
| Y = U1 (deformation) | 0.013 | 3.107 | -0.000 | -0.000 | 3.318 |
| Y = U2 (texture) | 0.018 | -0.000 | 3.114 | -0.000 | 3.321 |

Decomposing the TRUE label instead of the model's prediction: pure redundancy for R, pure uniqueness for U1/U2, matching the generator by construction. This is the end-to-end check on sources, pairing, solver and floor correction.

