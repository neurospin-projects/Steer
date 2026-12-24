# STEER_EXP54: preference-dependent variance decomposition of the encoder output

Written 2026-12-24 before any Exp54 result (and before any final C1 result). Trifeature, seed 42.

## 1. Question

With adapter rate x1, A1 learns everything but gains only about 2 points from the centroid to a factor's own vertex. Can the preference make the ENCODER drop the competing information, without losing the requested one?

| run | head removal | encoder removal |
|---|---|---|
| A1 (existing) | no | no |
| C1 (running) | yes | no |
| 54E | no | yes |
| 54B | yes | yes |

Everything else is C1: architecture, x1 rate, losses, mining, 15 preferences, routing, 200 epochs, 3,600 updates, removal from epoch 40 with 20 calibration updates and a 180-update ramp. No labels, critic, noise or new network. Code: `steer_exp54/train54.py`; it imports the functions of C1.

## 2. Penalty

h_i = normalised output of encoder i, two views of 128 images. Reference: detached r of the other modality at the centroid. Neighbours, Gaussian-polynomial kernel and bandwidth rule (median distance at the centroid, every 10 epochs) are those of the heads. V, W and B = V - W come from one kernel matrix.

    P_i(lam) = gamma_i [ l_R W + l_Ui B ] / (V + eps),    eps = 1e-6
    loss = mean over the 15 preferences of [ l_R L_R + l_U1 L_U1 + l_U2 L_U2 (+ head penalties in 54B) + P_1(lam) + P_2(lam) ]

The preference weights appear once. B is not clamped.

**Gradient.** With d = l_R - l_Ui:

    P_i / gamma_i  = ( l_Ui V + d W ) / (V + eps)
    grad P_i / gamma_i = d grad[ W / (V + eps) ] + l_Ui eps grad V / (V + eps)^2

- d = 0: only the eps term remains.
- d > 0: descent lowers the within share W/V (modality-specific variation). d < 0: it raises it, so it lowers the between share (shared variation).
- l_R = l_Ui = 0: the penalty is not computed.

**Routing.** One scalar per encoder, differentiated once, into the base and both adapter families of encoder i. The adapter coefficients are l_R and l_Ui, so an inactive family receives exactly zero. Heads and references receive nothing. Acquisition and head penalties keep the exclusive routing.

**Incompatibility found, and the reason for this routing.** If W went only to the R adapters and B only to the U adapters, the cancellation would hold on the base but not on the adapters: 100 % of the gradient would remain there. Consequence of the choice made: at mixed preferences the R adapters also receive a gradient that does not come from L_R, and the reverse. When one weight is close to zero its adapters are driven mostly by the penalty (ratios of 7 to 70 seen in the smoke test), but that gradient carries the same small factor.

**Properties to keep in mind.**
- The grid is symmetric in l_R and l_Ui, so the penalties of the 15 preferences largely cancel on the common base. Lasting suppression must come from the adapters.
- The penalty controls shares of kernel variance, not information. A factor kept in low-variance directions can still be read by a probe (Exp51). A lower penalty is not a result.
- B can become negative: images with the same reference would then be less alike than others. It is logged (within share above 1), not blocked.
- After annealing the grid does not contain the exact centroid; the (1/2, 1/2, 0) type of points cancels exactly.

## 3. Calibration of gamma

Read-only, on the base of encoder i, every 5 updates (20 in a row at the start), at the vertices only, never at the centroid:

    a_i = median |grad L_R| / median |grad W-share|     at R
    b_i = median |grad L_Ui| / median |grad B-share|    at Ui
    gamma_i = min( 0.5 sqrt(a_i b_i),  a_i,  b_i )

The removal/acquisition ratio is 0.5 in the geometric mean of the two ends and never above 1 at either (medians). First value after 20 updates, then every 50 from the last 10 measurements; at most x2 per change and 10 times the first value, as for the heads. One gamma for all preferences. Realised ratios are logged at both ends, and at all 15 preferences every 50 updates. Head coefficients: unchanged.

## 4. Start

Both runs branch from the epoch-30 state of A1, which is only read. They equal A1 and C1 until calibration starts (rounding only during it), and differ from update 740.

## 5. Checks done

| check | result |
|---|---|
| encoder penalty off: step of C1 (double precision); compressed training against the C1 trainer, 4 snapshots | 0.0 ; 0.0 |
| added gradient against the penalty written separately with loops | 6e-14 |
| centroid and (1/2, 1/2): remaining gradient on base, R and U adapters | below 1e-4 of one side in random data, about 1e-6 on real batches; equals the eps term |
| a small step at R / at Ui | lowers the within / between share |
| both weights zero; inactive adapters; heads; references | exactly 0 |
| calibration rule, limits, measurements without side effects | pass |
| compressed runs with active removal, continuation after interruption | finite, sizes 3 to 6 |

## 6. Reading, fixed now

Held-out 3,000, test 200 next to it, refitted linear and MLP probes, final model.

**A. Acquisition steering (unchanged).** Own vertex minus centroid at least +5 linear held-out, MLP and test positive.

**B. Selective steering (new).** For h1 at R and U1, h2 at R and U2. At a vertex it holds if all are true:
- unwanted factor at least 10 points below the centroid, both probes, and lower on the test set;
- wanted factor at most 3 points below the centroid, both probes;
- effective rank at least half that of A1 at the same vertex (no collapse).

Success of B: the four vertices hold, and at the centroid shape and the unique factor stay within 3 points of A1 in both encoders, both probes.
A and B are reported separately; neither replaces the other. Suppression is always given with its cost.

**C. Continuity (descriptive).** Edges R-U1 and R-U2 at 0, .1, .25, .4, .5, .6, .75, .9, 1, refitted and fixed probes: Spearman with the weight; largest step over total change (near 1 = switch), given if the change is at least 5 points.

**Heads.** Rules of STEER_EXP50 against A1, all four heads, wanted and unwanted, strongest reading, PCA as a diagnostic only. "Removed" only if linear, MLP and fresh critic all fall.

**Factorial.** Effect of encoder removal without and with head removal, and the interaction. A1 and C1 are matched controls. P and the specialists (STEER_CEILING) are contextual.

Known difficulty: shape in h2 is at 100 % everywhere, so suppression at U2 is the hardest condition.

## 7. Monitoring

Epochs 30, 40, 42, 50, 60, 80, 100, 120, 150, 175, 200: probes of h, r, u at four points, points lost from C to each vertex with the cost, sizes, adapter/base, rank, CKA. Every 10 updates: losses, penalties, gamma, ratios. Every 50: cancellation residual, conflicts, V, neighbourhood quality. Warnings in the log, against epoch 30: output more than 10 times larger, rank below half, wanted factor at the centroid 10 points lower.

## 8. Limits

One seed; success needs seeds 43 and 44. Real data are not run: no factor label or factor-specific rule enters the method, but the shortcuts found on MOSEI and UR-FUNNY must be repaired first. No Exp53 material existed in the repositories when this was written.

## Correction added after the results (2026-12-24)

Section 2 expected the penalties of the 15 preferences to largely cancel on the common base. This holds only when the representation is the same at both ends. At the final weights it is not: the two ends give orthogonal gradients and 53 to 57 % of the summed norm remains on the base. Cancellation at a point with l_R = l_Ui is exact, as stated.
