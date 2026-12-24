# STEER_EXP50 NR: does removing exclusive routing recover texture? Variants AN and CN

Trifeature V2, seed 42, from scratch. Written before any result of AN or CN. Background: `STEER_EXP50_ACQ_protocol_*.md`. Variant E is on hold.

## 1. Runs

| | exclusive routing (existing) | no exclusive routing (new) |
|---|---|---|
| no removal | A | **AN** |
| continuous removal, Gaussian + polynomial kernel, target ratio 0.5 | C | **CN** |

**The only change** is which encoder adapters an objective may update:

| objective | A, C | AN, CN |
|---|---|---|
| L_R | both bases, R adapters, r1, r2 | both bases, R **and U** adapters, r1, r2 |
| L_U1 | base M1, U adapters M1, u1 | base M1, U **and R** adapters M1, u1 |
| L_U2 | base M2, U adapters M2, u2 | base M2, U **and R** adapters M2, u2 |

"Objective" is the complete one: acquisition plus its removal term. Everything else is identical: PaLoRA architecture and conditioning, preference weights, capacities, acquisition losses, mining, cross-modal conditioning, balancing, 15 preferences per update, schedules, optimiser, data order, 3,600 updates. No new loss, architecture or hyperparameter.

Consequences:
- At equal weights, the gradients of the base and of the four heads are the same with and without routing. Only the adapter gradients change.
- An adapter whose preference coefficient is zero is not active and receives no gradient, by ordinary backpropagation.
- The removal coefficient is still set from head gradients. Its gradient now also reaches both adapter families.
- AN and CN are the same model until removal is applied (update 740), as A and C are: all their logged losses are equal up to that point. Before epoch 40 there is therefore one comparison, not two.

## 2. Numerical checks (in double precision, 15 real preferences; repeated at the start of each job)

- AN and CN equal ordinary backpropagation of the whole preference-weighted objective, with no parameter list: relative difference below 1e-9 on all parameters.
- Against A and C: same gradient on the base and the heads, different on every adapter tensor.
- Each head is updated by its own objective only. Inactive adapters receive exactly zero.
- The monitoring changes no weight and no gradient.

## 3. Gradient diagnostic of the existing runs

`acq50.py`, no training: base-only norms at the centroid, eta_i = median |L_R| / median |L_Ui|, cosines, weighted gradients received, and probes. Exp50 C at epochs 10, 20, 30, 40, 50, 100, 150, 200; Exp50 A at 200 (it kept only its final weights; it equals C up to epoch 41).
- eta_2 of C below 1 in at least 5 of 8 snapshots: the texture gradient is not insufficient.
- at least 1.5 in at least 5 of 8: insufficient pressure is supported, and E is reconsidered.
- otherwise: undecided.

This runs on the local GPU before the launch, or at the start of the CN job. It does not decide whether AN and CN run.

## 4. Monitoring

Probes on 200 validation pairs (linear and MLP; wanted factor and shape, in h, r and u, at C, R, U1, U2) at epochs 5, 10, 15, 20, 25, 30, 35, 40, then 42, 52, 60, 100, 150, 200. Every 50 updates: norms and cosine of L_R and L_U at the centroid on the base, the R adapters and the U adapters.

Matched routed curves exist at epochs 20 and 40 (C), and every 10 epochs for the control of steer_exp50_heads (routing, continuous removal).

## 5. Reading: AN against A, CN against C

Final evaluation, held-out (3,000) and test (200), linear and MLP. Each criterion is read separately.

1. **Texture recovered:** h2 at least +10 points at C and at U2, both probes, and u2 higher at both points, both probes. Also reported: share of the gap to Exp48 F closed in h2 at C (F: 72.8/69.9); "mostly" means at least half, both probes.
2. **Acquisition preserved:** deformation in h1 and u1 (C, U1) and shape in r1 and r2 (C, R) at most 3 points lower, both probes.
3. **Encoder steering preserved,** for deformation and texture separately: own-vertex gain at most 3 points lower, span at least 80 %, and a factor that steered still steers. "Steers" = own vertex minus centroid at least +5 linear held-out, and positive for the MLP and on the test set.
4. **Selectivity:** strongest reading of the unwanted factor (whole head, main or tiny directions, PCA coordinates) in r1, r2, u1, u2 at C and at the own vertex. *Not worse:* no MLP reading up by 10 points or more. *Improved:* a head at least 10 points lower for the MLP, at most 3 higher for the linear probe, wanted factor kept. Shape in u1 and u2 is always reported.

Success = 1 to 4 (4 as "not worse").

| result | conclusion |
|---|---|
| AN and CN recover texture | routing is a cause of the texture loss in this setting, with or without removal |
| AN recovers, CN does not | removal costs texture once routing is gone |
| neither recovers | routing is not the main cause here; adapters (scale, learning rate, output growth), conditioning and the M2 starting weights remain |
| texture recovers, steering does not | routing trades acquisition against steering |

**Limits.** One seed. In Exp29 the same change at preference weights gave only about +3 points (65.3 against 62.3), inside the seed spread, so a full recovery is not certain. Exp27 introduced routing because it protected shared information and selective steering: criteria 3 and 4 are the main risk. A success needs seeds 43 and 44.

**Addendum (2026-12-24, before any result known to us; criteria unchanged).** Also read: h2 texture at the U2 vertex, where the R adapters are inactive; the epoch at which L_U2 leaves the shape-only level (2.83); and the size of h2 before normalisation in the snapshots. AN cannot separate routing itself from the output growth that routing may amplify. CN equals AN until update 740, so AN carries most of the information about texture.
