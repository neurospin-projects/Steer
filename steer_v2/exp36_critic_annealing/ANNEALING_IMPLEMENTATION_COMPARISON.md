# Annealing implementation comparison (Experiment 36, Phase E §20–22 — from the code, 2026-12-19)

Both trainers call the same function, `MB.anneal_simplex(prefs, tau, q, mode="power")`. It maps each target preference λ to λ_i^g / Σ_j λ_j^g with g = tau / q (g ≤ 0 gives the centroid).

| | MultiBench STEER V2 (Exp31–35) = STEER V1 | synthetic STEER V2.0 (Exp11+, user decision 2026-12-11) |
|---|---|---|
| call | `anneal_simplex(grid_sel, tau = step/(steps−1), q = 1)` | `anneal_simplex(grid_sel, t = (step+1)/steps, q = 1/5)` |
| exponent g over training | 0 → **1** | 0 → **5** |
| early | centroid for every slot (g ≈ 0) | centroid for every slot |
| end | **the raw grid** (g = 1 is the identity) | interior points pushed toward their dominant vertex (g = 5) |
| vertices | unchanged at every step (3 of the 15 slots) | unchanged |
| trainer flag (Exp36) | `--anneal-schedule v1` (default) | `--anneal-schedule palora` |
| no annealing | — | `--anneal-schedule none`: the raw grid at every step |

**Origin of the difference:** the real-data trainer was written on 2026-12-15 by reusing V1's MultiBench defaults (q = 1). That was after the 2026-12-11 decision to make PaLoRA the synthetic V2.0 default. It is an oversight, not a design choice (like adapter lr ×1).

## Schedules, computed exactly (`anneal36.py --schedules-only`; same numbers for both datasets)

| schedule | mean max coordinate (start / 10 % / 50 % / end) | share of slots with max ≥ 0.9 (start / end) | U1-vertex share of the U1 adapter λ² signal (end) |
|---|---|---|---|
| v1 | 0.54 / 0.58 / 0.64 / 0.70 | 0.18 / 0.20 | 0.32 |
| palora | 0.57 / 0.64 / 0.82 / 0.89 | 0.20 / 0.80 | 0.23 |
| none | 0.70 constant | 0.20 / 0.20 | 0.32 |

**Reading:**
- Under v1, interior preferences never move beyond their grid position; the real-data models never see near-vertex interior mixtures.
- Under PaLoRA, 80 % of slots are near-vertex by the end. The U1 vertex's *share* of U1 signal drops (0.32 → 0.23) because the interior points now also carry near-vertex U1 signal; the absolute U-adapter signal rises (gradient-level table: ≈ 1.4× at the end).
- v1 and none coincide at the end of training. They differ only early, where v1 is centroid-heavy.

## Structural property used to read the gradient comparison

Each schedule's 15-point set stays symmetric (mean λ_k = 1/3). So the aggregate update's **direction** differs from the centroid gradient only through the λ-dependence of the adapted forward pass. The schedules mainly change the **magnitude** reaching each adapter family (∝ λ_k², loss weight × forward coefficient). `anneal36.py` therefore reports both the cosines and the per-family norm ratios against v1.

Stage proxies: no β = 0.25 snapshots exist, so the 10 % / 50 % stages use the Exp35 β = 0.5 snapshots. The final stage uses both β = 0.5 and the Exp31 β = 0.25 model.
