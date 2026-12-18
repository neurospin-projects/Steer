# EXPERIMENT 35 — CLUB strength, information leakage and semantic specialisation (protocol, 2026-12-19)

| item | value |
|---|---|
| datasets | MOSEI multitask (primary), AV-MNIST (secondary); Trifeature V2 as a diagnostic reference (existing checkpoints only; the sealed set is never read) |
| infrastructure | Jean-Zay (H100, `env_steer` torch 2.6.0) |
| reference | STEER V2.0 unchanged. The only training change in the ablation is β (λ_club); everything else equals Exp31 (architecture, dimensions, heads, LoRA, learning rates, exclusive routing, preference weighting, 15 preferences per update, annealing, optimiser, batch, epochs, augmentations, splits, fixed fusion) |
| evaluation | the adaptive read-out is never used in the main evaluation |

## Phase A — audit (done from the code)

- `CLUB_IMPLEMENTATION_AUDIT.md`:
  - **the real-data reference is β = 0.25, not 0.5** (Trifeature's value);
  - effective normalisation differs between datasets;
  - the memory-efficient critic step is exact;
  - two further real-data deviations from V2.0 (adapter lr ×1, V1 annealing instead of PaLoRA) are documented and **not changed**.
- `CLUB_GRADIENT_ROUTING.md`: the theoretical routing matrix; the numeric check comes from `clubgrad35.py`.

## Revised β grid (fixed before any new result; rationale in the audit §0)

| condition | β | runs |
|---|---|---|
| A, no CLUB | 0 | new |
| **B, reference (Exp31)** | **0.25** | **reused** |
| synthetic value | 0.5 | new |
| C, increased | 1 | new |
| D, strong | 2 | new |
| E, very strong | 5 | new |

- **Conditional runs:** 5 new β × 2 datasets × 3 seeds = 30, with snapshots at 10 % and 50 % of training (MOSEI-mt epochs 20 / 100, AV-MNIST 10 / 50; the final model is the third stage).
- **Preference-independent controls (§19):** the matched-capacity model (same LoRA encoder, preference fixed at the centroid, exclusive routing) at β ∈ {0, 1, 5} (new, 18 runs) and 0.25 (Exp31, reused).
- **Fixed-preference specialists at stronger β:** not trained. Exp34's specialists at β = 0.25 (and their no-CLUB controls) are the reference; adding them only if the evidence requires it.

## Diagnostics (scripts in `steer_v2/exp35_club_strength/`)

| phase / section | script | what |
|---|---|---|
| B §7–10 | `clubgrad35.py` | per preference (7 points), group (each LoRA layer's base W / R adapter / U adapter, other base, each head) and stage (10 % / 50 % / final): routed norms and RMS of g_R, g_U1, g_U2, c_1, c_2; γ_k = ‖β c_k‖ / ‖routed SSL‖ (None if undefined); CLUB share; cosines; tensors reached; critic gradient; CLUB estimate |
| C §11, 15, 16 | `real35.py` (+ `dep_core.py`) | head pairs r1–u1, r2–u2, r1–r2, r1–u2, r2–u1, u1–u2: linear / RBF CKA, cross-validated ridge and MLP decoders (train → validation → test) with shuffled-pair controls, HSIC permutation test; cross predictions u1 ← h2 / r2, u2 ← h1 / r1; critic reliability; collapse controls |
| C §12–14 | `exp33/downstream.py`, `exp34/diagnostics34.py` | task × representation matrix per preference (h1, h2, r1, r2, u1, u2, R, R+u1, R+u2, u1+u2, fused, **matched-dimension controls R+r1 / R+r2**); ΔU1, ΔU2, ΔR in accuracy and in probe information lower bounds (linear and MLP) |
| reference | `synth35.py` | Trifeature D (β 0.5) and its no-CLUB ablation: the same dependence suite, the **trained** critic audited directly, shape / deformation / texture accessibility per head (test and held-out), layer-wise CLUB gradient ratio (conv1–5, final) |
| F §22–25 | `exp33/encoder_diag.py`, downstream | raw unweighted L_R / L_U1 / L_U2 / CLUB on identical validation views at the dense simplex; 15-preference fixed-representation responses; label budgets 1 / 5 / 10 / 25 (+ 50 / 100) and full |
| G §26 | `signal35.py` | exact per-epoch preference exposure of the trainers' schedules |

**Prespecified criteria and Cases A–G:** in the header of `analyze35.py`, written before any result.

**Phase G, first result (schedule, computed locally):**
- 3 of the 15 preference slots are pure vertices in every update;
- the U-vertex supplies 32–35 % of the U adapters' λ²-weighted signal throughout training;
- so a schedule-level signal shortage (criterion < 10 %) is **not** present;
- MultiBench uses V1 annealing (q = 1): the near-vertex share stays 20 %, against 80 % under Trifeature's PaLoRA schedule.

## Launch (Jean-Zay)

1. **On neurospin:** push the code.
   ```
   bash steer_v2/jeanzay/push_exp08.sh
   ```
2. **On Jean-Zay:** smoke run; it must end with `SMOKE OK`.
   ```
   sbatch --time=03:00:00 --export=ALL,MODE=smoke,EXP35_DATE=20261220 steer_v2/jeanzay/exp35.slurm
   ```
3. **Submit:**
   ```
   EXP35_DATE=20261220 bash steer_v2/jeanzay/submit_exp35.sh
   ```
   Trainings and existing-checkpoint diagnostics start immediately; new-model diagnostics wait for all trainings.
4. **Pull:**
   ```
   bash steer_v2/jeanzay/pull_exp35.sh
   ```

**Stop condition:** report, then wait. No V2.1, no new loss, adapter, FiLM or read-out. Stronger CLUB is never combined with a sampling or annealing change; the vertex-only, vertex + centroid and preference-aware CLUB variants are only proposed.
