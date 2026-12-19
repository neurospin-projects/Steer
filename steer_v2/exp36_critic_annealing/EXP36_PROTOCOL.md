# EXPERIMENT 36 — Is insufficient critic optimisation preventing semantic steering on real data? (protocol, 2026-12-19)

| item | value |
|---|---|
| question 1 | does the CLUB critic track the representation well enough for CLUB to act (critic steps per encoder step K ∈ {1, 3, 5, 10})? |
| question 2 | does the real-data annealing deviation (V1 power q = 1 vs synthetic V2.0 PaLoRA) matter (v1 / palora / none)? |
| datasets | MOSEI multitask, AV-MNIST; Trifeature arm D as the reference where the original critic is stored |
| reference | STEER V2 real-data configuration of Exp31 at **β = 0.25**; one factor changed per arm; never combined (Phase F factorial only recommended) |
| infrastructure | **Jean-Zay** (H100, `env_steer`), per the standing instruction to work on Jean-Zay. The spec mentioned TGCC; the TGCC fallback (`steer_v2/tgcc/`) stays available |
| Exp35 | its running jobs and checkpoints are untouched; Exp36 writes only under `icml_outputs/exp36_critic_annealing/` |

## Order (stop condition)

1. **Now: diagnostics on frozen existing checkpoints** (Phases A, B, E). `submit_exp36_diag.sh`.
2. Report them.
3. **Only after approval: controlled trainings** (Phases C, D and the annealing grid). `submit_exp36_train.sh`, prepared but not submitted.

No V2.1, no combination of modifications.

## Code changes (trainer `exp31_real_world/train_mb_v2.py`; defaults reproduce Exp31–35 exactly)

| flag | effect |
|---|---|
| `--critic-steps K` | K critic Adam steps per encoder step on the same pooled detached representations (default 1) |
| `--anneal-schedule {v1,palora,none}` | v1 = the current schedule; palora = the exact synthetic V2.0 call; none = raw grid (default v1) |
| `--epoch-diag` | per-epoch critic / CLUB / dependence / gradient-ratio log (`ONLINE_CLUB_OPTIMIZATION_AUDIT.md`) |
| (always) | critics saved with every checkpoint set; critic optimiser state in the final dir and snapshots; `critic_steps`, `anneal_schedule` and the first-batch preferences recorded |

`clubgrad35.py` gained `--critic original`, which uses the run's saved critic instead of a refit.

## Diagnostics now (existing checkpoints)

| phase / section | script | checkpoints | what |
|---|---|---|---|
| A §4 | `ORIGINAL_CRITIC_AUDIT.md` | — | real-data originals are **not stored**; Trifeature D's are |
| A §5–6, B §9–10 | `critic36.py` (9 jobs) | Exp31 β 0.25 × 2 datasets × 3 seeds; Trifeature D × 3 | A / A+k / fresh critics on identical inputs: validation InfoNCE, CLUB, pair AUC, generalisation gap at k = 0 … 1000; pooled vs per-preference (7 points); lr 0.1 / 1 / 3 / 10× |
| A §7 | `critic36.py` | same | routed CLUB gradient per layer group from A, A+100, fresh after 1 / 10 / 100, converged: magnitude, cos with converged and with A, ratio to the routed SSL gradient, cos with SSL |
| B §8, §11–12 | `ONLINE_CLUB_OPTIMIZATION_AUDIT.md`, `verify36.py` | — | exact loop order; alternation check (**PASS** locally) |
| E §20–22 | `ANNEALING_IMPLEMENTATION_COMPARISON.md`, `anneal36.py --schedules-only` | — | exact schedules (computed locally; table in the doc) |
| E §23 | `anneal36.py` (24 jobs) | Exp35 β 0.5 at 10 % / 50 % / final + Exp31 β 0.25 final, × 3 seeds × 2 datasets | aggregate routed update under v1 / palora / none vs centroid, vertex and Exp34 specialist gradients; per-family norm ratios |

Prespecified readings: in the header of `analyze36_diag.py`, written before any result (UNDERTRAINED, FAST_LEARNER, WEAK_BUT_RIGHT / WRONG_DIRECTION, OVERFIT, PREF_SPECIFIC, CENTROID_COMPROMISE).

## Controlled trainings (prepared, NOT submitted)

| arm | flag | runs |
|---|---|---|
| K = 1 (reference, retrained with logging and saved critics) | `--critic-steps 1 --tag _cs1` | 2 datasets × 3 seeds |
| K = 3 / 5 / 10 | `--critic-steps K --tag _csK` | 3 × 6 |
| PaLoRA annealing (K = 1) | `--anneal-schedule palora --tag _anpalora` | 6 |
| no annealing (K = 1) | `--anneal-schedule none --tag _annone` | 6 |

- All at β = 0.25, exclusive routing, preference weighting, 15 preferences per update; snapshots at 10 % / 50 %; per-epoch diagnostics.
- The K = 1 / v1 arm is the shared reference of both questions.
- After all trainings (afterany), per model:
  - `critic36` (now with A and B);
  - `clubgrad35 --critic original`;
  - `real35` (dependence);
  - `downstream` (landscape, components, low-label);
  - `encoder_diag`.
- The Cases A–F analysis is written before those results (`analyze36.py`, with the training phase).
- Cost: AV-MNIST conditional ≈ 6 min/epoch × 100 epochs at K = 1. The smoke prints the K = 1 vs K = 10 time per step. Runs beyond 20 h resume from `resume.pt` when the same array indices are resubmitted.

## Launch (Jean-Zay)

1. **On neurospin:**
   ```
   bash steer_v2/jeanzay/push_exp08.sh
   ```
2. **On Jean-Zay:** smoke run; it must end with `SMOKE OK`.
   ```
   sbatch --time=03:00:00 --export=ALL,MODE=smoke,EXP36_DATE=20261220 steer_v2/jeanzay/exp36.slurm
   ```
3. **Submit the diagnostics:**
   ```
   EXP36_DATE=20261220 bash steer_v2/jeanzay/submit_exp36_diag.sh
   ```
4. **Pull:**
   ```
   bash steer_v2/jeanzay/pull_exp36.sh
   ```
