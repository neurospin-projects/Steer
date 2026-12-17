# TGCC GPU benchmark (to be filled from Tests 2–7 and `t5_concurrency3`)

The TGCC columns are **empty until measured**: they come from `checks.py step` JSON (`step_s_median`, `est_epoch_min`, `est_run_h`, memory) on the V100s, not from FLOPS ratios. The runtime estimates exclude scheduler waiting time.

## Training (STEER V2 real data; batch 128, 15 preferences per update, exclusive routing)

| experiment | Jean Zay H100 (measured, Exp31 `train_meta.minutes`) | TGCC step time (median) | TGCC est. runtime / run | peak GPU memory | resources |
|---|---|---|---|---|---|
| MOSEI, STEER V2 exclusive | 420 min | | | | 1 GPU |
| MOSEI, unrestricted | 375 min | | | | 1 GPU |
| MOSEI multitask, exclusive | 404 min | | | | 1 GPU |
| UR-FUNNY, exclusive | 108 min | | | | 1 GPU |
| AV-MNIST, exclusive | 581 min | | | | 1 GPU |
| plain / matched-capacity (any dataset) | 4–28 min | | | | 1 GPU |

On Jean Zay a conditioned run was about 25× slower than the plain encoder (same data and epochs). The cost is dominated by 15 sequential small forwards and per-term gradient calls, not by GPU arithmetic. So running several independent runs on one GPU may be nearly free: `t5_concurrency3` measures it.

| concurrency on one V100 | step time (MOSEI exclusive) | slowdown vs single |
|---|---|---|
| 1 (from `t2to7`) | | 1.0 |
| 3 (`t5_concurrency3`) | | |

## Experiment 33 (no training)

| part | tasks | Jean Zay estimate (never run) | TGCC measured | resources |
|---|---|---|---|---|
| encoder diagnostics | 83 | — | (from the smoke: minutes per task × tasks) | GPU, light |
| downstream probes | 83 (MOSEI-mt = 5 tasks each) | — | | GPU for extraction; CPU-heavy (joblib) |
| routing audit | 24 | — | | GPU, light |
| protocol (original `probe.py`, 4 protocols) | 56 × 4 | — | | GPU, light |

## Other measurements to record per job (from the logs)

- data-loading time per batch (`t_data_s`);
- checkpoint writing (the resume test logs epoch times with and without bundles);
- representation-extraction throughput (encoder_diag / downstream logs);
- probe time.
