# TGCC GPU benchmark (measured 2026-12-17/18, jobs 6508851, 6508859, 6508852)

The TGCC columns are **empty until measured**: they come from `checks.py step` JSON (`step_s_median`, `est_epoch_min`, `est_run_h`, memory) on the V100s, not from FLOPS ratios. The runtime estimates exclude scheduler waiting time.

## Training (STEER V2 real data; batch 128, 15 preferences per update, exclusive routing)

| experiment | Jean Zay H100 (Exp31, measured) | TGCC V100-32GB step (median, 2 jobs) | TGCC est. runtime / run | peak GPU memory | resources |
|---|---|---|---|---|---|
| MOSEI, STEER V2 exclusive | 420 min | 2.51 / 2.53 s (127 batches/epoch) | **17.7 h** (200 ep) | 2.1 GB (critic chunked) | 1 V100 node |
| MOSEI, unrestricted | 375 min | 2.33 / 2.43 s | **16.5–17.1 h** | ~2 GB | 1 V100 node |
| MOSEI multitask, exclusive | 404 min | 2.51 s | **17.7 h** | ~2 GB | 1 V100 node |
| UR-FUNNY, exclusive | 108 min | 2.38 / 2.40 s (63 batches/epoch) | **4.2 h** (100 ep) | ~2 GB | 1 V100 node |
| AV-MNIST, exclusive | 581 min | 2.01 / 2.00 s (429 batches/epoch) | **23.9 h** (100 ep): at the 24 h QoS limit, so run with resume or QoS `long` | ~2 GB | 1 V100 node |
| plain / matched-capacity | 4–28 min | not measured | ≈ 2.5 × Jean Zay | small | |

- **Speed ratio:** the V100 is about 2.5× slower than the H100 for these runs.
- **Memory per step:** a 15-preference step peaks at 2.1 GB and returns to 70–80 MB at each preference start and after each update. Each preference's graph is released before the next.

On Jean Zay a conditioned run was about 25× slower than the plain encoder (same data and epochs). The cost is dominated by 15 sequential small forwards and per-term gradient calls, not by GPU arithmetic. So running several independent runs on one GPU may be nearly free: `t5_concurrency3` measures it.

| concurrency on one V100 | step time (MOSEI exclusive) | slowdown vs single |
|---|---|---|
| 1 (t2to7) | 2.51 s | 1.0 |
| 3 (t5_conc3, 3 copies sharing the GPU) | 8.47 s each | **3.4×**, worse than running the three one after another |

**Rule:** one training run per V100. Packing helps only for light inference tasks (Exp33 diagnostics).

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
