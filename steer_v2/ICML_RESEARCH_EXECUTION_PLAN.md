> **2026-12-18: Jean-Zay access restored. Jean-Zay is the primary HPC again.** TGCC finishes the Exp33 diagnostics already running (launched 2026-12-18, 393/414 tasks done at the switch) and is kept as a verified fallback (`STEER_CLUSTER=tgcc`, scripts in `steer_v2/tgcc/`). New work, including any retraining, goes to Jean-Zay with the existing slurm scripts.

# ICML execution plan (from 2026-12-17; deadline about one month away)

**Principle:** real-world diagnostics first, on the checkpoints we already have. Train only when Exp33 evidence justifies a specific rerun. No new synthetic methodology. STEER V2.0 stays frozen.

## Gates (in order; each needs the previous)

| gate | what | pass criterion | where |
|---|---|---|---|
| G0 | inspection + transfer + environment | inspect file received; `ENV OK` on the login node | TGCC_MIGRATION.md steps 0–2 |
| G1 | Test 1 (GPU visible, request syntax) | `INFRA PASS` in one variant | step 3 |
| G2 | Tests 2–7 | `DATA PASS`, `RESTORE PASS` ×2, `STEP PASS` ×5, routing `PASS` ×3, `RESUME CHECK`, `EVAL EQUIVALENT` ×2 | step 4 |
| G3 | Exp33 smoke | all 7 smoke tasks exit 0 and the analysis writes its tables | below |

## Exp33 on TGCC (after G3)

All commands run from `cd /ccc/work/cont003/gen13800/baroudch/STEER/repo` with `export STEER_CLUSTER=tgcc EXP33_DATE=<date>`. First `bash steer_v2/tgcc/make_tasks.sh` (re-run it after changing `EXP33_DATE`). Set `T=/ccc/work/cont003/gen13800/baroudch/STEER/tasks`.

**Smoke:**
```
bash steer_v2/tgcc/msub.sh --name exp33_smoke --tasks $T/exp33_smoke.txt --hours 2
```

**Priority 1: objectives, adapter influence, representations, routing, original-protocol comparison.** One job per dataset per part:
```
for ds in mosei mosei_multitask humor avmnist; do bash steer_v2/tgcc/msub.sh --name exp33_enc_$ds --tasks $T/exp33_encoder_$ds.txt --parallel 3 --hours 20 --exp exp33; done
for ds in mosei mosei_multitask humor avmnist; do bash steer_v2/tgcc/msub.sh --name exp33_rt_$ds --tasks $T/exp33_routing_$ds.txt --parallel 3 --hours 6 --exp exp33; done
for ds in mosei mosei_multitask humor avmnist; do bash steer_v2/tgcc/msub.sh --name exp33_prot_$ds --tasks $T/exp33_protocol_$ds.txt --parallel 4 --hours 20 --exp exp33; done
```

**Priorities 2–3: landscapes, components, ablations, transfer, low-label, encoder × readout configurations A–J:**
```
for ds in mosei mosei_multitask humor avmnist; do bash steer_v2/tgcc/msub.sh --name exp33_ds_$ds --tasks $T/exp33_downstream_$ds.txt --parallel 3 --hours 24 --exp exp33; done
```

- **Hours and parallelism are provisional.** Set them from the smoke's minutes per task and from `t5_concurrency3`, before submitting; a job that exceeds the walltime loses its unfinished tasks (`jobs.sh retry` lists them).
- **Protocol consensus re-probe:** after the protocol sweeps come back, I generate `exp33_protocol_consensus` tasks from the validation curves with `consensus_pick.py`, as in Exp31.
- **Baselines under the matched protocol:** `exp31_baselines_reprobe` ported as a task file once Test 7 passes. Checkpoints: MOSEI, UR-FUNNY, AV-MNIST (local); MOSEI-mt baselines are on Jean Zay only.

## Calendar (target; scheduler waiting not included)

| window | work |
|---|---|
| days 1–3 | G0–G3 (depends on how fast the inspect / transfer / test outputs come back) |
| days 3–8 | Exp33 priority 1 + 2–3 on TGCC; analysis; Exp33 report (Cases A–F per dataset) |
| days 8–12 | matched-protocol baseline re-probes; low-label comparisons; consolidated V1 vs V2 table |
| days 12–20 | **only if Exp33 justifies it:** the smallest rerun. Candidate already identified in Phase 1: real-data STEER V2 with the adapter learning rate matched to STEER V2.0 and V1 (×10), on the datasets where Exp33 shows weak adapter influence; 3 seeds; cost from the benchmark table. Prespecified before launch. |
| days 20–30 | final confirmation runs, paper tables and figures, reviewer tracker, writing |

## Not planned (needs training or Jean Zay, and no current evidence calls for it)

- synthetic reruns (D, Exp29, Exp30 checkpoints are on Jean Zay; their results are already in reports);
- neuroimaging, MOSI, ENRICO;
- the AV-MNIST V1 blind control;
- MOSEI-mt baselines.
