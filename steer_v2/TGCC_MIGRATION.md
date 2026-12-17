# TGCC migration — runbook (started 2026-12-17)

Jean Zay is blocked. TGCC Irene (account `baroudch`, via CEA NeuroSpin) becomes the primary HPC environment.

- **What changes:** infrastructure only. The scientific code is unchanged; the one known deviation (real-data adapter lr ×1, Exp33 Phase 1) is a pre-existing finding, not a migration change.
- **Access:** Claude has no TGCC access (password/OTP login). Every TGCC command below is run by the user, and the outputs are pasted back.
- **Jean Zay is not touched:** no access attempts, no alternative routes.

## Layout on TGCC (`/ccc/work/cont003/gen13800/baroudch/STEER`, configurable in `steer_v2/cluster/tgcc.env`)

| path | content |
|---|---|
| `repo/` | `steer_v2/` (same relative layout as `$SCRATCH/icml_v2` on Jean Zay) + `CODE_VERSION.txt` (branch, commit, uncommitted files) |
| `v1_snapshot/` | read-only copy of `pareto_ssl/` (+ `multibench/`, `ablations/`) and `CoMM/` |
| `data/multibench/` | mosei, mosei_multitask, humor, avmnist pickles / arrays |
| `v1_ckpts/multibench/` | STEER V1 checkpoints for the Exp33 comparisons |
| `icml_outputs/` | V2 outputs (Exp31 checkpoints, Exp33 results) and the synthetic training data (never the sealed set) |
| `icml_outputs_tests/` | isolated root for migration tests (resume test, equivalence probes) |
| `envs/steer/` | venv on top of the TGCC PyTorch module; `steer_freeze_<date>.txt` = exact versions |
| `tasks/`, `logs/`, `manifests/jobs.tsv` | task files, per-job directories, submission manifest |
| scratch `steer_tmp/` | TMPDIR, pip / matplotlib caches, per-task data catalogs (never HOME, 5 GB quota) |

Git history stays authoritative on neurospin (8 GB `.git`). TGCC carries the code plus `CODE_VERSION.txt`.

## Infrastructure layer (portable)

`steer_v2/cluster/cluster_env.sh` + `{tgcc,jean_zay,local}.env` export paths, environment activation, project and partition only. Hyper-parameters stay in the experiment code. The Jean Zay slurm files are unchanged and keep working.

Scripts in `steer_v2/tgcc/`:

| script | purpose |
|---|---|
| `00_inspect_tgcc.sh` | read-only inspection on the login node |
| `push_to_tgcc.sh` | transfer from neurospin |
| `build_env.sh`, `make_wheelhouse.sh`, `verify_env.py` | build and verify the environment |
| `msub.sh` | `ccc_msub` submitter: packs a task file into one job, writes the manifest |
| `jobs.sh` | list, status, failure triage, retry list, cancel |
| `checks.py`, `resume_check.sh`, `compare_probe.py` | Tests 1–7 |
| `make_tasks.sh` | task files for the tests and Exp33 |

## Steps (each one waits for the previous to pass)

**0. Inspect (login node, read-only).** Send me the saved file `~/tgcc_inspect_<date>.txt`.
```
bash /path/to/00_inspect_tgcc.sh
```
This first needs the code on TGCC (step 1), or copy the script alone with `scp`.

**1. Transfer (on neurospin; one login).** About 11 GB.
```
cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program && bash steer_v2/tgcc/push_to_tgcc.sh all
```

**2. Environment (TGCC login node).** First set `STEER_MODULES` in `steer_v2/cluster/tgcc.env` from the inspection output.
```
cd /ccc/work/cont003/gen13800/baroudch/STEER/repo && STEER_CLUSTER=tgcc bash steer_v2/tgcc/build_env.sh
```

**3. Test 1, infrastructure: which GPU request works.** Two tiny jobs.
```
cd /ccc/work/cont003/gen13800/baroudch/STEER/repo && STEER_CLUSTER=tgcc bash steer_v2/tgcc/make_tasks.sh
STEER_CLUSTER=tgcc bash steer_v2/tgcc/msub.sh --name t1_nogres --tasks /ccc/work/cont003/gen13800/baroudch/STEER/tasks/t1_infra.txt --minutes 20 --qos test
STEER_CLUSTER=tgcc STEER_GPU_DIRECTIVE='#MSUB -E "--gres=gpu:1"' bash steer_v2/tgcc/msub.sh --name t1_gres --tasks /ccc/work/cont003/gen13800/baroudch/STEER/tasks/t1_infra.txt --minutes 20 --qos test
```
- If `--qos test` is rejected, drop it.
- The variant whose task log shows `INFRA PASS` fixes `STEER_GPU_DIRECTIVE` in `tgcc.env`.

**4. Tests 2–7 (one GPU, sequential).**
```
STEER_CLUSTER=tgcc bash steer_v2/tgcc/msub.sh --name t2to7 --tasks /ccc/work/cont003/gen13800/baroudch/STEER/tasks/t2to7_checks.txt --hours 4
```
Expected lines in the task logs:
- `ENV OK`, `DATA PASS`, `RESTORE PASS` ×2
- `STEP PASS` ×5, with memory and time per step
- `PASS` ×3 (routing)
- `RESUME CHECK: ...`
- `EVAL EQUIVALENT` ×2

**5. Exp33 smoke, then the Exp33 priorities** (see `ICML_RESEARCH_EXECUTION_PLAN.md`).

**6. Pull results to neurospin.**
```
rsync -a tgcc:/ccc/work/cont003/gen13800/baroudch/STEER/icml_outputs/exp33_real_world_audit/ icml_outputs/jeanzay/exp33_real_world_audit/
```
Logs and the manifest come back the same way.

Monitoring:
```
STEER_CLUSTER=tgcc bash steer_v2/tgcc/jobs.sh {list|status|failed|log|peek|cancel|retry}
```

## Rules carried over

- Project choice per job: `--project`. Never consume an allocation before its cost is estimated (`TGCC_GPU_BENCHMARK.md`).
- No automatic resubmission. `jobs.sh retry` only writes the list of failed tasks.
- The sealed synthetic set is excluded from every transfer, and `checks.py data` fails if it is found on TGCC.
- Outputs only under `icml_outputs/`. Validated checkpoints are never overwritten; tests write to `icml_outputs_tests/`.
- Every new run records the cluster, GPU, software and commit (environment freeze file + `CODE_VERSION.txt` + `train_meta.json`).
