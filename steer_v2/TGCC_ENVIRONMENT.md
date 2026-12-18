# TGCC environment — known facts, assumptions to verify, compatibility

**Updated 2026-12-17 from `icml_outputs/tgcc_inspect/tgcc_inspect_20261217_1838.txt`.** Each row is marked **KNOWN** (given by the user or read from our code) or **TO VERIFY** (filled from `00_inspect_tgcc.sh`, `verify_env.py` and Test 1 output). Nothing marked TO VERIFY may be relied on until it is filled.

## Accounts and allocation

| item | status | value |
|---|---|---|
| user / login node | KNOWN | baroudch / irene195 (alias `tgcc` = irene-amd-fr.ccc.cea.fr) |
| HOME / WORK / SCRATCH | KNOWN (2026-12-17) | HOME /ccc/cont003/dsku/blanchet/home/user/neurospi/baroudch (5 GB). Personal WORK/SCRATCH under neurospi do NOT exist. Used: project spaces /ccc/{work,scratch,store}/cont003/gen13800/baroudch (all exist, writable; gen16934 equivalents also exist) |
| data directory module | KNOWN | default dfldatadir/own; available dfldatadir/{gen13800, gen16934, neurospi, n4h*}; scripts use explicit gen13800 paths instead |
| projects | KNOWN (partial) | gen13800 (10 M core-h on Rome, 6.55 % used, deadline 2027-11-01); gen16934 appears in `ccc_compuse` |
| GPU partitions per project | TO VERIFY | `ccc_compuse` lists gen13800@{v100l, v100xl, xlarge} and gen16934@{v100, v100l, v100xl, xlarge}. "Under/over-consumption" is fairshare status, not proof of an allocation or of permission to submit. |
| GPU-hour accounting | PARTLY KNOWN | `ccc_myproject` shows only gen13800 on Irene Rome (10 M core-h). No V100 line. Fairshare entries exist for gen13800@{v100l, v100xl, xlarge} and gen16934@{v100, v100l, v100xl, xlarge}. Submission permission is proven only by Test 1 (scheduler accepts or rejects); `sacctmgr show assoc user=baroudch` lists the associations. |
| max walltime, max jobs, QoS | KNOWN | default walltime 18000 s (5 h); QoS `normal` 24 h, max 300 jobs; `test` 30 min, max 2 jobs; `long` 3 days (long@v100l capped at 240 cores, about 6 nodes; long@v100xl 72 cores) |
| job arrays | NOT NEEDED | the submitter packs tasks into single jobs |

## Hardware

| item | status | value |
|---|---|---|
| partitions | KNOWN | v100l: 30 nodes (irene7100–7129), 36 cores, 1 GPU, 9750 MB/core (~351 GB host); v100: 32 nodes, 40 cores, 4 GPUs, 4375 MB/core; v100xl: 2 nodes, 72 cores, 1 GPU, 40250 MB/core; xlarge: 5 nodes, 112 cores, 1 GPU. GPUs are Slurm GRES (`gres/gpu`). v100l-os lists the same 30 nodes as v100l (same pool). |
| GPU model, VRAM | TO VERIFY | 16 vs 32 GB per V100 (Test 1 `nvidia-smi`, `verify_env.py`). Host RAM is not GPU memory. |
| GPU request syntax | TO VERIFY | GPUs are GRES, so `-E "--gres=gpu:1"` is probably required. Test 1 submits both variants. |
| compute capability | KNOWN for V100 | 7.0. No BF16, no TF32; FP16 tensor cores. |

## Software

| item | status | value |
|---|---|---|
| PyTorch module | KNOWN | pytorch/2.4.0 (default) requires flavor/buildcompiler/gcc/11, flavor/buildmpi/openmpi, **flavor/python3/cuda-12.2**, gnu/11, mpi/openmpi/4, **python3/3.11.4**. CUDA 12.2 supports sm_70. Load chain in `cluster/tgcc.env`. |
| Jean Zay env (reference) | KNOWN | venv, torch 2.6.0 (pip, CUDA 12.4), torchvision 0.21, scikit-learn < 1.7, numpy, scipy, pandas, matplotlib, pyyaml, pillow, tensorboard, typing_extensions, einops, tqdm |
| local neurospin env | KNOWN | general_env (Exp07 ran torch 2.6.0) |
| CUDA choice | RULE | use the CUDA the PyTorch module was built with. **CUDA 13 drops Volta (sm_70): never load it.** `verify_env.py` checks that `sm_70` is in torch's arch list. |
| outbound network | KNOWN: none | PyPI unreachable from the login node. 31 cp311 wheels built on neurospin (`icml_outputs/tgcc_wheelhouse_py311`, 116 MB); `push_to_tgcc.sh env` copies them; `build_env.sh` installs only the missing ones with `--no-index`. |

## Precision (verified in our code, 2026-12-17)

- **No precision-specific code:** `grep` over `steer_v2/`, `pareto_ssl/multibench/`, `pareto_ssl/{benchmark,networks}.py` finds no autocast, BF16, TF32, GradScaler, torch.compile, flash attention, fused optimisers or CUDA graphs. (The only BF16 uses are in unrelated mm-IMDb labelling tools.)
- **Training and evaluation are plain FP32** on H100 and on V100.
- **TF32 is not a hidden difference.** PyTorch's default leaves TF32 off for matmul since 1.12 (cuDNN conv TF32 is on by default, but it only affects convolutions on Ampere and newer; V100 has no TF32). So H100 conv layers (AlexNet, LeNet) may have run cuDNN convolutions in TF32, while the V100 runs them in FP32. The transformer MultiBench encoders are linear and attention layers: unaffected. `verify_env.py` prints the TF32 flag.
- **No conversion needed.** FP16 is not introduced; nothing is converted.

## Torch 2.4 vs 2.6 API differences that touch our code

- `torch.load(..., weights_only=...)`: 2.6 defaults to True. Our state-dict loads are plain tensors (fine in both). The resume bundle passes `weights_only=False` explicitly. No change needed.
- No other version-specific API is used by `train_mb_v2.py`, `probe.py` or the Exp33 harness (to be confirmed by Tests 4–7).

## Launch requirement (found 2026-12-17, job t0_diag 6508502)

- **Symptom:** on a v100l compute node, `import torch` from TGCC's pytorch/2.4.0 crashes with a segmentation fault while loading its global dependencies (`torch/__init__.py`, `_load_global_deps`, `ctypes.CDLL`). This happens with or without our venv, with or without `expandable_segments`, and even with the module's own interpreter.
- **Working launch:** `ccc_mprun -n 1 -c <cpus> python ...` imports torch and sees the V100.
- **Likely cause:** the module's torch is linked against TGCC's MPI and network stack, which needs the launcher's step environment.
- **Rule:** every TGCC job runs its work inside one `ccc_mprun` step. This is `STEER_LAUNCH` in `cluster/tgcc.env`; `msub.sh` wraps the whole task runner in it, so every Python process inherits it. Jean Zay and local are unchanged (`STEER_LAUNCH` empty).
- **Other facts from t1 / t0:** v100l allocation = whole node (36 cores, 351 GB host RAM) with `gres/gpu=1` and no explicit GRES request (`STEER_GPU_DIRECTIVE` stays empty). GPU = **Tesla V100-PCIE-32GB**. numpy 1.25.2, scipy 1.14.1, scikit-learn 1.5.0, torch 2.4.0, torchvision 0.19.0, all from the module stack; the venv installed nothing.

## Plan B environment (chosen by the user 2026-12-17): `steer_pip`

- **Contents:** an isolated venv with **pip torch 2.6.0 + torchvision 0.21.0** (CUDA 12.4 libraries bundled as nvidia-* wheels; the same torch as Jean-Zay `env_steer` and local Exp07), numpy < 2, scipy, scikit-learn < 1.7, pandas, matplotlib, pyyaml, pillow, tensorboard, einops, tqdm, joblib.
- **Source:** 53 wheels (3.0 GB) downloaded on neurospin (`icml_outputs/tgcc_wheelhouse_torch26_py311`), pushed with `push_to_tgcc.sh envpip`, installed with `build_env_pip.sh`.
- **Interpreter:** TGCC's python3/3.11.4. None of its site-packages are used; the modules are purged and `PYTHONPATH`/`LD_LIBRARY_PATH` are unset at activation.
- **Selection:** `STEER_ENV_KIND=pip` (default) or `module` (fallback) in `cluster/tgcc.env`.
- **Open questions, answered by t0b_pip:**
  - whether the pip torch still needs `ccc_mprun` (expected not: it does not link TGCC's MPI);
  - whether the node driver runs CUDA 12.4 (expected yes via CUDA 12 minor-version compatibility).
- **Launcher until then:** `STEER_LAUNCH` stays `ccc_mprun` by default; t0b_pip is submitted with `STEER_LAUNCH=` to test without it.

**t0b_pip result (job 6508609, 2026-12-17): plan B adopted.**
- **Environment:** isolated (empty LD_LIBRARY_PATH / PYTHONPATH); torch 2.6.0+cu124 loaded from steer_pip.
- **GPU:** CUDA matmul OK on the Tesla V100-PCIE-32GB (31.73 GB, cc 7.0, sm_70 in the build); driver 580.196.11.
- **Numerics:** FP32 matmul max rel. error 5e-7; TF32 flag off.
- **Infrastructure:** `INFRA PASS` (1 GPU, 376 GB RAM, about 165 MB/s writes on WORK and SCRATCH).
- **Launcher:** not needed: `STEER_LAUNCH` is empty for `STEER_ENV_KIND=pip`.
- **Import time:** the first `import torch` in a job took 85 s (cold load of the 3 GB libraries from WORK), later about 10 s.
- **BF16:** torch reports `bf16_supported=True` on the V100 (emulated). Our code never uses BF16, so this is irrelevant.

## GPU memory: the CLUB critic step (t2to7 job 6508655, 2026-12-17)

**Symptom:** every 15-preference training step (all datasets, both routings), the resume test and the concurrency test hit CUDA out of memory on the 32 GB V100 ("tried to allocate 7.03 GiB", 26.8 GB in use).

**Cause:** the CLUB critic update. `CLUBInfoNCECritic.learning_loss` (V1, `pareto_ssl/factorcl.py`) scores all N×N pairs through a 512-unit MLP. With 15 preferences × batch 128 pooled, N = 1920, so each N×N×512 float32 activation is 7.03 GiB, and the saved activations of one critic take about 26 GB. It fitted the 80 GB H100. V1's paper arm (`_m5`, N = 640) needed about 9× less.

**Fix (exact, infrastructure-only):** `train_mb_v2.critic_backward(crit, x, y, chunk)`.
- The loss −mean T0 + mean_i logsumexp_j T1[i,j] − log N is a sum over rows i, so it is back-propagated in row blocks (default 128).
- Gradients accumulate to the same total, followed by the same clip (1.0) and ONE critic optimiser step.
- x and y are detached head outputs, so nothing reaches the encoder.
- Peak memory drops to about chunk·N·512.
- **Checked on CPU in float64:** loss identical to 1e-15; whole-gradient relative difference about 1e-14 for N = 257 / 300 / 640 and blocks 50 / 64 / 128 (the output bias has true gradient 0 in both).
- `--critic-chunk 0` restores the original call; `critic_chunk` is recorded in `train_meta.json`.

**Scope:** nothing else in the method changes. The Exp31 Jean-Zay runs used the unchunked call; the two are mathematically identical.

## Test series result (2026-12-18)

- **Passed:** ENV OK, DATA PASS, RESTORE PASS ×2, STEP PASS ×5 (all datasets, both routings; critic chunked), routing PASS ×3, EVAL EQUIVALENT ×2.
- **Resume check: IDENTICAL** (max |weight diff| 0, max |log diff| 0; job 6508859).
- **The other resume failure was a collision:** duplicate submissions of t2to7 ran at the same time and deleted each other's test folders. Each resume test now writes to its own `icml_outputs_tests/resume_<jobid>`.
- **Exp33 smoke:** all 6 diagnostic tasks passed. Two of my bugs blocked the gate:
  - `analyze_exp33.py` looked for `consensus_pick.py` under the repo, not under `$STEER_V1_ROOT`;
  - the job script exported an empty `JD`.

  Both are fixed. The fixed gate was tested locally (marker written only when all tasks pass), and the fixed analysis ran on the pulled smoke outputs.
