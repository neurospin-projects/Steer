# TGCC environment — known facts, assumptions to verify, compatibility

Each row is marked **KNOWN** (given by the user or read from our code) or **TO VERIFY** (filled from `00_inspect_tgcc.sh`, `verify_env.py` and Test 1 output). Nothing marked TO VERIFY may be relied on until it is filled.

## Accounts and allocation

| item | status | value |
|---|---|---|
| user / login node | KNOWN | baroudch / irene195 (alias `tgcc` = irene-amd-fr.ccc.cea.fr) |
| HOME / WORK / SCRATCH | KNOWN (2026-12-17) | HOME /ccc/cont003/dsku/blanchet/home/user/neurospi/baroudch (5 GB). Personal WORK/SCRATCH under neurospi do NOT exist. Used: project spaces /ccc/{work,scratch,store}/cont003/gen13800/baroudch (all exist, writable; gen16934 equivalents also exist) |
| data directory module | KNOWN | default dfldatadir/own; available dfldatadir/{gen13800, gen16934, neurospi, n4h*}; scripts use explicit gen13800 paths instead |
| projects | KNOWN (partial) | gen13800 (10 M core-h on Rome, 6.55 % used, deadline 2027-11-01); gen16934 appears in `ccc_compuse` |
| GPU partitions per project | TO VERIFY | `ccc_compuse` lists gen13800@{v100l, v100xl, xlarge} and gen16934@{v100, v100l, v100xl, xlarge}. "Under/over-consumption" is fairshare status, not proof of an allocation or of permission to submit. |
| GPU-hour accounting | TO VERIFY | `ccc_myproject` (does gen13800 hold a V100 allocation, or only Rome core-hours?) |
| max walltime, max jobs, QoS | TO VERIFY | `sacctmgr show qos`, `ccc_msub -h` |
| job arrays | NOT NEEDED | the submitter packs tasks into single jobs |

## Hardware

| item | status | value |
|---|---|---|
| GPU model, VRAM | TO VERIFY | V100 is 16 GB or 32 GB depending on the node (Test 1 `nvidia-smi`, `verify_env.py`). Host RAM on v100l / v100xl is not GPU memory. |
| GPU request syntax | TO VERIFY | Test 1 submits with and without `-E "--gres=gpu:1"`; the working one goes into `STEER_GPU_DIRECTIVE` |
| compute capability | KNOWN for V100 | 7.0. No BF16, no TF32; FP16 tensor cores. |

## Software

| item | status | value |
|---|---|---|
| PyTorch module | TO VERIFY | default pytorch/2.4.0: its Python and CUDA (`module show`) |
| Jean Zay env (reference) | KNOWN | venv, torch 2.6.0 (pip, CUDA 12.4), torchvision 0.21, scikit-learn < 1.7, numpy, scipy, pandas, matplotlib, pyyaml, pillow, tensorboard, typing_extensions, einops, tqdm |
| local neurospin env | KNOWN | general_env (Exp07 ran torch 2.6.0) |
| CUDA choice | RULE | use the CUDA the PyTorch module was built with. **CUDA 13 drops Volta (sm_70): never load it.** `verify_env.py` checks that `sm_70` is in torch's arch list. |
| outbound network | TO VERIFY | if login nodes cannot reach PyPI, build the wheelhouse on neurospin (`make_wheelhouse.sh <python version>`) |

## Precision (verified in our code, 2026-12-17)

- **No precision-specific code:** `grep` over `steer_v2/`, `pareto_ssl/multibench/`, `pareto_ssl/{benchmark,networks}.py` finds no autocast, BF16, TF32, GradScaler, torch.compile, flash attention, fused optimisers or CUDA graphs. (The only BF16 uses are in unrelated mm-IMDb labelling tools.)
- **Training and evaluation are plain FP32** on H100 and on V100.
- **TF32 is not a hidden difference.** PyTorch's default leaves TF32 off for matmul since 1.12 (cuDNN conv TF32 is on by default, but it only affects convolutions on Ampere and newer; V100 has no TF32). So H100 conv layers (AlexNet, LeNet) may have run cuDNN convolutions in TF32, while the V100 runs them in FP32. The transformer MultiBench encoders are linear and attention layers: unaffected. `verify_env.py` prints the TF32 flag.
- **No conversion needed.** FP16 is not introduced; nothing is converted.

## Torch 2.4 vs 2.6 API differences that touch our code

- `torch.load(..., weights_only=...)`: 2.6 defaults to True. Our state-dict loads are plain tensors (fine in both). The resume bundle passes `weights_only=False` explicitly. No change needed.
- No other version-specific API is used by `train_mb_v2.py`, `probe.py` or the Exp33 harness (to be confirmed by Tests 4–7).
