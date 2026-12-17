# Checkpoint and dataset recovery manifest (2026-12-17)

**"Loadable"** means `torch.load` of every state dict succeeded on neurospin, every float tensor is finite, and `train_meta.json` parses. This was checked on 2026-12-17 for every row marked so. Nothing stored only on Jean Zay is claimed: those rows are **temporarily unavailable**.

## Summary

| experiment | code (commit) | configuration | checkpoints | results | recovery action |
|---|---|---|---|---|---|
| Exp27 arm D (STEER V2.0 reference, synthetic) | yes (`exp08_steer_preference/train.py`, abec4c8) | yes (`config.json` per seed, pulled) | **Jean Zay only, unavailable** | yes (reports, 210 JSON) | none needed for real-world work; rerun only if a synthetic result must be regenerated (§ cost) |
| Exp28 reference diagnostics | yes (548c5dc) | yes | uses D: unavailable | yes (12 JSON + report) | none |
| Exp29 ablations | yes (dba617d) | yes | Jean Zay only, unavailable | yes (52 JSON + reports) | none |
| Exp30 synthetic baselines | yes (548c5dc) | yes | Jean Zay only, unavailable | yes (66 JSON + report) | none |
| Exp31 real-world STEER V2 (4 datasets × 4 arms × 3 seeds) | yes (`train_mb_v2.py`; runs used e139c54 / 2d842ef; resume and cwes added in a456a63) | yes (`train_meta.json`, `train_log.json`) | **48 / 48 local, loadable** | probes + consensus re-probes local | push to TGCC (`push_to_tgcc.sh ckpts`) |
| Exp31 AV-MNIST 5-preference reruns | built, never trained | — | none | — | on hold (unchanged) |
| Exp31A quality audit | yes (abec4c8) | yes | uses D: unavailable | yes (27 JSON + report) | none |
| Exp31B gradient interaction | yes (abec4c8) | yes | uses D: unavailable | yes (9 JSON) | none |
| Exp32 adapter strength / interference | yes (7eda2a5) | yes | uses D: unavailable | yes (7 JSON + report) | none |
| Exp33 real-world audit | yes (d7ae90e) | job lists in `steer_v2/jeanzay/exp33_*` | needs Exp31 V2 (local) + V1 (local) | Phase 1 report only | **run on TGCC (priority 1)** |
| STEER V1 paper arms, MultiBench (`lc025_m5`, `ablfull_m5`) | `pareto_ssl/multibench` | `train_meta.json` | **20 / 20 local (jeanzay_backup), loadable** | stored probe curves local | push (`ckpts`) |
| STEER V1 λ-blind controls (`ablneither_m5` MOSEI and MOSEI-mt; `ablloss_only_m5` UR-FUNNY) | same | same | **15 / 15 local, loadable** | — | push (`ckpts`) |
| STEER V1 AV-MNIST `ablloss_only_m5` | same | — | **missing** (TensorBoard logs only, no weights) | — | report as missing comparison |
| Original baselines GMC, CoMM, FactorCL (3 variants), CLIP: MOSEI, UR-FUNNY, AV-MNIST | `pareto_ssl/multibench` | `train_meta.json` | **local, 5 seeds each (709 MB)** | old valid-fit probes | push (`baselines`); re-probe with the matched train-fit protocol |
| Original baselines, MOSEI multitask | — | — | **not in the local backup** | — | Jean Zay only, unavailable |
| Neuroimaging (Champollion × ALMA) | V1 port smoke-tested only | — | none trained | — | out of reach before the deadline without new training |
| MOSI / CH-SIMS (dropped) / ENRICO | V1 code | — | no V2 checkpoints | — | would need training; not planned |

## Datasets

| data | location (neurospin) | size | transfer |
|---|---|---|---|
| MOSEI `mosei_senti_data.pkl` | `data/multibench/mosei` | 3.5 GB | yes |
| MOSEI multitask | `data/multibench/mosei_multitask` | 3.5 GB | yes |
| UR-FUNNY `humor.pkl` (symlink to `CoMM/data/humor`) | `data/multibench/humor` | 1.2 GB | yes (dereferenced) |
| AV-MNIST | `data/multibench/avmnist` | 1.3 GB | yes |
| Synthetic training data (`trifeature_v2_A_C`, `train_extra7200`) | `icml_outputs/exp07…/dataset`, `icml_outputs/exp14…/dataset` | 51 MB | yes |
| Mined-positive assets (U1 mining) | `steer_v2/exp22_mined_positives/assets` | 36 MB | yes (with the code) |
| **Sealed final-evaluation set** | `icml_outputs/exp14_datascale/sealed_final_eval` | 12 MB | **never**: excluded by name in `push_to_tgcc.sh`; `checks.py data` fails if found on TGCC |

## Cost of regenerating Jean-Zay-only synthetic checkpoints (only if a synthetic result must be redone)

- **STEER V2.0 D (one seed):** 105 min on H100. The V100 runs FP32 (the H100 convolutions may have run in TF32), so expect several times slower. The 15-preference step's peak memory on a 16 GB V100 is unmeasured.
- **Required before any such rerun:** a step benchmark of the synthetic trainer, plus the decision that a synthetic rerun is actually needed. Nothing in the current plan needs one.
