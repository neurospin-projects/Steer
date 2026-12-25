# EXP62 report: FactorCL and CoMM are mostly reproduced

Official code, seeds 42, 43, 44, score at the last epoch. Published protocols and their audit: EXP61.

## Table 1. Official reproduction

| Dataset | Method | Published | Reproduced | Difference | Constant answer | Notes |
|---|---|---|---|---|---|---|
| MOSEI | FactorCL-SSL | 74.5 ± 0.1 | 72.8 ± 0.6 | −1.7 | 71.0 | ordinary accuracy, neutral counted as positive |
| MOSEI | FactorCL-SUP | 77.8 ± 0.3 | 78.3 ± 1.0 | +0.5 | 71.0 | same metric |
| MOSEI | SimCLR (FactorCL code) | 71.9 ± 0.3 | 71.0 ± 0.0 | −0.9 | 71.0 | answers the same class in 3 of 3 runs |
| MOSEI | CoMM | none | 69.4 ± 0.7 | – | 50.0 | our extension, balanced accuracy |
| MOSI | FactorCL-SSL | 51.2 ± 1.6 | 53.6 ± 1.5 | +2.4 | 55.2 | below a constant answer |
| MOSI | FactorCL-SUP | 69.1 ± 0.6 | 69.5 ± 1.8 | +0.4 | 55.2 | |
| MOSI | CoMM | 67.5 ± 1.3 | 65.9 ± 2.3 | −1.6 | 50.0 | balanced accuracy; best epoch on test 67.5 |
| UR-FUNNY | FactorCL-SSL | 60.5 ± 0.8 | 60.9 ± 0.8 | +0.4 | 50.7 | untrained network 59.1 |
| UR-FUNNY | FactorCL-SUP | 63.5 ± 0.8 | 63.3 ± 2.7 | −0.2 | 50.7 | |
| UR-FUNNY | CoMM | 63.1 ± 0.65 | 63.4 ± 0.7 | +0.3 | 50.0 | best epoch on test 65.0 |
| MUsTARD | FactorCL-SSL | 55.8 ± 0.9 | 53.6 ± 5.0 | −2.2 | 57.2 | below a constant answer |
| MUsTARD | FactorCL-SUP | 69.9 ± 1.9 | 60.6 ± 1.7 | **−9.3** | 57.2 | **not reproduced** |
| MUsTARD | CoMM | 63.9 ± 3.0 | 63.9 ± 2.4 | 0.0 | 50.0 | |

- CoMM is reproduced on its three datasets. FactorCL-SSL is within 2.5 points on the four datasets.
- FactorCL-SUP on MUsTARD is not reproduced. The cause was not found.
- The references are weak. An **untrained** network with the same probe scores 73.6 on MOSEI and 68.8 on MOSI, above trained FactorCL-SSL (72.8 and 53.6).
- Deviations: the CoMM extension to MOSEI needs a small patch ([patches](patches/)). Full table, per seed: [tables/exp62.md](tables/exp62.md).
