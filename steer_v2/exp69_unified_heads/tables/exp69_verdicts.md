# Exp69 verdicts, four concatenated heads

Each cell: few labels (5-10 %) / all labels. Rules: EXP69_PROTOCOL.md. Pipelines are never pooled.

| Dataset | Model | Competitive performance | Reproducible span | Stable preferences | Task-specific benefit | Head specialization |
|---|---|---|---|---|---|---|
| TriFeature | 54E | yes: +14.2 / +9.9 vs best baseline, +8.3 / +3.6 vs P | yes: +31.5 / +28.7, useful | yes: ρ 0.96 / 0.95, flat 0 / 0 % | yes: +7.2 / +3.9 vs centroid, +6.2 / +1.7 vs common preference | {HS[m]} |
| TriFeature | A1 | yes: +8.0 / +8.1 vs best baseline, +2.1 / +1.8 vs P | yes: +3.6 / +3.0, downward | partly (few labels): ρ 0.86 / 0.61, flat 33 / 67 % | yes (few labels): +1.0 / +0.8 vs centroid, +0.1 / -0.0 vs common preference | {HS[m]} |
| MM-IMDb | 54E | no: -1.2 / -2.1 vs best baseline, +1.3 / +0.6 vs P | yes: +3.6 / +2.7, downward | yes: ρ 0.66 / 0.53, flat 0 / 0 % | no: +0.6 / +0.1 vs centroid, +0.0 / -0.3 vs common preference | not identifiable |
| MM-IMDb | A1 | no: -1.0 / -1.8 vs best baseline, +1.5 / +0.9 vs P | yes: +2.1 / +1.6, useful (few labels) | yes: ρ 0.81 / 0.54, flat 5 / 4 % | partial (few labels): +1.2 / +0.7 vs centroid, +0.0 / -0.3 vs common preference | not identifiable |
| MOSEI multitask, own pipeline | 54E | no: -2.2 / -1.0 vs best baseline, -0.0 / +0.4 vs P | partly (all labels): -0.2 / +2.4, downward | no: ρ 0.20 / 0.28, flat 0 / 0 % | no: -0.4 / +0.4 vs centroid, +0.0 / -0.4 vs common preference | not identifiable |
| MOSEI multitask, own pipeline | A1 | no: -1.9 / -1.0 vs best baseline, +0.3 / +0.4 vs P | no: +0.2 / +0.5 | no: ρ 0.27 / 0.15, flat 14 / 29 % | no: +0.1 / +0.3 vs centroid, +0.0 / +0.2 vs common preference | not identifiable |
| MOSEI multitask, FactorCL pipeline | 54E | no: -1.4 / -0.9 vs best baseline, +0.7 / -0.5 vs P | partly (few labels): +1.3 / +0.4, useful (few labels) | no: ρ 0.47 / 0.14, flat 0 / 0 % | yes (few labels): +1.0 / -0.2 vs centroid, +0.3 / -0.3 vs common preference | not identifiable |
| MOSEI multitask, FactorCL pipeline | A1 | partly (all labels): -1.9 / +0.0 vs best baseline, +0.2 / +0.4 vs P | no: +0.5 / +0.8 | no: ρ 0.09 / 0.33, flat 14 / 29 % | partial (few labels): +0.3 / +0.0 vs centroid, +0.2 / -0.0 vs common preference | not identifiable |
| MOSEI multitask, CoMM pipeline | 54E | partly (all labels): -1.3 / -0.0 vs best baseline, +1.4 / +0.6 vs P | yes: +2.6 / +1.2, downward | partly (few labels): ρ 0.53 / 0.33, flat 0 / 0 % | partial (few labels): +0.7 / -0.2 vs centroid, +0.4 / -0.1 vs common preference | not identifiable |
| MOSEI multitask, CoMM pipeline | A1 | partly (all labels): -2.3 / -0.0 vs best baseline, +0.4 / +0.6 vs P | no: +0.1 / +0.7 | no: ρ 0.20 / 0.19, flat 0 / 0 % | no: -0.2 / -0.1 vs centroid, -0.1 / -0.1 vs common preference | not identifiable |
| MOSEI sentiment, own pipeline | 54E | no: -3.2 / -1.4 vs best baseline, -1.1 / -0.0 vs P | partly (all labels): -0.9 / +2.9, downward | no: ρ 0.41 / 0.38, flat 0 / 0 % | no: -1.9 / +0.1 vs centroid | not identifiable |
| MOSEI sentiment, own pipeline | A1 | no: -1.6 / -1.6 vs best baseline, +0.5 / -0.2 vs P | no: +0.8 / +0.2 | no: ρ 0.28 / 0.20, flat 0 / 0 % | no: +0.6 / -0.0 vs centroid | not identifiable |
| MOSEI sentiment, FactorCL pipeline | 54E | no: -2.0 / -0.9 vs best baseline, -1.2 / -1.6 vs P | no: +0.3 / -0.1 | no: ρ 0.36 / 0.05, flat 0 / 0 % | no: +0.5 / +0.2 vs centroid | not identifiable |
| MOSEI sentiment, FactorCL pipeline | A1 | partly (all labels): -1.5 / +0.2 vs best baseline, -0.6 / -0.5 vs P | no: -0.2 / +0.4 | no: ρ -0.29 / 0.48, flat 100 / 100 % | no: +0.2 / -0.3 vs centroid | not identifiable |
| MOSEI sentiment, CoMM pipeline | 54E | partly (all labels): -0.9 / +0.2 vs best baseline, +2.0 / +2.0 vs P | yes: +4.6 / +2.2, downward | partly (few labels): ρ 0.68 / 0.44, flat 0 / 0 % | no: +0.6 / +0.1 vs centroid | not identifiable |
| MOSEI sentiment, CoMM pipeline | A1 | partly (all labels): -2.2 / +0.0 vs best baseline, +0.7 / +1.8 vs P | partly (all labels): +0.9 / +1.8, downward | yes: ρ 0.76 / 0.51, flat 0 / 0 % | no: +0.0 / +0.2 vs centroid | not identifiable |
| UR-FUNNY, own pipeline | 54E | yes: +0.1 / +0.8 vs best baseline, +0.3 / +0.9 vs P | no: -0.4 / -0.2 | no: ρ 0.19 / -0.14, flat 0 / 0 % | no: +0.1 / +1.1 vs centroid | not identifiable |
| UR-FUNNY, own pipeline | A1 | yes: -0.2 / +0.7 vs best baseline, -0.0 / +0.8 vs P | no: +0.1 / +0.6 | no: ρ 0.06 / -0.01, flat 100 / 0 % | no: -0.2 / +0.5 vs centroid | not identifiable |
| UR-FUNNY, FactorCL pipeline | 54E | no: -0.5 / -0.8 vs best baseline, +1.4 / -0.3 vs P | no: +0.9 / +0.0 | no: ρ 0.18 / 0.17, flat 0 / 0 % | yes (few labels): +1.4 / -0.4 vs centroid | not identifiable |
| UR-FUNNY, FactorCL pipeline | A1 | no: -1.6 / -1.1 vs best baseline, +0.4 / -0.6 vs P | no: -0.5 / +0.3 | no: ρ -0.03 / -0.07, flat 100 / 0 % | no: -0.3 / +0.2 vs centroid | not identifiable |
| UR-FUNNY, CoMM pipeline | 54E | no: -1.6 / -1.0 vs best baseline, -0.8 / +0.5 vs P | partly (all labels): +0.5 / +1.6, downward | partly (all labels): ρ 0.26 / 0.54, flat 0 / 0 % | no: -0.3 / -0.1 vs centroid | not identifiable |
| UR-FUNNY, CoMM pipeline | A1 | no: -0.5 / -0.6 vs best baseline, +0.3 / +0.8 vs P | no: -0.8 / -0.0 | no: ρ -0.08 / -0.21, flat 0 / 0 % | no: +0.1 / +0.1 vs centroid | not identifiable |
| MOSI, FactorCL pipeline | 54E | no: -2.1 / -10.2 vs best baseline, +1.4 / +0.9 vs P | no: -1.2 / -0.8 | partly (few labels): ρ 0.62 / 0.15, flat 0 / 0 % | no: +0.3 / -0.9 vs centroid | not identifiable |
| MOSI, FactorCL pipeline | A1 | no: -2.0 / -8.9 vs best baseline, +1.5 / +2.1 vs P | no: +0.4 / -0.5 | partly (few labels): ρ 0.54 / -0.06, flat 0 / 0 % | no: +0.2 / -0.1 vs centroid | not identifiable |
| MOSI, CoMM pipeline | 54E | no: -2.8 / -4.5 vs best baseline, +0.2 / +2.4 vs P | partly (all labels): +1.6 / +5.6, downward | no: ρ 0.01 / 0.24, flat 0 / 0 % | no: -0.1 / +0.2 vs centroid | not identifiable |
| MOSI, CoMM pipeline | A1 | no: -2.7 / -2.7 vs best baseline, +0.3 / +4.2 vs P | partly (all labels): +0.5 / +2.6, downward | no: ρ 0.02 / 0.43, flat 0 / 0 % | no: +0.2 / -0.1 vs centroid | not identifiable |
| MUsTARD, FactorCL pipeline | 54E | no: -2.1 / -6.6 vs best baseline, +2.2 / +0.3 vs P | no: +1.1 / -0.1 | no: ρ 0.48 / -0.20, flat 0 / 0 % | no: +0.6 / -0.2 vs centroid | not identifiable |
| MUsTARD, FactorCL pipeline | A1 | no: -4.1 / -4.5 vs best baseline, +0.1 / +2.3 vs P | no: +0.9 / +1.0 | no: ρ 0.05 / -0.10, flat 100 / 0 % | no: -0.1 / +3.9 vs centroid | not identifiable |
| MUsTARD, CoMM pipeline | 54E | no: -0.5 / -6.7 vs best baseline, +0.5 / +0.3 vs P | no: +0.9 / +2.8 | no: ρ -0.05 / 0.09, flat 0 / 0 % | no: +1.3 / -1.0 vs centroid | not identifiable |
| MUsTARD, CoMM pipeline | A1 | no: -2.0 / -5.6 vs best baseline, -1.0 / +1.3 vs P | partly (all labels): -0.0 / +5.4, useful (all labels) | no: ρ 0.05 / -0.15, flat 0 / 0 % | yes (all labels): +0.6 / +4.2 vs centroid | not identifiable |
