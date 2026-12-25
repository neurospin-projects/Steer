# EXP64 report: the official pipelines do not make the preference gain appear

SimCLR, P, A1 and 54E trained inside the FactorCL pipeline (F) and the CoMM pipeline (C), four datasets, seeds 42, 43, 44: 96 trainings, all finished. Rules: [EXP64_PROTOCOL.md](EXP64_PROTOCOL.md). P = plain, no steering. Reliable = at least 1 point and positive in the three seeds. Balanced accuracy unless stated.

## Main result
The official pipelines give an honest comparison with published numbers, and P or A1 are often competitive in it. They do **not** solve our problem: 54E gains nothing from choosing a preference on MOSEI, MOSI, UR-FUNNY or MUsTARD. **The published protocols do not explain our difficulties.**

## Answers to the ten questions
1. **Can we reproduce FactorCL and CoMM?** Yes for CoMM and for FactorCL-SSL (within 2.5 points). No for supervised FactorCL on MUsTARD (−9.3). See EXP62.
2. **Were our difficulties caused by protocol differences?** Only the low absolute scores: other labels, metrics and test-set selection. In their pipelines P does worse than in ours: −1.4 (MOSEI) and −1.5 (UR-FUNNY) in C, −3.6 and −4.3 in F.
3. **Is plain acquisition competitive?** On MOSEI, yes: +5.8 over FactorCL (reliable), level with CoMM. MUsTARD: level with CoMM. UR-FUNNY: −1.1 against CoMM. MOSI: no, −7.4 against CoMM. P is not reliably better than SimCLR anywhere.
4. **Does 54E keep competitive performance?** On MOSEI and UR-FUNNY, yes (−0.5 and −0.8 against CoMM; +4.6 and +0.3 against FactorCL). On MOSI −2.6 and on MUsTARD −7.2 against CoMM.
5. **Does 54E have a reproducible span?** On MOSEI yes, small: 1.6 points in C, 0.4 in F, positive in the three seeds. It lies below the centroid: poor preferences are reproducible, better ones are not.
6. **Do tasks prefer different regions?** No evidence. MOSEI tasks pick different points, but these change with the seed (mean rank correlation 0.2) and are no better than one common preference (−0.4 in C, 0.0 in F).
7. **Does consensus selection improve held-out scores?** No. On MOSEI −0.3 (C) and 0.0 (F) against the centroid. No reliable gain on any dataset.
8. **Does one pretrained model adapt usefully to each task?** Not on these datasets. It does on TriFeature.
9. **Which dataset is the strongest demonstration?** TriFeature is the only one where selection works. Among real datasets MM-IMDb (EXP67) is the fairest test: no length shortcut, and genres that need different modalities. The gain there is not task-specific.
10. **What stays unsupported?** That 54E adapts to real tasks; that removal helps real tasks; that its real-data span reflects separated information; that published scores show learned shared content.

## Table 2. Absolute performance, all labels
Every method uses its best representation by validation. 54E selected = V1 consensus of the two other seeds.

| Pipeline | Dataset | Raw features | SimCLR | Official model | P | A1 | 54E centroid | 54E selected |
|---|---|---|---|---|---|---|---|---|
| C | MOSEI (7 tasks) | 65.8 | 65.5 | CoMM 65.5 | 65.4 | **66.2** | 65.7 | 65.3 |
| C | MOSI | **73.5** | 60.5 | CoMM 65.5 | 57.6 | 63.6 | 63.2 | 61.8 |
| C | UR-FUNNY | 61.8 | 62.5 | CoMM **63.9** | 61.6 | 62.7 | 62.5 | 62.1 |
| C | MUsTARD | 64.9 | 53.3 | CoMM 63.0 | **66.2** | 58.6 | 52.2 | 58.2 |
| F | MOSEI (7 tasks) | **65.8** | 64.4 | FactorCL 63.0 | 64.2 | 64.7 | 64.1 | 64.0 |
| F | MOSI | **73.5** | 59.1 | FactorCL 67.4 | 56.6 | 57.8 | 56.8 | 55.9 |
| F | UR-FUNNY | **61.8** | 60.4 | FactorCL 60.7 | 58.6 | 59.8 | 59.2 | 60.4 |
| F | MUsTARD | **64.9** | 52.8 | FactorCL 57.9 | 52.5 | 58.2 | 54.5 | 52.3 |

Averaged raw features are the best or second-best entry in most rows. The three small test sets are noisy: seed SDs reach 7 points.

## Table 3. Label efficiency, MOSEI, mean of 7 tasks

| Pipeline | Method | 5 % | 10 % | 25 % | 100 % |
|---|---|---|---|---|---|
| C | Raw features | 59.9 | 62.0 | 64.0 | 65.8 |
| C | SimCLR | 61.3 | 63.3 | 64.6 | 65.5 |
| C | CoMM | 62.1 | 63.0 | 64.6 | 65.5 |
| C | P | 60.4 | 62.2 | 64.1 | 65.4 |
| C | A1 | 61.2 | 63.3 | 64.8 | 66.2 |
| C | 54E centroid | 61.3 | 63.0 | 64.4 | 65.7 |
| F | FactorCL | 60.0 | 61.2 | 62.5 | 63.0 |
| F | P | 60.1 | 61.6 | 63.3 | 64.2 |
| F | A1 | 60.2 | 62.1 | 63.6 | 64.7 |
| F | 54E centroid | 59.6 | 61.1 | 62.8 | 64.1 |

Other datasets: [tables/stage5.md](tables/stage5.md).

## Table 4. Effect of the preference in 54E (seeds 42, 43, 44)

| Pipeline | Dataset | Labels | Selected − centroid | Selected − P | Reproducible span |
|---|---|---|---|---|---|
| C | MOSEI | 100 % | −0.3 (−0.4, +0.4, −0.7) | −0.4 (0.0, −0.2, −0.9) | +1.6 (+1.2, +2.3, +1.4) |
| C | MOSEI | 5–10 % | −0.2 (+0.1, −0.1, −0.5) | +0.7 (+0.7, +0.8, +0.7) | +1.0 (+1.2, +1.3, +0.5) |
| F | MOSEI | 100 % | 0.0 (+0.1, −0.4, +0.3) | −0.4 (−0.4, −0.4, −0.3) | +0.4 (+0.2, +0.2, +1.0) |
| F | MOSEI | 5–10 % | 0.0 (0.0, −0.2, +0.2) | −0.4 (−0.4, −0.5, −0.4) | +0.9 (+1.2, +0.6, +0.8) |
| C | MOSI | 5–10 % | +0.1 (+0.5, 0.0, 0.0) | +4.1 (+2.1, +7.4, +2.6) | +2.1 (+2.1, +2.6, +1.7) |
| C | UR-FUNNY | 100 % | +0.6 (+1.5, 0.0, +0.3) | +0.8 (+1.2, +0.1, +1.0) | +1.7 (+2.4, +1.3, +1.4) |

On MOSI the +4.1 over P is already there at the centroid and equals A1 (+3.8): it comes from the conditioning adapters, not from the choice of the preference. Per task, at R, U1, U2 and every other strategy: [EXP66 tables](../exp66_simplex_full/tables/).

## Table 5. Stability of the preference, 54E, MOSEI, all labels, pipeline C

| Task | Seed 42 | Seed 43 | Seed 44 | V1 consensus | Rank correlation |
|---|---|---|---|---|---|
| sentiment | U2 | (.50, 0, .50) | (0, .75, .25) | U1 | +0.49 |
| happy | (0, .75, .25) | (.50, .25, .25) | (.50, .50, 0) | (0, .50, .50) | +0.10 |
| sad | (.75, .25, 0) | (.50, 0, .50) | (.75, .25, 0) | (.50, .25, .25) | +0.01 |
| anger | (0, .50, .50) | centroid | (.50, 0, .50) | (.50, 0, .50) | +0.45 |
| surprise | (.75, 0, .25) | (.75, 0, .25) | (.75, 0, .25) | (.75, 0, .25) | +0.27 |
| disgust | (.25, 0, .75) | U1 | U1 | (.50, .25, .25) | −0.03 |
| fear | (0, .75, .25) | (.25, .25, .50) | (.50, .50, 0) | (.50, .50, 0) | +0.28 |

Only surprise picks the same point in the three seeds, and its test gain is 0.0. Pipeline F is no more stable (mean +0.20).

## Training effects at the centroid, official probe

| Effect | Pipeline | MOSEI | MOSI | UR-FUNNY | MUsTARD |
|---|---|---|---|---|---|
| Conditioning, A1 − P | C | +0.5 | **+4.5** | **+1.1** | −1.2 |
| Conditioning, A1 − P | F | −0.4 | +1.8 | −0.8 | +1.8 |
| Removal, 54E − A1 | C | −1.0 | +0.2 | −0.7 | −6.0 |
| Removal, 54E − A1 | F | −0.8 | −1.3 | **+1.3** | **+1.5** |

Bold = reliable. Neither effect holds across datasets and pipelines.

## Table 6. Contribution of the pipeline to P (CoMM probe, encoders joined)

| Dataset | Exp58 pipeline | FactorCL pipeline | CoMM pipeline |
|---|---|---|---|
| MOSEI | 70.8 ± 0.2 | 67.2 ± 0.2 | 69.4 ± 0.3 |
| UR-FUNNY | 63.7 ± 0.6 | 59.5 ± 1.0 | 62.3 ± 0.4 |

## Shared reference and sequence length
Share of the matching gain explained by length alone, held-out data:

| Model | MOSEI | MOSI | UR-FUNNY | MUsTARD |
|---|---|---|---|---|
| Official CoMM | 26 % | 93 % | 70 % | 53 % |
| P in C | 74 % | 84 % | 89 % | 80 % |
| 54E at R in C | 88 % | 71 % | 96 % | 94 % |
| Official FactorCL-SSL | 92 % | 57 % | 89 % | 93 % |
| P in F | 73 % | 33 % | 87 % | 95 % |
| 54E at R in F | 76 % | 31 % | 90 % | 98 % |

- The official models have the shortcut too, so published performance coexists with it.
- The penalty acts on the encoder: on MOSEI, retrieval of the right partner among 32 drops to 8–11 % at U1 and U2, against 29–36 % in A1. No task benefits.

## Does vision add to text? (matched P models, all labels)
On MOSEI, adding the trained vision encoder to text changes the score by +0.1 (C) and +0.9 (F); an **untrained** vision encoder adds +0.5 and +1.2. The picture is similar on UR-FUNNY. With so little for vision to add, preferences between shared, text and vision information have little to act on.

## Table 7. Cost, MOSEI, one H100, one seed

| Method | Trainable parameters | Training | Peak memory |
|---|---|---|---|
| FactorCL-SSL | 3.68 M | 0.9 h | not measured |
| CoMM | 2.18 M | 0.5 h | not measured |
| SimCLR | 1.76 M | 0.1–0.2 h | 2–3 GB |
| P | 1.76 M | 0.3–0.5 h | 2–3 GB |
| A1 | 2.09 M | 2.7 h | 11–21 GB |
| 54E | 2.09 M | 3.6–3.8 h | 11–21 GB |

Inference: one encoder pass per preference used. A different preference for each of the seven tasks costs up to seven passes. Whole stage, evaluations included: about 74 GPU hours.

## Limits
- MOSI, MUsTARD and UR-FUNNY have a single task here, so they cannot show task-specific preferences.
- "Best representation by validation" adds selection noise, which penalises methods with many representations. Differences below 1 point are not interpretable.
- CoMM on MOSEI is our extension; there is no published score to compare with.
- The shortcut measure is an estimate: the matching gain that a predictor using only length would obtain.

## Files
[tables/exp64.md](tables/exp64.md), [tables/stage5.md](tables/stage5.md), [EXP66 tables and figures](../exp66_simplex_full/), [EXP65 tables](../exp65_complementarity/tables/).
