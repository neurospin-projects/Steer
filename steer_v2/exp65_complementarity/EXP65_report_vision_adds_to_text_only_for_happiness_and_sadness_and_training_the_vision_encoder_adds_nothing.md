# EXP65: vision adds to text only for happiness and sadness (and slightly for humor), and training the vision encoder adds nothing

2026-12-25, Stage 4, no training. Protocol: `EXP65_PROTOCOL.md`, written before the results. Frozen encoders, P, A1, 54E (3 seeds), specialists (seed 42). Balanced accuracy, 95 % intervals over videos. Full tables: `tables/`.

## Main result: what the second modality adds to text

`paired - shuffled`: information that belongs to the sample. `paired - untrained`: what training the vision encoder brought. `raw - alone`: averaged raw visual features. Model P, * = passes the rule (at least 1 point, interval above 0, all seeds positive).

| Task | paired - alone, 100 % | paired - shuffled, 100 % | paired - untrained, 100 % | raw - alone, 100 % | paired - shuffled, 5-10 % |
|---|---|---|---|---|---|
| happiness | +4.5 * | **+4.8 (+3.1, +6.6) \*** | +0.0 | +4.9 * | **+3.7 \*** |
| sadness | +1.6 * | **+1.7 (+0.3, +3.2) \*** | -0.9 | +2.4 * | **+1.8 \*** |
| humor (UR-FUNNY) | +0.7 | +0.9 (-0.5, +2.3) | -0.3 | +0.8 | +1.1 * |
| sentiment | +0.4 | +0.5 | -0.2 | +0.8 | +0.0 |
| surprise | -0.1 | +0.3 | +0.1 | -0.6 | -0.6 |
| anger | -0.9 | -0.6 | -0.6 | -0.7 | -0.9 |
| disgust | -0.8 | -0.8 | -0.7 | -0.4 | -0.7 |
| fear | -0.8 | -0.6 | -0.6 | +0.5 | -1.1 |

From vision, adding text brings +8.0 (MOSEI) and +8.2 (UR-FUNNY) at 100 % of the labels, and there training helps (+4.6 and +5.4 over an untrained text encoder).

## Answers

1. **Does vision add useful information?** For happiness and sadness clearly, for humor about one point (significant with few labels for P, and for the seed-42 specialists at 100 %: +2.4), for the other five tasks no.
2. **Is it real pairing?** Yes: shuffled visual embeddings lose the gain, and matched noise behaves like shuffled ones.
3. **Is it learned?** **No.** As a partner of text, a trained vision encoder is never reliably better than an untrained one, for any model or task. Raw averaged visual features do at least as well on average.
4. **Is the joined probe the problem?** Only with few labels: an irrelevant partner costs a little over 1 point on average at 5-10 % for P (more for the rare emotions). A learned weight for the second block removes most of that cost; tuned C, no block normalisation or PCA do not change the conclusions.
5. **What does the variance penalty do?** In 54E at the centroid the vision branch becomes worse than an untrained one (-1.4, interval -2.2 to -0.7, on MOSEI).
6. **Do the preferences control this contribution? Yes, on MOSEI.** In 54E the paired visual contribution, averaged over tasks, is +0.1 to +0.7 at the preferences where U1 has at least half of the weight, and -1.4 to -2.0 where R has at least half and U1 at most a quarter. This is the intended direction. Its best value (66.0-66.1) stays just below the joined encoders of P (66.6), so it does not become a gain. On UR-FUNNY it hardly changes.
7. **Which tasks could reward a multimodal preference?** Happiness first, sadness second. Happiness is also the only task where the V1 consensus is stable (U1, Exp60 and Exp66). The two experiments agree.

## Why the vision encoder learns nothing useful (`vision65.py`)

| | UR-FUNNY vision | UR-FUNNY text | MOSEI vision | MOSEI text |
|---|---|---|---|---|
| constant input features | 168 of 371 | 0 of 300 | 0 of 35 | 0 of 300 |
| valid frames without content | **74 %** | 1 % | 4 % | 0 % |
| variance of the frames inside a sequence | 72 % | 89 % | **32 %** | 94 % |
| finds its other view among 128, **untrained** | 25 % | 36 % | **94 %** | 37 % |
| the same, trained | 54 % | 69 % | 98 % | 79 % |
| cosine between two views, untrained | 0.90 | 0.68 | 0.95 | 0.74 |
| balanced accuracy, untrained -> trained | 57.5 -> 56.1 | 58.7 -> 63.2 | 58.6 -> 57.6 | 60.8 -> 65.5 |

- **MOSEI:** a face hardly changes during a sentence, so the two views of a clip are almost identical and different from other clips before any training. The contrastive task is solved from the start, by identity, and gives no reason to learn expression.
- **UR-FUNNY:** three frames out of four are empty and almost half of the features are constant.

This is a property of the data and of the augmentation, not of STEER: SimCLR's vision encoder has similar scores (54.5 on UR-FUNNY, 59.5 on MOSEI sentiment, against 55.8 and 58.2 untrained, EXP63).

## Limits

Mechanism 3 for MOSEI is an explanation supported by the view-retrieval numbers, not a tested intervention. The specialists have one seed. Rare emotions have few positives in the test set and wide intervals.
