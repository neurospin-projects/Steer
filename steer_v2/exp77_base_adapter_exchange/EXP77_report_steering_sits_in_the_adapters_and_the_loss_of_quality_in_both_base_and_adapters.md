# EXP77: exchange of base and adapters between A1 and 54E

2026-12-25. Existing checkpoints, seeds 42, 43, 44, no training. The unmixed models reproduce the stored scores. All numbers: [tables/EXP77_exchange.md](tables/EXP77_exchange.md).

## Answer
1. **The steering of 54E sits mostly in its adapters.** On the base of A1 they keep a span of 32 points (deformation) and 51 (texture), as in 54E (31 and 42). The adapters of A1 on the base of 54E give 11 and 19.
2. **The loss of quality is in both parts.** On MM-IMDb each one alone costs about the same.

| Encoders [h1, h2], centroid, 100 % of the labels | A1 + A1 | A1 base + 54E adapters | 54E base + A1 adapters | 54E + 54E |
|---|---|---|---|---|
| MM-IMDb, mean AP | **61.4** | 60.1 | 60.0 | 59.1 |
| TriFeature, deformation | **72.1** | 44.2 | 58.2 | 70.6 |
| TriFeature, texture | **66.9** | 33.6 | 53.0 | 64.0 |

| Encoders, span over centroid, R, U1, U2 | A1 + A1 | A1 base + 54E adapters | 54E base + A1 adapters | 54E + 54E |
|---|---|---|---|---|
| MM-IMDb, mean AP | 0.9 | 0.9 | 1.9 | 1.0 |
| TriFeature, deformation | 4.8 | 32.4 | 10.6 | 31.1 |
| TriFeature, texture | 5.6 | 50.6 | 18.9 | 42.2 |

## What it means for Exp70
- Protecting the base should keep the steering on TriFeature.
- On MM-IMDb it can recover about half of the loss at most: the adapters are also active at the centroid.

## Limits
- On TriFeature both mixed models are much worse than both originals: base and adapters fit each other. A bad mixed model therefore does not show that a part is damaged. The MM-IMDb split (1.4 and 1.3 points, sum close to the total of 2.3) is easier to read, but has the same limit.
- With the adapters of 54E on the base of A1, the vertices do not follow the expected factors: deformation is 65.7 at U1 and 70.7 at U2.
- Spans here use four preferences chosen on the test scores: descriptive, not the reproducible span of Exp69.
