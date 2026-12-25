# EXP70 and EXP71: launch protocol, written before any result

2026-12-25, night. Approved by the user: Exp70 and Exp71 on TriFeature and MM-IMDb, seeds 42, 43, 44. Design and earlier checks: `EXP70_71_design_removal_through_the_adapters_only_or_through_the_heads_only.md`.

| | Exp70 | Exp71 |
|---|---|---|
| Removal penalty | encoder penalty of 54E, unchanged | head penalties of C1 (within-group share on r1, r2; between-group share on u1, u2), unchanged |
| Its gradient reaches | the R and U adapters | the four heads |
| Its gradient does not reach | base, heads | base, adapters |
| Encoder penalty | yes (that is the penalty) | no |
| Acquisition, routing, conditioning, schedule, starting point, data stream | those of 54E and A1 | the same |

- TriFeature: both start from the stored epoch-30 state of A1 of the same seed, as 54E did. MM-IMDb: from scratch with the seed of 54E and A1.
- **One change besides the destination in Exp70:** the strength gamma keeps its rule (removal over acquisition ratio), but the ratio is measured on the adapters, where the penalty now acts, not on the base. Its value is therefore not the number of 54E.
- **Exp71 on MM-IMDb is an adaptation**: same penalty functions, coefficient rule, ramp and refresh as TriFeature, inside the trainer of the real datasets. `verify71mm.py` compares the penalty with the TriFeature function and checks the gradients.
- **Expected limit of Exp71, stated in advance:** heads do not receive the preference. Steering can only come from the conditioned encoder of A1.

## Evaluation (Exp69, unchanged)
16 preferences; 5, 10, 25, 100 % of the labels; [r1, u1, r2, u2] primary, [h1, h2] secondary, single and grouped heads; V1, regional and leave-one-seed-out choices; no test label for a choice; all seeds reported. TriFeature: 3,000 held-out and 200 test images. MM-IMDb: weighted and macro F1 (released CoMM protocol), mean AP, AP of 23 genres (diagnostic).

## Answers
Reported as differences with paired intervals against A1 and 54E of the same seeds; better or worse = 95 % interval and three seeds on the same side, otherwise level. The rules S1 to S4 of the design are kept as descriptive diagnostics; they are not conditions of success (decision of the user).

No other variant, strength or dataset is launched.
