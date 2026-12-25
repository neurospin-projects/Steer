# EXP59 report: MOSEI tasks mostly agree, the text specialist is first or level

Question: do different MOSEI tasks need different specialists? Existing Exp53 checkpoints, **seed 42 only**, no training. Balanced accuracy on the official test split (chance 50), 5 and 10 % labels. The representation is fixed; only C is chosen inside the labelled rows.

**Answer: no reliable competition.** With both modalities read together, text has the best score of the three specialists on all seven tasks. The only disagreement appears in one of the four tables, with intervals that touch 0.

## Matched multimodal: vision encoder + text encoder, 80 dimensions for every model

| task | shared | vision | text | joint | vision + text | untrained | raw |
|---|---|---|---|---|---|---|---|
| happiness | 65.4 | 62.9 | 65.9 | 66.5 | 65.0 | 63.4 | 66.3 |
| sadness | 59.3 | 58.1 | 60.3 | 60.8 | 60.6 | 57.9 | 59.7 |
| anger | 57.8 | 54.6 | 58.9 | 58.1 | 57.7 | 55.7 | 56.6 |
| disgust | 67.9 | 61.8 | 69.0 | 68.3 | 68.2 | 63.1 | 66.7 |
| fear | 54.6 | 54.2 | 55.6 | 56.4 | 55.8 | 53.4 | 54.2 |
| surprise | 56.1 | 53.3 | 57.1 | 57.7 | 56.7 | 55.1 | 55.7 |
| sentiment | 67.0 | 61.7 | 68.2 | 68.3 | 67.7 | 62.1 | 68.8 |
| mean | 61.2 | 58.1 | 62.1 | 62.3 | 61.7 | 58.7 | 61.1 |

The vision and text specialists train one encoder; the other stays at its starting weights. "vision + text" joins the two trained encoders. Raw features have more dimensions, so they are not matched.

## Individual modalities: one encoder, 40 dimensions

| task | vision encoder: shared | vision | joint | untrained | text encoder: shared | text | joint | untrained |
|---|---|---|---|---|---|---|---|---|
| happiness | 61.9 | 61.7 | 62.5 | 62.3 | 63.9 | 62.3 | 63.4 | 57.6 |
| sadness | 57.1 | 56.6 | 56.0 | 56.5 | 58.9 | 59.1 | 59.5 | 55.6 |
| anger | 55.3 | 53.0 | 53.0 | 54.2 | 61.1 | 59.6 | 61.3 | 55.5 |
| disgust | 60.4 | 53.7 | 56.1 | 55.3 | 69.2 | 69.8 | 70.4 | 64.3 |
| fear | 52.3 | 51.6 | 51.4 | 50.6 | 58.5 | 58.3 | 58.8 | 56.1 |
| surprise | 51.2 | 48.6 | 51.1 | 50.0 | 58.8 | 60.3 | 59.7 | 57.4 |
| sentiment | 59.8 | 55.8 | 57.5 | 56.6 | 68.0 | 68.5 | 69.1 | 61.9 |
| mean | 56.9 | 54.4 | 55.4 | 55.1 | 62.6 | 62.6 | 63.2 | 58.4 |

## The rule

Fixed before computing these tables, but after the averages of Exp53 were known. A task prefers a specialist if it beats both others by at least 1 point with 95 % intervals above 0. Tasks compete if two of them prefer different specialists.

| read-out | 5 and 10 % labels | 100 % labels |
|---|---|---|
| one encoder | **yes**: anger prefers shared (+1.5, +0.1 to +2.8), surprise prefers text (+1.5, 0.0 to +3.0) | no (disgust: text) |
| both encoders | no (sentiment: text) | no (sadness, anger, sentiment: text) |

The single "yes" is weak: two tasks out of seven, intervals at the edge of 0, no correction for seven tasks, one seed. Anger turns towards text with all labels (+0.9, interval includes 0) and with both encoders.

## What else the matrix shows

- **The shared objective helps the vision encoder:** shared is above the vision specialist by 6.6 points on disgust, 4.1 on sentiment, 2.6 on surprise and 2.3 on anger (5 and 10 % labels, intervals above 0). With all labels these intervals include 0.
- **Training on vision alone adds nothing** over untrained weights (54.4 against 55.1).
- **Happiness and sadness use vision, the others do not.** Adding the vision specialist to the text encoder brings +2.7 and +1.5 there, and lowers anger, disgust, fear, surprise and sentiment by 0.8 to 3.7. But an untrained vision encoder does the same job (65.9 against 65.0 on happiness), so this is information of the input, not of L_U1.
- **The joint model has the best mean, or is level with it.** Specialists do not beat it, which leaves little for a preference to win.

## Limits

One seed for the specialists. MOSEI failed the reference rule of Exp53, and L_R overfits there, so "shared" is a poorly trained specialist: a better one could change the matrix.

All tables, with 100 % labels and paired differences: [matrix_mosei.md](tables/matrix_mosei.md).
