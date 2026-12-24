# STEER_CEILING: specialists gain nothing in deformation and only 2 to 3 points in texture

Trifeature, seed 42, epoch 200. S = P without the gradient of L_R on the encoders. Held-out 3,000 [test 200], linear/MLP. Protocol: `STEER_CEILING_protocol_*.md`.

| factor | S - P | prespecified reading |
|---|---|---|
| deformation, h1 | -2.9/-1.2 | no accuracy to gain by specialising |
| texture, h2 | +2.4/+2.9 | undecided (between +2 and +5) |

- The +5 rule for acquisition steering is above what these specialists reach over P. With these objectives the rule is probably out of reach on this task; it stays in force and is reported, next to selective steering.
- Specialists do not drop shape from the encoder by themselves: 90/89 in h1 and 99/93 in h2. The unique objectives alone do not suppress shared information, so selectivity needs an explicit term.
- They do carry less shape in the heads: u2 62/69 against 85/92, u1 64/72 against 73/83.

| quantity | specialists S | plain P | S - P |
|---|---|---|---|
| shape in h1 | 89.8/89.1 [86.5/87.5] | 96.8/96.8 [98.0/97.0] | -7.0/-7.7 |
| deformation in h1 | 70.5/83.4 [73.5/84.0] | 73.4/84.6 [75.0/84.0] | -2.9/-1.2 |
| shape in h2 | 98.9/93.2 [100.0/92.5] | 100.0/99.9 [100.0/100.0] | -1.1/-6.8 |
| texture in h2 | 75.2/72.8 [75.0/72.5] | 72.8/69.9 [71.5/65.5] | +2.4/+2.9 |
| shape in r1 | 88.1/89.8 [87.0/87.0] | 98.4/98.5 [98.5/99.0] | -10.3/-8.7 |
| deformation in r1 | 68.9/75.1 [72.0/74.5] | 66.5/76.5 [63.5/77.0] | +2.4/-1.4 |
| shape in r2 | 93.2/89.9 [93.0/93.5] | 100.0/100.0 [100.0/100.0] | -6.8/-10.1 |
| texture in r2 | 60.3/64.0 [56.5/58.0] | 62.0/61.2 [59.0/55.5] | -1.7/+2.8 |
| shape in u1 | 64.4/72.4 [66.5/73.5] | 72.6/82.6 [70.0/85.0] | -8.2/-10.2 |
| deformation in u1 | 78.1/82.1 [76.0/85.0] | 81.3/83.9 [81.5/85.0] | -3.3/-1.8 |
| shape in u2 | 61.5/69.4 [58.5/70.5] | 85.0/92.1 [86.5/92.5] | -23.5/-22.8 |
| texture in u2 | 60.0/67.5 [59.0/69.5] | 57.0/67.2 [57.0/66.5] | +2.9/+0.3 |

**Limits.** One seed. The references of S are weaker (shape in r1 88/90 against 98/99), which could lower S. Ceiling of these objectives only, not of the task.
