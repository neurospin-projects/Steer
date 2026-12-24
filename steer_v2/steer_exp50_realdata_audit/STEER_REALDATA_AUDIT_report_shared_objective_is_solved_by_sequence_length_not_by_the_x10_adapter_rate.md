# Real-data audit: on MOSEI and UR-FUNNY the shared objective is solved mostly from sequence length; the x10 adapter rate is not the explanation

2026-12-24. Saved models only, no training. Seeds 42-44. Analysis by an independent agent (Fable); items marked **[V]** were re-checked separately, the others were not.

## Verdict

- **[V]** The recent runs (Exp31, Exp34, Exp39, STEER_EXP50 real data) use adapter rate x1 and clipping at 1. V1 used x10, but without exclusive routing. No checked run combines the two factors that made Trifeature fail.
- No output growth: largest h in any measured model 67 (Trifeature: 46,000 failing, 5-7 healthy).
- **[V]** Both modalities of a sample always have the same length, and the encoder reads the last padded position without a mask. L_R can therefore pair samples by length.
- These runs are not a fair test of STEER, and not evidence of a fundamental limit.

## Swap test [V]

Held-out test split, clean inputs, R vertex, batches of 128 (chance 4.85). Each text is replaced by the text of another sample.

| L_R | true partner | stranger, same length | stranger, random | share of the gap explained by length |
|---|---|---|---|---|
| UR-FUNNY, Exp39 B | 4.12 | 4.36 | 6.65 | 90 % |
| UR-FUNNY, Exp31 | 4.18 | 4.27 | 6.17 | 96 % |
| MOSEI, Exp39 B | 2.56 | 3.18 | 8.96 | 90 % |
| MOSEI, Exp31 | 2.22 | 2.33 | 9.33 | 98 % |

Share = (random - same length) / (random - true). Independent measure: top-1 among 32 (chance .031), clean inputs against clean inputs of equal length: UR-FUNNY Exp39 B .117 -> .057, V1 .099 -> .043; MOSEI Exp39 B .578 -> .058, V1 .608 -> .050.

## Other problems in the set-up

- **[V]** UR-FUNNY: the drop augmentation zeroes the same positions in both modalities, a second shortcut for L_R. Drawing it separately raises L_R from 2.9 to 5.6 (not re-checked).
- **[V]** MOSEI has no augmentation: the two views are identical in evaluation, and L_U is .09 at the centroid on shuffled batches. There is almost nothing to solve.
- **[V]** "L_U1 is inverted on MOSEI" comes mostly from the evaluation order in Exp39 B: gain -.039 in file order (neighbouring clips together), +.002 shuffled. In Exp31 a smaller inversion remains (-.081 -> -.016). STEER_EXP50 MOSEI A and B were evaluated on unshuffled validation data and need re-evaluation.
- UR-FUNNY vision is sparse (75 % zero frames), so L_U1 is hard to learn. Two standard errors of its label accuracy are 3.1 points, against effects of about 2.
- SSL adds 0-4 points of balanced accuracy over a random encoder, with or without STEER.
- Exp34, "3 of 5 MOSEI tasks uninformative", is disputed: raw features reach AUC .70 (sad), .71 (anger), .79 (disgust). Not re-checked.

## Not known

- Whether vision and text share enough content once the shortcuts are gone, and whether STEER would then steer.
- STEER_EXP50 real-data weights are not local; that they behave the same is inferred from the same loader and optimiser settings.
- The claim is about L_R, not about label accuracy: whether removing the shortcut improves accuracy is untested.

## Proposed order

1. Repaired loader, without STEER: equal-length batches, separate augmentation per modality, augmentation on MOSEI, shuffled evaluation. Plain encoder and R / U1 / U2 specialists. If equal-length matching stays near chance, these datasets cannot test L_R.
2. Only if matching works and the specialists specialise: conditional STEER at x1, with and without routing, three seeds.
