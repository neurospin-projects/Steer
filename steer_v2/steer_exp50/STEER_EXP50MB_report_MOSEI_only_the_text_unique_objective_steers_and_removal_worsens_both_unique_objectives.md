# STEER_EXP50 on MOSEI multitask: only the text-unique objective steers, and removal worsens both unique objectives

2026-12-24. Seed 42, one run each: A = control, B = removal (k-means groups). Continuous conditioning (C) is still training and is not covered. [Protocol](STEER_EXP50MB_protocol_steer_exp50_on_MOSEI_multitask_and_UR_FUNNY.md), rules frozen before any result; [tables](STEER_EXP50MB_tables_MOSEI.md). M1 = vision, M2 = text. MOSEI has no factor labels, so shape or any other factor in the unique heads cannot be reported; the measures are held-out objectives.

## 1. Does a preference improve its own objective?

Gain = loss at the centroid minus loss at the own vertex. It must exceed 2 seed SD (Exp39 B, seeds 42-44), with a rank correlation above 0.5.

| objective | 2 seed SD | A: gain (rank corr.) | B: gain (rank corr.) | steers |
|---|---|---|---|---|
| shared, L_R | 0.133 | -0.082 (+0.46) | -0.010 (+0.82) | no |
| unique vision, L_U1 | 0.045 | **-0.097 (-0.99)** | **-0.088 (-0.93)** | no, wrong direction |
| unique text, L_U2 | 0.002 | +0.009 (+0.98) | +0.005 (+0.86) | yes, both, very small |

- **L_U1 responds in order, but the wrong way:** the more weight on U1, the worse its held-out loss (A: 0.320 at R, 0.365 at the centroid, 0.462 at U1). Exp39 B, without conditional negatives, shows the same pattern (0.278, 0.285, 0.330), so neither the conditional negatives nor the removal created it.
- The L_U2 gain is about 9 % of the loss in A and 4 % in B.
- The encoders do move between vertices (linear CKA 0.72-0.98).

## 2. Does removal lower the shared information in the unique heads?

| R2, linear / MLP (test) | A centroid | B centroid | A own vertex | B own vertex |
|---|---|---|---|---|
| u1 from r2 | 0.018 / -0.035 | 0.001 / -0.026 | 0.005 / -0.045 | -0.002 / -0.036 |
| u2 from r1 | 0.021 / -0.039 | 0.007 / -0.030 | 0.009 / -0.048 | 0.004 / -0.037 |

- **The rule is formally met for both heads, but it says little.** A is already near zero, and the MLP finds nothing in either run. There was almost nothing measurable to remove.
- In Exp39 B the same readings are 0.109 / 0.062 (u1) and 0.102 / 0.049 (u2) at the centroid. The large drop is therefore already present in A. A adds conditional negatives, among other training changes, so this comparison does not isolate the cause.

## 3. What does removal cost?

**The cost rule fails.** Limit: own objectives at most 5 % worse, no task more than 1 point lower.

| own objective at its own vertex | A | B | B against A |
|---|---|---|---|
| L_R | 2.547 | 2.558 | +0.4 % |
| L_U1 | 0.462 | 0.557 | **+20 %** |
| L_U2 | 0.093 | 0.103 | **+11 %** |

| task, preference chosen on validation | A | B | B - A | 2 SE of one run |
|---|---|---|---|---|
| sentiment | 64.0 | 63.7 | -0.3 | 1.5 |
| happy | 66.2 | 64.2 | -2.1 (before rounding -2.05) | 1.5 |
| sad | 60.2 | 60.0 | -0.2 | 1.5 |
| anger | 59.2 | 59.7 | +0.5 | 1.5 |
| disgust | 66.3 | 66.6 | +0.3 | 1.5 |

- Happy loses 2 points, beyond the 1-point limit. With one seed and this standard error, it is at the edge of what can be told apart. The other four tasks do not differ.
- The two modalities' groups agree more than on UR-FUNNY: 0.52 at first, 0.46 at the end in A and 0.80 in B. B raises its own agreement, just reaching the level Trifeature requires to start (0.8). They are still not shown to be shared classes.

## 4. Limit that concerns every MOSEI run so far

The MOSEI multitask loader applies no augmentation. The two views of a sample differ only by dropout, so the unique objectives are close to recognising an identical input (losses 0.09-0.56). This may explain why U1 and U2 hardly steer. It has not been tested. The absolute values of L_U1 and L_U2 are small, so the percentages above correspond to 0.095 and 0.010.

## Conclusion

A does not give an encoder that follows all three preferences on MOSEI: one objective of three steers, slightly. B does not help. One seed. Nothing has been changed; stop for discussion.
