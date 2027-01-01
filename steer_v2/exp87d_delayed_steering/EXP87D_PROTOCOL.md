# Exp87-D protocol: steering from the first update, or after the acquisition warm-up

Requested by the user on 2027-01-01; committed before any training. The user's message calls it Exp87. In this repository Exp87 is already the neuroimaging study, so this one is **Exp87-D**. The message refers to an earlier protocol that was not available here; the design below follows the message itself.

Question: does it help to learn the representation first and to steer it later?

Models: A1, A1-delayed, 54E, 54E-delayed. TriFeature and MM-IMDb; seeds 42, 43, 44; 12 new trainings. A1 and 54E are the existing runs.

## The one change
Until the end of the acquisition warm-up (epoch 30 of 200 on TriFeature, 15 of 100 on MM-IMDb) each update uses the centroid only, with the objective of P, and the adapters receive no gradient and no weight decay. An adapter adds A B to a layer and A starts at zero, so the adapters add exactly zero: the output does not depend on the preference, and the gradient of the base and of the heads is that of P.
From the next update on: 15 preferences at the current position of the original schedule, adapters trained, same learning-rate schedule, same optimiser object. The states of base and heads continue; those of the adapters start at zero because they have never been updated.
Unchanged: total number of updates, start of the conditional negatives (ramp after the warm-up), start, ramp and calibration rule of the penalty, data order, seeds. On TriFeature 54E-delayed continues from epoch 30 of A1-delayed, as 54E did from A1.

What is not separated by this design: after the warm-up the delayed adapters have had 15 % fewer updates and see a lower learning rate. A difference can come from either.

## Proof of blindness, in each run
At the first steered update the code measures the largest entry of every adapter matrix A (must be 0) and the largest difference between the outputs at the three vertices and at the centroid (must be below 1e-5); otherwise the run stops. After training, the weights at the last saved epoch inside the blind phase (30 and 10) are compared with those of P at the same epoch; differences from rounding are reported.

## Evaluation and analysis
Same evaluations and choices as Exp86-N. Contrasts per seed: A1-delayed - A1; 54E-delayed - 54E; their difference; at the consensus preference, at the centroid, mean over preferences; spans; rank correlation between seeds; on TriFeature, shape in the unique heads. "Consistent" = same sign in three seeds; "supported" = the 95 % t interval also excludes zero. No pooled verdict when the two datasets disagree.

Cost: TriFeature 2.6 h for the pair, MM-IMDb 2.3 h and 2.8 h: about 23 GPU-hours.
