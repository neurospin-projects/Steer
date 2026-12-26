# Exp85: A1 and 54E with 5 preferences per update instead of 15

Written before any run. Requested by the user on 2026-12-26: redo all the tasks with m = 5.

**What changes.** At every update the trainers use 5 of the 15 grid preferences, drawn at random without replacement, instead of all 15. The annealing of PaLoRA is applied to the drawn preferences as before. The draw depends only on (seed, update), so A1 and 54E of one seed see the same preferences and an interrupted run continues identically. A draw in which one objective would have zero weight in all five preferences is drawn again (probability 0.1 %); the trainers need every objective at each update.

**What does not change.** Losses, penalty, calibration, routing, learning rates, epochs, number of updates, data order, evaluation at the 16 preferences, probes, selection. The original trainers and evaluation scripts run unmodified; the draw is installed by `m85.py`. With 15 preferences `m85.py` must reproduce the original preferences exactly (checked).

**Runs.** A1 and 54E, seeds 42, 43, 44, on the 12 dataset and pipeline pairs of Exp54–72: TriFeature; MM-IMDb; AV-MNIST; MOSEI and UR-FUNNY in our pipeline; MOSEI, UR-FUNNY, MOSI, sarcasm in the FactorCL and CoMM pipelines. 72 trainings. P and the baselines have no preference grid and are reused. On TriFeature 54E starts from epoch 30 of the new A1 of the same seed, as before.

**Comparison.** Same functions as Exp78 (three criteria, four heads primary, 100 % of the labels main, 5–10 % second), m = 5 against m = 15 for the same configuration, and against P and the baselines. Questions, in this order:
1. Does steering still exist (span, up and down from the centroid)?
2. Is the preference reproducible between seeds (rank correlation, choice)?
3. Is the level at the centroid and at the selected preference the same as with 15?
4. TriFeature: shape in u1 and u2, both test sets.
5. Training time.

A difference is called better or worse only if the three seeds agree in sign and the paired bootstrap interval excludes 0; otherwise level. Training-health failures are reported and kept, not repaired. No seed is dropped.

**Known risk, stated in advance.** Exp27h: with exclusive routing, 5 random preferences did not reproduce the 15-preference model on TriFeature (U1 −9, U2 −10). That model had no continuous conditioning and no encoder penalty. The same loss is possible here. The number of updates is equal, so each run sees a third of the preference evaluations: a loss can come from this and not only from the sampling noise.
