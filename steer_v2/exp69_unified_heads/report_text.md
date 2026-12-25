# EXP69: choosing a preference works on TriFeature; on real data the span is stable only on MM-IMDb, and one preference per task brings no gain over a common one

2026-12-25. Four concatenated heads [r1, u1, r2, u2], 7 datasets, 15 dataset-pipeline combinations, seeds 42-44, 16 preferences, no new SSL training. Rules frozen before the missing scores were computed: [EXP69_PROTOCOL.md](EXP69_PROTOCOL.md). The representation was chosen by the project lead **after** the exploratory results of Exp68B.

## Short answer
- **TriFeature: the four properties hold for 54E.** Selecting a preference per task gives 70.0 against 62.8 at the centroid, 61.6 for P and 55.7 for the best baseline (5-10 % of the labels); span 31.5 points; the three seeds agree.
- **Real data: no dataset passes the four.** MM-IMDb passes two for 54E (span, stability). MOSEI, UR-FUNNY, MOSI and MUsTARD are close to flat, or the seeds disagree.
- **On real data the span is mostly downward:** bad preferences lose more than good ones gain (MM-IMDb 54E, few labels: -3.0 against +0.6).
- **A control added afterwards limits the TriFeature claim:** P allowed to choose one of its heads or encoders per task reaches 71.5, as good as 54E's selected preference on four heads (70.0). 54E free to choose both reaches 76.2.
- **Unexpected positive:** on MM-IMDb one common preference close to U2 improves A1 over its centroid by 1.2 AP (few labels) and 1.0 (all), in every seed.

![Summary](figures/fig9_summary.png)

## Verdicts
Few labels (5-10 %) / all labels. Pipelines are never pooled. "Best baseline" = best of SimCLR, CoMM, FactorCL (own output), per budget.

<<verdicts>>

## Q1. Is it competitive?
- TriFeature: yes, for P, A1 and 54E.
- MM-IMDb: no. CoMM 56.4 / 61.7, A1 selected 55.4 / 59.9, 54E selected 55.1 / 59.6, P 53.9 / 59.0. SimCLR alone gives 55.2 / 61.4.
- MOSEI: 1 to 2 points below the best baseline with few labels; level with all labels in the CoMM pipeline. UR-FUNNY: level in our pipeline only. MOSI and MUsTARD: up to 10 points below, small test sets.
- **54E against A1.** On four heads the cost of 54E nearly disappears: MM-IMDb -0.2 / -0.2. It is higher in the CoMM pipeline of MOSEI with few labels (+1.0, three seeds) and lower in the FactorCL pipeline with all labels (-0.9).
- **Consequence of the choice of representation.** On real data the four heads are usually below [h1, h2] for P and A1: with few labels P -1.5 (MM-IMDb) and -2.2 to -2.3 (MOSEI). They remove 54E's disadvantage partly by lowering the others ([table](tables/exp69_heads_vs_encoders.md)). The paper must show both. On TriFeature the four heads are better (+2.2 for P with few labels).
- Official protocols ([table](tables/exp69_official.md)): MOSEI, ordinary accuracy 79.2-79.3 in our pipeline (FactorCL-SSL: 74.5 published, 72.8 here; predicting the majority: 71.0). UR-FUNNY 63.4 against CoMM 63.1-63.4. MM-IMDb, released probe: 54E 61.4 weighted F1, A1 61.2, CoMM 60.8, SimCLR 61.7. MOSI and MUsTARD in the CoMM pipeline: below CoMM.

## Q2. How large is the span?
![Performance and span](figures/fig4_performance_and_span.png)

| Dataset, 54E | Labels | Raw span | Reproducible span | Reproducible best - centroid | Centroid - reproducible worst |
|---|---|---|---|---|---|
| TriFeature | 5-10 % | 31.5 | +31.5 | +7.2 | +24.3 |
| TriFeature | 100 % | 30.2 | +28.7 | +3.6 | +25.1 |
| MM-IMDb | 5-10 % | 4.6 | +3.6 | +0.6 | +3.0 |
| MM-IMDb | 100 % | 3.9 | +2.7 | +0.1 | +2.6 |

Other datasets: [span table](tables/exp69_span.md). A1 has a smaller span everywhere, but on MM-IMDb with few labels its upward part is larger than that of 54E (+1.2 against +0.6). **The removal term widens the span by making unsuitable preferences worse, not by making suitable ones better.** TriFeature is the exception for texture and deformation.

A classifier fitted at the centroid and applied elsewhere loses up to 21 points on 54E's encoders (MM-IMDb, at U2). The preference moves the representation a lot; most of this movement is not useful information.

## Q3. Which region suits which task?
54E, 5-10 % of the labels, test scores. The preference shown is the V1 consensus of the three seeds; the selected score and the gain are those of the left-out seeds (choice on two seeds, score on the third). A1, 25 % and all labels: [regions](tables/exp69_regions.md).

<<regions>>

- TriFeature: shape R, deformation between R and U1, texture between R and U2: the intended regions. Not exactly the vertices for the two unique factors.
- MM-IMDb: nearly everything lies along R-U2. Poster genres (animation, family) go toward R, never U1.
- MOSEI: only fear chooses the same place (R) in the two official pipelines; it does not in ours. The other tasks change with the pipeline.

## Q4. Do the seeds agree?
![Stability](figures/fig3_stability.png)

54E, 5-10 % of the labels, choice of each seed before the consensus. All models and budgets, with distance, regret and held-out acceptance: [seeds](tables/exp69_seeds.md).

<<seeds>>

- **TriFeature: yes.** 2 of 3 tasks identical, the third one step apart; rank correlation 0.96 (chance 0.02).
- **MM-IMDb: on regions, not on points.** 54E: 1 of 19 genres identical, 7 within one step, a region for 19 of 19; rank correlation 0.66 (chance 0.11). A1 is more stable: 5 identical, 14 within one step, 0.81. With all labels 0.53-0.54.
- **MOSEI multitask:** 0.20 / 0.47 / 0.53 with few labels, 0.28 / 0.14 / 0.33 with all (own / FactorCL / CoMM pipeline). The regional procedure still returns a region for most tasks: **a declared region is not evidence of agreement** when the rank correlation is this low.
- **UR-FUNNY, MOSI, MUsTARD:** a single task and rank correlations from -0.2 to 0.6. Nothing reliable. The identical picks on UR-FUNNY (FactorCL pipeline) have a rank correlation of 0.18.
- No landscape of 54E is flat by our rule (its bad preferences are clearly worse). Those of A1 often are: 2 of 3 tasks on TriFeature with all labels, 1 to 2 of 7 on MOSEI in two pipelines.

## Q5. Does adapting the preference help?
![Selected, centroid, common](figures/fig6_selected_centroid_global.png)

| | Labels | Centroid | One common preference | Per task, V1 | Per task, regional | Preference of another task | Random | Vertices only |
|---|---|---|---|---|---|---|---|---|
| TriFeature, A1 | 5-10 % | 62.7 | 63.6 | 63.7 | 63.3 | 62.2 | 62.6 | 63.7 |
| TriFeature, 54E | 5-10 % | 62.8 | 63.7 | **70.0** | 69.7 | 44.2 | 57.9 | 69.4 |
| TriFeature, 54E | 100 % | 78.4 | 80.6 | **82.3** | 82.0 | 68.3 | 72.2 | 82.8 |
| MM-IMDb, A1 | 5-10 % | 54.2 | 55.3 | 55.4 | 55.4 | 55.2 | 54.2 | 55.3 |
| MM-IMDb, 54E | 5-10 % | 54.5 | 55.1 | 55.1 | 55.1 | 54.9 | 53.8 | 54.2 |
| MM-IMDb, 54E | 100 % | 59.6 | 60.0 | 59.6 | 59.6 | 59.7 | 58.8 | 59.1 |

- On TriFeature the right preference matters: another task's preference costs 26 points.
- On MM-IMDb another genre's preference costs 0.2. The gain over the centroid is that of one common preference; with all labels the choice per genre is slightly worse (-0.3).
- MOSEI: per task minus common is +0.4 (CoMM) and +0.3 (FactorCL) with few labels, negative with all labels.
- The interior of the simplex helps on MM-IMDb (54E: +1.0 against vertices only). On TriFeature it adds nothing reliable (+0.6 / -0.5).

### Control added after the results: free choice of a head, without steering
Not in the protocol. P chooses per task one of ten representations on the selection scores of two seeds; same scoring.

<<control>>

- TriFeature: P with a free head choice equals 54E on four heads. **The concatenation hides from P what its separate heads already contain.** With both free, 54E keeps +4.7 / +1.5 (three seeds each).
- Real data: 54E, both free, does not beat P reliably, except in the CoMM pipeline: MOSEI with few labels (+0.9, three seeds) and sentiment with all labels (+0.8). MOSI and MUsTARD also show positive cases in three seeds (up to +4.6), at scores near chance and with preferences that change with the seed.
- The paper needs this comparison: a reader will ask why not simply choose a head.

## Q6. Is there a task-specific effect once the common one is removed?
Diagnostic only. Figures 7, [table](tables/exp69_interaction.md).
- TriFeature 54E: yes, large (9.9 points, 82 % of the reproducible effect).
- MM-IMDb 54E: yes, small: 0.71 AP, correlation between seeds +0.48, p = 0.001. The common effect is larger (1.02).
- MOSEI 54E: about 0.5-0.65 points in the two official pipelines with few labels.
- So tasks do differ, reproducibly. The effect is too small to survive the noise of choosing a preference per task.

## Q7. What do the heads contain?
![Heads](figures/fig8_heads_few_labels.png)

**TriFeature** (true factors known; linear probes; [table](tables/exp69_heads.md)):

<<tri>>

- 54E passes the head rule for the four heads: the preference changes intended minus unintended accuracy by +17 to +42 points. Mostly by removing the unwanted factor: the intended one gains 0 to 4 points with few labels.
- **Specialised is not disentangled.** At the centroid shape is read from u1 at 42 and from u2 at 55 with few labels (78 and 97 with all). Only u2 at U2 comes near chance with few labels (15), and it is back at 46 with all labels. No removal claim is possible.
- At U2 texture is read better from r2 (50) than from u2 (43): r2 also changes role with the preference.
- C1 and 54B (seed 42 only) have cleaner u2 at the centroid (14 and 41) but also shape at R (86 and 100).

**Real data:** contents are not identifiable. Indirect evidence: u1 - u2 follows raw vision - raw text over the tasks (54E: rank correlation 0.86-1.00 on MM-IMDb and MOSEI), and so does r1 - r2 (0.71-0.98). Heads carry their own modality; this says nothing about unique or shared. On MM-IMDb u1 loses 3.3 and u2 loses 3.7 when moving to their *own* vertex. Label tables of this kind are not a partial information decomposition.

## The five questions
1. **Is 54E sufficient?** No. It demonstrates the mechanism on TriFeature. On real data it gives a stable span on MM-IMDb, without useful gain per task.
2. **Strongest real evidence?** MM-IMDb (stable regions, small reproducible genre-specific effect), then MOSEI in the CoMM pipeline with few labels. UR-FUNNY, MOSI and MUsTARD should not carry the claim.
3. **A1 or 54E on four heads?** TriFeature: 54E (+6.3 / +1.8). Real data: equal performance; 54E has the wider span, A1 the more stable choices on MM-IMDb and the better upward part. 54E is not better, only no longer worse.
4. **What limits us?** In this order:
   - *Encoder steering.* The dependence exists but goes in the wrong direction: movement without gain, and own vertices that lose information.
   - *Collateral damage.* The penalty cancels at the centroid, yet at the centroid 54E's encoders are below A1: MM-IMDb -4.5 / -2.3, TriFeature -1.9 / -1.5, MOSEI -0.5 to -1.5 (three seeds). The damage comes from what the other preferences do to shared parameters.
   - *Task demand.* Even the best preference on test is 1.1 AP above the centroid on MM-IMDb. Better selection cannot find what is not there.
   - *Accessibility* explains the difference between heads and encoders. *Selection* is not the bottleneck. *Disentanglement* is incomplete on TriFeature and unknown on real data.
5. **What must change next?** Remove information only through parameters that depend on the preference, so that the centroid and suitable preferences are not degraded (Exp70), and judge it by the *upward* part of the span. Exp71 has a weaker case: gradients restricted to the heads cannot steer the encoder. Design and costs: `steer_v2/exp70_adapter_removal/EXP70_71_design_removal_through_the_adapters_only_or_through_the_heads_only.md`. Neither has been launched.

## Limits and deviations
- The representation was chosen after seeing MM-IMDb scores; comparisons between representations are exploratory.
- The best baseline is chosen on test per budget: strict for us. FactorCL-SUP uses labels and is not counted.
- Intervals cover genres or test samples, not seeds; three seeds only. Many comparisons: isolated successes (UR-FUNNY FactorCL few labels, MUsTARD A1 all labels) coincide with unstable preferences and are not confirmations.
- MOSEI runs before Exp53 excluded (length leak). Our SimCLR has no shared heads: six evaluations do not exist. 54B and C1: seed 42 only. MOSEI vision adds little to text (Exp65), so a weak test of steering.
- Reused scores were recomputed on a sample of cells: 0 difference.

Figures: 1 seeds and consensus, 2 A1 and 54E landscapes, 3 stability, 4 performance and span, 5 label efficiency, 6 selection policies, 7 task-preference effect, 8 heads, 9 summary (`figures/`, PNG and PDF).
