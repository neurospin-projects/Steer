# STEER: real-world generalisation. Objective, audit and plan

2026-12-25. Direction set by the user. Parts 1 to 3 record it; parts 4 to 7 are the audit and the proposed plan. **Nothing in the plan is launched until the user approves it.**

## 1. Objective

Show that one pretrained multimodal model gives a continuously steerable family of representations, in which different downstream tasks benefit from distinct and reproducible regions of the preference simplex, at competitive absolute performance and without retraining the encoder.

Chain to establish, one property at a time: selective information allocation → preference-dependent representations → meaningful change of downstream scores → a preference per task → better adaptation. Complete removal of information is not required, but residual information and collapse are always reported.

**Preferences:** all 16 points (15-point grid, step 0.25, and the centroid), never only the vertices. Intermediate optima are allowed, not imposed. **Selection:** STEER V1 consensus, unchanged.

| criterion | question |
|---|---|
| 1. absolute performance | competitive with P, A1, SimCLR, FactorCL, CoMM, unimodal models and specialists, under matched data, labels and evaluation? |
| 2. reproducible span | does the score change with the preference beyond noise, and is it a gain or a loss elsewhere? |
| 3. stability | does a task favour the same region across seeds and labelled subsets, before and after consensus? |
| 4. task diversity | does a preference per task beat one global preference, at equal supervision? |
| 5. interpolation | do the 16 points beat the three vertices, at equal selection budget? |

**Evaluation:** frozen network, linear probe refitted at each preference; encoders, heads, joined encoders, joined heads, best single representation, with the same choice for the baselines; 1, 5, 10, 25, 100 % of labels, 5 and 10 % strict first. Every label used to fit, choose or tune is counted. Nothing is chosen on test.

## 2. Frozen method

Exp54E: conditioned encoders, PaLoRA with adapter learning rate x1, exclusive routing, conditional contrastive losses, continuous cross-modal conditioning, Gaussian-polynomial kernel variance decomposition on the encoder output weighted by the preference, existing gradient calibration, no removal on the heads. No new architecture, critic, removal objective, noise, PCA, factor labels or sweep. Rank, collapse and leakage stay monitored. Failures are kept.

## 3. Findings that must be kept

- UR-FUNNY: almost no shared content beyond sequence length, almost no reproducible span.
- MOSEI: reproducible span of 1.9 to 3.6 points between vertices with 54E, mostly a loss at the own unique vertex. A nearly noise-free choice of preference does not beat plain SSL.
- The apparent weakness of P on MOSEI came partly from choosing a representation with few labels.
- MOSEI tasks do not compete reliably (Exp59). 54E nearly collapses at R (Exp57, Exp58).
- Trifeature: few-label gain of 54E confirmed on two new seeds (Exp56).

## 4. The STEER V1 consensus rule

Code: `pareto_ssl/multibench/consensus_pick.py`, declared authoritative in the V1 supplementary material.

| question | V1 answer |
|---|---|
| validation scores | one curve per training seed: score at each of the 15 preferences. MOSEI multitask: AUC, 5-fold cross-validation repeated over probe seeds, inside the validation split |
| noise level | eps = mean over preferences of the SD between seeds |
| acceptance | a seed accepts a preference if it loses at most eps against its own best |
| choice | the preference accepted by most seeds |
| ties | best worst rank over seeds, then best mean rank |
| near-optimal preferences | accepted through eps; no other treatment |
| neighbours on the simplex | **not used**: distance between preferences plays no role |
| stability | seeds that accept, worst rank, rank correlation between seeds, same choice when a seed is left out |
| transfer | one preference fixed for all seeds, probe fitted on validation, scored once on test |
| labels | the whole validation split, for the probe and for the choice; not counted as a budget |
| test labels | not used by the rule. The V1 table also prints a per-seed "oracle" row, chosen on validation despite its name |

Two details. `consensus_lambda.py` uses the sample SD instead of the population SD, so its eps is slightly larger; we use the authoritative file. And V1's read-out changed the width of each block with the preference; later V1 controls showed that this read-out carried most of the preference effect. 54E uses fixed widths, so **V1 stability results cannot be assumed for 54E**.

## 5. Reanalysis without training (Exp60)

The 16-point tables already existed for UR-FUNNY and MOSEI: P, A1, 54E and baselines, three seeds, five label budgets.

| criterion, 54E | UR-FUNNY | MOSEI |
|---|---|---|
| 1. performance (100 %: 54E, P, SimCLR) | level: 63.2, 63.2, 62.5 | level with P, below SimCLR: 66.5, 66.5, 67.0 |
| 2. span | about 1 point | 2.9 reproducible, but +0.7 gain and 2.1 loss |
| 3. stability | no | 1 task of 7 accepted by three seeds; 0 of 7 survive leaving a seed out |
| 4. task - global preference | one task | -0.3 |
| 5. simplex - vertices | -0.1 | -0.3 |

One positive sign: happiness prefers the vision side in the three seeds, with 54E and A1, worth 0.7 to 0.9 points. **These two datasets cannot carry the claim, and more seeds there would not change that.** They stay in the paper as documented negative cases. Details: `exp60_simplex_consensus`.

## 6. Candidate datasets

| rank | dataset | what we have | for | against |
|---|---|---|---|---|
| 1 | **MM-IMDb** (poster + plot) | complete on our disk: 25,959 films, official split 15,552 / 2,608 / 7,799 | 23 genres are 23 natural tasks, plus decade and country; size close to MOSEI, so known cost; no speaker shortcut (others, such as year or language, still to check) | shared content between poster and plot is unknown; new loader; old V1 checkpoints not reusable (two-objective preference, unstable) |
| 2 | **Vision & Touch** (robot) | 58,800 frames ready, modality test done | contact is in both modalities (87 vision, 92 touch, 94 both), force mostly in touch (R2 0.42 against 0.79) | only 150 trajectories; one task trivial from touch; little headroom on contact |
| 3 | **Neuroimaging** (sulcal shape + tractography) | 36,937 training subjects, V1 models and scores | clearest disagreement measured: V1 chose tractography for cognition and sulcal shape for isomap in 5 seeds of 5 | each task needs one modality only, and the raw single encoder beat V1 STEER (isomap 0.753 against 0.710, cognition 0.148 against 0.093); isomap describes the sulcal shape itself; 54E must be ported to 3D networks |
| - | MHD | training file only (50,000 image, trajectory, sound) | clean and large | one label (the digit): no task diversity |
| - | MIMIC | nothing on our machines | clinical tasks | access must be requested; not possible today |
| - | AV-MNIST | complete | specialists do specialise (Exp34) | one task |
| - | CH-SIMS | complete | labels per modality | 2,281 clips, dropped earlier by the user |
| - | MOSEI, UR-FUNNY | done | - | negative, part 5 |

MM-IMDb also has colour and face-count labels that we generated from the posters. They would favour the image by construction, so they serve only as controls, never as evidence.

## 7. Proposed plan

**Step A. Screening without SSL, MM-IMDb (this machine).** Frozen public encoders trained on one modality only (DINOv2 for posters, BERT for plots; not CLIP or BLIP2, which are already aligned). Linear probes on image, text and both, one per task. Fit on train, read on validation. **Test is not opened.**

Criteria, fixed now:

| | criterion | threshold (balanced accuracy, validation) |
|---|---|---|
| S1 | both modalities are useful | each at least 5 points above chance on at least 5 tasks |
| S2 | complementary | both - best single at least 1 point, interval above 0, on at least 3 tasks |
| S3 | tasks disagree | at least 2 tasks better with the image and 2 better with the text, by at least 3 points, intervals above 0 |
| S4 | shared content is real | after step B: held-out L_R at least 0.5 below guessing, and above the untrained encoder |
| S5 | headroom | after step B: best representation at least 2 points above the joint model on at least 2 tasks |
| S6 | reproducible | the S3 tasks keep their side with two other training subsets |

S1, S2, S3 and S6 decide step B. Tasks need at least 200 positive films in train and 50 in validation. All tasks are reported, including those that fail.

**Step B. Specialists (Jean Zay, seed 42, in parallel):** shared, image, text, joint P, SimCLR. The Exp53 trainer is unchanged; image patches and word tokens replace the video frames and words. On MOSEI, which has about the same size, such a run takes 7 to 20 minutes. Then the Exp59 task x specialist matrix on validation, S4 and S5.

**Step C. Main experiment, only if S4 and S5 pass (Jean Zay, in parallel):** P, A1, 54E, SimCLR, FactorCL, CoMM x seeds 42, 43, 44 = 18 runs, minus the two already trained in step B. Longest run about 3.5 hours if it costs the same as MOSEI. The Exp60 analysis then runs unchanged and gives the five criteria, tables and figures. Test is opened here, once.

**If step A or B fails:** report it, then apply the same criteria to Vision & Touch. Neuroimaging is a separate decision because of the port to 3D networks.

**In parallel today:** step A, the MM-IMDb loader and the launch scripts. Steps B and C each run in parallel internally, but wait for the previous gate.

**Risk to accept knowingly:** 54E nearly collapses at R on Trifeature and MOSEI, and the method is frozen. If MM-IMDb needs the R region, this may hide the effect. It will be reported, not repaired today.

## 8. Tables and figures for every suitable dataset

Benchmark; score at the 16 preferences; consensus and stability; steering utility; label budgets. Triangles per task and per seed, selected preferences, edge profiles, spans, task against global preference, interpolation gain, label curves.
