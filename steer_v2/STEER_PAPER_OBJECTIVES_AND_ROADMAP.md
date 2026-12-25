# STEER paper: revised objectives and roadmap

Decision of the project lead, 2026-12-25. This document changes what the paper must show. It does not rewrite any earlier protocol, verdict or report: Exp60, Exp67, Exp68, Exp68B and the first Exp69 verdicts stay as published in this repository.

## Central claim
One pretrained multimodal model gives a family of representations. A preference over three sources (R shared, U1 specific to modality 1, U2 specific to modality 2) is chosen on validation data and gives a representation adapted to the task, without retraining.

**Primary question.** Can we steer the representation, select a preference reproducibly, and obtain better downstream performance than the baselines?

## Three mandatory criteria
1. **Steering exists.** The preference changes downstream performance, reproducibly across seeds and beyond evaluation noise. A gain over the centroid is not required, but we always say whether the span comes from improvement, degradation or both.
2. **The selected preference is reproducible** across independently trained seeds. It can be anywhere on the simplex. Tasks need not differ.
3. **Downstream performance is better than the baselines** at the preference selected on validation data.

A gain over a baseline does not show that preference selection caused the gain. The two statements are always reported separately.

## Reported, no longer mandatory
Gain over the centroid, over one global preference, over the preference of another task; different regions for different tasks; optimum at the expected vertex; disentanglement on real data; improvement at all three vertices; comparison with specialists. Negative results on these points remain in the reports.

## Representation
Z = [r1, u1, r2, u2], the four heads, fixed in advance for all next experiments. This choice followed the exploratory Exp68B, whose test scores were seen. [h1, h2] is an ablation.

## Paper structure
**Part A, TriFeature: mechanism.** Known factors: landscapes, head contents, encoder movement, gradient flow, removal penalty, ablations (A1, 54B, 54E, loss only, conditioning only), label efficiency, specialists. Existing experiments are reused.

**Part B, real data: the three criteria.**

| Dataset | Main benchmark | Highlighted tasks | Experiment |
|---|---|---|---|
| MM-IMDb (poster, plot) | 23-genre multilabel classification, weighted and macro F1 | Animation, Documentary, Music (also Family, Horror) | Exp69 |
| MOSEI (vision, text) | sentiment without neutral samples | Happiness, Sadness, Disgust | Exp69 |
| AV-MNIST (image, audio) | digit classification | – | Exp72 |
| Neuroimaging (cortical folding, tractography) | to be fixed in the plan | – | Exp73, plan only |
| UR-FUNNY, MOSI, MUsTARD | official protocols | – | appendix, no new training |

Highlighted tasks were chosen after exploratory results on the same test sets. They illustrate; they are not independent confirmations. All tasks are in the appendix.

## Order of work
1. Exp69, three criteria on existing models. 2. Exp72, AV-MNIST. 3. Exp73, neuroimaging audit and plan, no launch. 4. Exp70 and Exp71 stay prepared and not launched; they are considered only if A1 or 54E fails a criterion that they could repair.
