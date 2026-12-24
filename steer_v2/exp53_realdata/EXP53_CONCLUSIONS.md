# EXP53 conclusions: what the repaired pipeline can learn, before any steering

UR-FUNNY and MOSEI multitask, **one seed (42)**. Everything below is measured except what is marked as a hypothesis or as planned.

| question | answer |
|---|---|
| Is the length shortcut gone? | from the matching, yes, but only with equal-length batches; masks alone are not enough |
| Is there shared content between modalities? | UR-FUNNY: almost none (5 % against 3 %). MOSEI: yes, mostly the speaker or topic, hardly the moment |
| Does L_R generalise? | no: hardly: held-out loss at most 0.08 below guessing on UR-FUNNY, above guessing on MOSEI (overfitting) |
| Do L_U1 and L_U2 generalise? | yes, held-out losses fall far below those of an untrained encoder |
| Do the objectives compete? | **hardly**: with identical refitted heads the joint model is within 0.01 (UR-FUNNY) and 0.07 (MOSEI) of the specialists; gradient cosines near 0 |
| Downstream | text carries nearly everything; `text` beats raw features by 1.5 to 2 points with few labels, not with all |

## Is there something to steer?

**On these two datasets, with this encoder and these losses, very little.** Steering needs (a) a shared and a unique content that differ, (b) a cost in having both, (c) tasks that prefer one of them. Here (a) is weak because the shared content is weak, (b) is not observed, and (c) is limited because all tasks prefer text.

This is a property of the data and the objectives as trained here. It does not say that STEER fails when the three conditions hold: they hold by construction on Trifeature.

**Hypothesis, not tested:** the small sets (59 and 126 updates per epoch) and the per-moment pairs make L_R memorise pairs. More data, stronger features or video-level pairs could change (a).

## Limits
- MOSEI failed the prespecified reference rule. Its specialists were trained by decision of the user on a reference whose neighbours are often (43 % in vision) from the same video.
- UR-FUNNY has no talk identifier in the released file and some texts are identical across splits: its intervals may be too narrow.
- One seed. No STEER model in this experiment.

[Audit](EXP53_IMPLEMENTATION_AUDIT.md), [loader](EXP53_LOADER_VALIDATION.md), [protocol](EXP53_PROTOCOL.md), [shortcut](EXP53_SHORTCUT_DIAGNOSTICS.md), [specialists](EXP53_SPECIALISTS_REPORT.md), [downstream](EXP53_DOWNSTREAM_RESULTS.md).
