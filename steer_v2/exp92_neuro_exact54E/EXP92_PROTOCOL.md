# Exp92 protocol: neuroimaging with the exact Exp54E recipe and the four-head read-out

Requested by the user on 2027-01-02: the neuroimaging model must be Exp54E itself, not Exp54E inside the V1 protocol; fix the training by more adapters, more rank or an equivalent change, without adding anything to the method; evaluate the four heads concatenated, without choosing dimensions and without averaging the shared heads. Written before any training of this experiment.

## Seen before writing
All Exp87 and Exp87b scores, with both read-outs. Under [r1, u1, r2, u2], Exp87 (54E in the V1 protocol) gives prematurity .690, cognition .103, Isomap .718 at the best mean preference. The choices below come from the training curves and from the recipe of the other Exp54E runs, not from these scores.

## Diagnosis
Exp87 had the losses of Exp54E but the training settings of V1:
| | Exp87 (from V1) | Exp54E on the other datasets, used here |
|---|---|---|
| Learning rate | 1e-3, constant | 3e-4, cosine |
| Weight decay | 1e-2 | 1e-4 |
| Batch | 16 | 64 (MM-IMDb 64, TriFeature 128) |
| Adapter scale | folding 0.1-0.2, tractography 0.003-0.03 | 2 |
| Layers with adapters | last stage | all (pilots 1 to 3) |
| Encoder weights | frozen | trained with the adapters (pilot 3) |
| Encoder output given to the heads | raw | divided by its norm |
In the pilot of Exp87 the folding adapters reached 6.7 times the norm of the weights they modify, and the held-out L_R at the centroid rose again after epoch 12 (4.61 to 4.73).
Unchanged: data, augmentation, four losses and routing, conditional negatives, penalty and calibration, 5 preferences per update, heads of 64 values. No standardisation. Dropout and batch statistics in evaluation mode, as in V1. 10 epochs (5,300 to 5,500 updates; TriFeature has 3,600).

## Pilots: seed 41 (never reported as a result), 2,000 UK Biobank subjects kept out
| Name | Adapters | Rank | Encoder weights |
|---|---|---|---|
| last15 | last stage | 15 % | frozen |
| full15 | all layers | 15 % | frozen |
| full30 | all layers | 30 % | frozen |
| base15 | all layers | 15 % | trained: the exact Exp54E |

Choice: the rule of Exp87b. Held-out UK Biobank losses with 128 subjects at the last epoch, mean of the six values loss / chance (L_R at C and R, L_U1 at C and U1, L_U2 at C and U2), lowest wins among the pilots whose L_U1 and L_U2 at C do not rise by more than 0.02 from the epoch before the penalty. No downstream score of a pilot is computed. Reference: Exp87 .556.

## Final runs and evaluation
Chosen variant, seeds 42 to 46, nothing held out. Same three external tasks and probes as Exp87.
- Representation: [r1, u1, r2, u2], 256 values. The V1 read-out is not used for V2.
- Preference: the best mean over the five seeds, with the score on the fifth seed of the preference chosen on the other four next to it. Both on the reported tasks; no independent validation set exists.
- Logic of the preferences, fixed now: Isomap should prefer unique folding over unique tractography, cognition unique tractography over unique folding (score at U1 against U2, per seed). No prediction for prematurity.
- Each head alone at each preference, as an explanation only.
- Comparison with GMC, CoMM, FactorCL, CLIP, V1 and both frozen encoders. All seeds reported, whatever the result.
Limit: several settings change together; the pilots separate layers, rank and trained weights, not learning rate, scale and batch.
