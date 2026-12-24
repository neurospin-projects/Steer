# EXP53 implementation audit: how CoMM, FactorCL, MultiBench and our earlier runs handle UR-FUNNY and MOSEI

Code read at: CoMM `f1fc87f`, FactorCL `0f9f740`, MultiBench `49f9be2`. "Executed" marks what was run, not only read.

## Main findings

1. **None of the three repositories masks padding.** All pad with zeros and let the transformer attend to the padded positions. The length shortcut is therefore open in the published pipelines too, as it was in ours.
2. **CoMM draws the dropped frames separately for each modality; our earlier code drew one set for both.** Executed on 4,000 pairs: with CoMM's own `drop+noise`, both modalities lose the same positions in 0 % of the views. Our earlier `Augment._drop` used the same positions for both, a second shortcut that CoMM does not have.
3. **Our earlier MOSEI runs had no augmentation at all.** The two views were identical, so the unique losses were trivial.
4. **CoMM's published configuration has no MOSEI entry.** It covers MOSI, UR-FUNNY, sarcasm, MIMIC and Vision&Touch. FactorCL's notebook also uses MOSI. MOSI has 20 vision features, MOSEI has 35: they are different datasets, and results on one are not references for the other.

## Side by side

| | CoMM | FactorCL | our earlier runs |
|---|---|---|---|
| Files | `dataset/multibench.py`, `models/transformer.py`, `models/mmfusion.py`, `configs/train_multibench.yaml` | `multibench_model.py`, `Multibench/multibench_example.ipynb` | `pareto_ssl/multibench/affect_data.py`, `mosei_multitask.py`, `networks.py` |
| Alignment | cut both modalities at the first non-zero text frame, so both have the same length | same (MultiBench `_process_1`) | same |
| Padding | zeros at the end, to the longest sequence of the batch | same | same |
| Attention mask | none; `pad_value` is stored but not used | none | none |
| Pooling | all tokens go to a fusion transformer with a class token | last position | last position |
| Position code | off in the configuration | none | none |
| Augmentation | drop 0 to 80 % of frames (set to zero), noise SD 0.1; each applied with probability 0.5, one decision for all modalities | one of: permute, noise 0.1, drop 20 %, none; drawn per modality | UR-FUNNY: CoMM's, but shared positions. MOSEI: none |
| Views | two augmented views | the original batch and one augmented view | two views |
| Negatives | rest of the batch, both views | rest of the batch | rest of the batch |
| Batch, sampling | 64, shuffled, last batch kept | 32 (MOSI), 128 (UR-FUNNY) | 128, shuffled |
| Optimiser | AdamW 1e-3, weight decay 1e-2, 100 epochs | Adam 1e-4, 100 epochs on UR-FUNNY | AdamW 3e-4, weight decay 1e-4, 100 / 200 epochs |
| Evaluation | linear probe | logistic regression, trained on train, scored on test | logistic regression |

Same split files and the same rule for dropping samples without text in all cases. Official splits are unchanged here.

## Smaller discrepancies

- CoMM `get_class` compares `self.dataset` with `"humor"` after that attribute has been overwritten by the data. The labels come out nested; the effect is harmless.
- CoMM sets dropped frames to zero. On UR-FUNNY 74 % of the vision frames are already zero, so a dropped frame looks like a frame without a face.
- The noise SD of 0.1 is large for UR-FUNNY vision: the median SD of a feature is 0.002, and 168 of 371 features never vary.
- In CoMM's fusion module, attention masks are not passed on when several modality masks are evaluated together.

## What this audit does not show

It does not measure how much the published numbers depend on length: their models were not retrained with their code. It shows that nothing in the code prevents it.
