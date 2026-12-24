# Exp55: downstream evaluation of frozen models

`extract55.py` saves frozen representations at every preference. `core55.py` is generic: it reads features, `labels.npz` and `tasks.json` (kind: multiclass, multilabel or regression; metric: accuracy, balanced_accuracy, macro_f1, r2, neg_mae). `run55.py` runs the probes in stages. `analyze55.py` selects preferences from validation scores and writes tables and figures.

For a new dataset: write the same `features/<model>/<preference>__<block>.npy`, `audit.json`, `labels.npz` and `tasks.json`. Nothing in `core55.py` or in the selection refers to Trifeature.
