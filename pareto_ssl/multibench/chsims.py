"""
CH-SIMS — Chinese multimodal sentiment with SEPARATE unimodal labels.

Source: MMSA release (github.com/thuiar/MMSA), file SIMS/Processed/unaligned_39.pkl,
SHA-256 c9e20c13ec0454d98bb9c1e520e490c75146bfa2dfeeea78d84de047dbdd442f.

Why this dataset: unlike every other benchmark here, each clip carries a label per
modality as well as a multimodal one,

    M = multimodal sentiment     T = text-only     A = audio-only     V = vision-only

annotated independently. That makes the simplex semantics directly testable instead of
inferred: with X1 = text and X2 = vision, a text-dominant label should select a high
lambda_U1, a vision-dominant label a high lambda_U2, and a label predictable from both a
high lambda_R. Whether each label actually behaves that way is an EMPIRICAL question
answered by chsims_gate.py before any of this is trusted -- the mapping is a hypothesis.

Same interface as mosei_multitask.py (dataset class, ssl_loader, probe_loader,
LABEL_NAMES, USABLE_TASKS, FEAT_DIM) so it routes through multitask_registry.

Nothing here is hard-coded from the README: split names, label keys and feature
dimensions are read from the pickle and checked, and a missing key raises immediately.
"""
import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

DATASET_NAME = "chsims"
LABEL_NAMES = ["M", "T", "A", "V"]
# M is the candidate shared task, T and V the candidate modality-unique ones. A is kept in
# the label vector as a CONTROL: audio is not an input modality here, so a task driven by
# audio should be poorly predicted from text+vision. Promote it to USABLE_TASKS only if
# the gate shows it is informative.
USABLE_TASKS = ["M", "T", "V"]
LABEL_KEYS = {"M": "regression_labels", "T": "regression_labels_T",
              "A": "regression_labels_A", "V": "regression_labels_V"}
# Expected MMSA dims (BERT text, OpenFace vision). Verified against the file on load; a
# mismatch raises rather than silently building a mis-sized encoder.
FEAT_DIM = {"vision": 709, "text": 768}
SPLIT_ALIAS = {"valid": "valid", "val": "valid", "train": "train", "test": "test"}
_LEN_KEY = {"vision": "vision_lengths", "audio": "audio_lengths"}

_CACHE = {}
_NORM = {}
# Inputs are scaled before augmentation and training. MMSA's OpenFace vision features are
# NOT normalised: three features (288-290) carry a face-tracking-failure sentinel of
# 1.5e7-2.8e7 on >=1% of frames against normal values ~1e1-1e2, and per-feature spread
# spans 70,000x overall. Raw, they would dominate a Transformer's input projection, and
# the "noise" augmentation (sigma 0.1) would be meaningless at that scale. A plain z-score
# is not enough either: the sentinel inflates those features' std until their real values
# collapse to ~0. So: robust centre/scale (median, IQR/1.349) from TRAIN frames only,
# padding excluded, then clip. Applied identically to every split and to training and
# probing alike, since both go through CHSIMS._mods.
NORM_CLIP = 10.0


def _load(data_path):
    """Pickle loaded once per process -- probes build several loaders per split."""
    if data_path not in _CACHE:
        with open(data_path, "rb") as f:
            _CACHE[data_path] = pickle.load(f)
    return _CACHE[data_path]


def norm_stats(data_path, modality):
    """(median, scale) per feature, from real (unpadded) TRAIN frames. Cached."""
    key = (data_path, modality)
    if key not in _NORM:
        d = _load(data_path)["train"]
        x = np.asarray(d[modality], dtype=np.float64)
        lk = _LEN_KEY.get(modality)
        if lk and lk in d:
            L = np.asarray(d[lk])
            frames = np.concatenate([x[i, :max(int(L[i]), 1)] for i in range(len(x))])
        else:
            frames = x.reshape(-1, x.shape[-1])
        med = np.median(frames, 0)
        q75, q25 = np.percentile(frames, [75, 25], axis=0)
        scale = (q75 - q25) / 1.349
        sd = frames.std(0)
        scale = np.where(scale > 1e-8, scale, np.where(sd > 1e-8, sd, 1.0))
        _NORM[key] = (med.astype(np.float32), scale.astype(np.float32))
    return _NORM[key]


def task_index(task):
    return LABEL_NAMES.index(task)


def check_file(data_path):
    """Validate structure; return {split: n}. Raises with the offending key on failure."""
    raw = _load(data_path)
    for sp in ("train", "valid", "test"):
        if sp not in raw:
            raise KeyError(f"CH-SIMS: split '{sp}' missing; found {list(raw)}")
        d = raw[sp]
        for k in list(LABEL_KEYS.values()) + ["vision", "text"]:
            if k not in d:
                raise KeyError(f"CH-SIMS {sp}: key '{k}' missing; found {sorted(d)}")
        for m, want in FEAT_DIM.items():
            got = np.asarray(d[m]).shape[-1]
            if got != want:
                raise ValueError(f"CH-SIMS {sp}/{m}: feature dim {got}, expected {want}. "
                                 f"Update chsims.FEAT_DIM and benchmark FEAT_DIM together.")
    return {sp: len(raw[sp][LABEL_KEYS["M"]]) for sp in ("train", "valid", "test")}


class CHSIMS(Dataset):
    """Returns (X=[vision, text], y).

    task=None     -> y is the raw 4-vector [M, T, A, V] (continuous, in [-1, 1])
    task="<name>" -> y is a scalar 0/1 for that label, positive = value > 0
                     (zero-included binarisation, the same convention as MOSEI)
    """
    def __init__(self, data_path, split="train", modalities=("vision", "text"),
                 task=None, z_norm=False, ssl=False, augment=None, normalize=True,
                 **_ignored):
        raw = _load(data_path)
        key = SPLIT_ALIAS.get(split, split)
        if key not in raw:
            raise KeyError(f"split '{split}' not in {list(raw.keys())}")
        self.d = raw[key]
        self.modalities = tuple(modalities)
        self.task = task
        self.z_norm = z_norm
        self.ssl = ssl
        self.augment = augment
        self.normalize = normalize
        self._stats = ({m: norm_stats(data_path, m) for m in self.modalities}
                       if normalize else {})
        self.labels = np.stack([np.asarray(self.d[LABEL_KEYS[n]], dtype=np.float32).reshape(-1)
                                for n in LABEL_NAMES], axis=1)

    def __len__(self):
        return len(self.labels)

    def _mods(self, i):
        out = []
        for m in self.modalities:
            x = np.asarray(self.d[m][i], dtype=np.float32)
            # Unaligned data: each modality is on its own time axis, so aligning to text
            # (as mosei_multitask does) would be wrong. Truncate to the recorded length
            # where MMSA provides one; text keeps its fixed token window.
            lk = _LEN_KEY.get(m)
            if lk and lk in self.d:
                n = int(np.asarray(self.d[lk])[i])
                if n > 0:
                    x = x[:n]
            if self.normalize:
                med, sc = self._stats[m]
                x = np.clip((x - med) / sc, -NORM_CLIP, NORM_CLIP).astype(np.float32)
            if self.z_norm:
                x = np.nan_to_num((x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-6))
            out.append(x)
        return out

    def _y(self, i):
        v = self.labels[i]
        if self.task is None:
            return v
        return np.float32(1.0 if v[task_index(self.task)] > 0 else 0.0)

    def __getitem__(self, i):
        X = self._mods(i)
        if self.ssl:
            a1 = self.augment(X) if self.augment else X
            a2 = self.augment(X) if self.augment else X
            return a1, a2
        return X, self._y(i)


DATASET_CLASS = CHSIMS


def _pad(seqs):
    ts = [torch.as_tensor(np.asarray(s), dtype=torch.float32) for s in seqs]
    T = max(t.shape[0] for t in ts)
    out = torch.zeros(len(ts), T, ts[0].shape[-1])
    for i, t in enumerate(ts):
        out[i, :t.shape[0]] = t
    return out


def collate_probe(batch):
    n_mod = len(batch[0][0])
    X = [_pad([b[0][m] for b in batch]) for m in range(n_mod)]
    ys = [b[1] for b in batch]
    y = (torch.as_tensor(np.stack(ys)) if np.asarray(ys[0]).ndim else
         torch.as_tensor(np.asarray(ys, dtype=np.float32)))
    return X, y


def collate_ssl(batch):
    n_mod = len(batch[0][0])
    return ([_pad([b[0][m] for b in batch]) for m in range(n_mod)],
            [_pad([b[1][m] for b in batch]) for m in range(n_mod)])


def _default_augment():
    """Same augmentation MOSEI / MOSI / UR-FUNNY get through CoMM's MultiBenchSSL.

    Without it the two SSL views are IDENTICAL: every within-modality term, including
    PRISM's uniqueness InfoNCE(v_a, v_b), would match a sample against an exact copy of
    itself and train on nothing -- silently, with a perfectly normal-looking loss.
    "drop" (not "multi_drop") picks indices per modality, so unaligned text (39 steps)
    and vision (55) are handled; "noise" is shape-agnostic. Imported lazily because the
    gate script runs without CoMM on the path.
    """
    from dataset.multibench import MultiBenchAugmentations
    return MultiBenchAugmentations(augmentations="drop+noise")


def ssl_loader(data_path, batch_size, num_workers=4, augment="default", **kw):
    if augment == "default":
        augment = _default_augment()
    ds = CHSIMS(data_path, "train", ssl=True, augment=augment, **kw)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                      pin_memory=True, drop_last=True, collate_fn=collate_ssl)


def probe_loader(data_path, split, batch_size, task=None, num_workers=4, **kw):
    ds = CHSIMS(data_path, split, task=task, **kw)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      pin_memory=True, collate_fn=collate_probe)


def summary(data_path):
    sizes = check_file(data_path)
    raw = _load(data_path)
    print(f"{os.path.basename(data_path)}  splits {sizes}")
    for sp in ("train", "valid", "test"):
        ds = CHSIMS(data_path, sp)
        y = ds.labels
        rates = "  ".join(f"{n} pos {100*(y[:, i] > 0).mean():.0f}% zero {100*(y[:, i] == 0).mean():.0f}%"
                          for i, n in enumerate(LABEL_NAMES))
        print(f"  {sp:6s} n={len(y):5d}  {rates}")
    d = raw["train"]
    print("  shapes:", {k: np.asarray(d[k]).shape for k in ("text", "vision", "audio") if k in d})


if __name__ == "__main__":
    import sys
    summary(sys.argv[1])
