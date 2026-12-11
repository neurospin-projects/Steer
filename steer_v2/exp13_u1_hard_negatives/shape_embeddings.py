"""Exp13: label-free shape embeddings of the TRAINING M1 images, used to weight U1 negatives (no labels, no held-out).

Source: the frozen M1 encoder of the Exp07 cross-modal CLIP model of the same seed (ssl_train.py --arm clip: one InfoNCE
between paired M1 / M2 views, no labels). R is the only factor M1 and M2 share, so this is a shared-shape
representation learned without supervision. Embedding = L2-normalised encoder output of the 2400 training records
(metadata.json[:N_TRAIN], evaluation transform), saved per seed as assets/clip_m1_train_s<seed>.npy (float16, row =
record id) with a manifest (checkpoint path, SHA-256 of enc_m1.pth). Validation, test and held-out images are never
encoded. Generator labels are used afterwards only for the diagnostic printed at the end (not for any choice).

    python3 steer_v2/exp13_u1_hard_negatives/shape_embeddings.py --ckpts icml_outputs/checkpoints
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark")]
from common import DATA                                   # noqa: E402
from probe_encoders import feats                          # noqa: E402
from pareto_ssl.networks import AlexNetEncoder            # noqa: E402
from pareto_ssl.datasets import N_TRAIN                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    recs = json.load(open(os.path.join(DATA, "metadata.json")))[:N_TRAIN]
    assert [r["id"] for r in recs] == list(range(N_TRAIN))
    man = {}
    for s in a.seeds:
        p = os.path.join(a.ckpts, f"exp07_clip_s{s}", "enc_m1.pth")
        enc = AlexNetEncoder(512)
        enc.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        E = feats(enc.to(a.device), DATA, recs, "M1_path", a.device)
        E = E / np.linalg.norm(E, axis=1, keepdims=True)
        np.save(os.path.join(HERE, "assets", f"clip_m1_train_s{s}.npy"), E.astype(np.float16))
        man[s] = dict(checkpoint=os.path.relpath(p), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(), n=len(E))
        # diagnostic only (after the fact): how shape-aligned is the similarity the loss will use?
        R = np.array([r["R"] for r in recs]); U = np.array([r["U1"] for r in recs])
        S = E @ E.T; iu = np.triu_indices(len(E), 1); s_ = S[iu]
        sr, su = (R[:, None] == R[None])[iu], (U[:, None] == U[None])[iu]
        w = np.exp(s_ / 0.1)
        print(f"s{s}: cos same-R {s_[sr].mean():.3f} vs diff-R {s_[~sr].mean():.3f}; same-U1 (diff R) {s_[su & ~sr].mean():.3f} vs neither {s_[~su & ~sr].mean():.3f}; "
              f"share of exp(cos/0.1) weight on same-R pairs {w[sr].sum() / w.sum():.3f} (uniform {sr.mean():.3f}), on same-U1 {w[su].sum() / w.sum():.3f} (uniform {su.mean():.3f})")
    json.dump(man, open(os.path.join(HERE, "assets", "manifest.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
