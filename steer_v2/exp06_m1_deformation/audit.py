"""Leak and construction audit of an exp06 dataset (and, for reference, the original).

    counts        images, distinct images, realizations per (R, U1) per split, class balance
    exact dups    identical M1 bytes within and across train / val / test / held-out
    near dups     centroid-aligned silhouette IoU of every val/test/held-out image with its
                  nearest TRAIN image; near-duplicate := IoU >= 0.97 (same silhouette up to
                  anti-aliasing). The original dataset is scored the same way as a reference.
    params        uniqueness of (id) seeds and of the full deformation-parameter vectors
    independence  label MI (bits) R-U1, U1-U2, R-U2 and chi2 p-values; full R x U1 coverage
    M2            byte-identity with tri15_u2C (M2 carries no U1: it is generated from (R, U2, id))

    python steer_v2/exp06_m1_deformation/audit.py --data <ds> --tag A
"""
import argparse
import collections
import hashlib
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import shift as nd_shift
from scipy.stats import chi2_contingency
from sklearn.metrics import mutual_info_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
from lib.paths import out_dir   # noqa: E402

NEAR = 0.97


def load_masks(data, recs, size=64):
    ims, shas = [], []
    for r in recs:
        im = np.array(Image.open(os.path.join(data, r["M1_path"])).convert("L"))
        shas.append(hashlib.sha1(im.tobytes()).hexdigest())
        m = np.array(Image.fromarray(im).resize((size, size), Image.BILINEAR)) < 128
        yy, xx = np.nonzero(m)
        m = nd_shift(m.astype(np.float32), (size / 2 - yy.mean(), size / 2 - xx.mean()), order=0) > 0.5
        ims.append(m.ravel())
    return np.array(ims), shas


def nn_iou(Q, B, dev):
    q = torch.tensor(Q, dtype=torch.float32, device=dev)
    b = torch.tensor(B, dtype=torch.float32, device=dev)
    inter = q @ b.T
    union = q.sum(1, keepdim=True) + b.sum(1)[None] - inter
    iou = inter / union
    v, i = iou.max(1)
    return v.cpu().numpy(), i.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--m2-ref", default=None, help="tri15_u2C dir to check M2 byte identity")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    recs = json.load(open(os.path.join(a.data, "metadata.json")))
    hp = os.path.join(a.data, "metadata_heldout.json")
    held = json.load(open(hp)) if os.path.exists(hp) else []
    split = {"train": recs[:2400], "val": recs[2400:2600], "test": recs[2600:2800], "heldout": held}
    rep = {"tag": a.tag, "n_images": len(recs) + len(held)}
    M, S = {}, {}
    for k, rr in split.items():
        if rr:
            M[k], S[k] = load_masks(a.data, rr)
    allsha = sum(S.values(), [])
    rep["n_distinct_images"] = len(set(allsha))
    rep["exact_duplicate_pairs_within_train"] = len(S["train"]) - len(set(S["train"]))
    tr = set(S["train"])
    for k in S:
        if k != "train":
            rep[f"exact_{k}_in_train"] = int(sum(s in tr for s in S[k]))
    cells = collections.Counter((r["R"], r["U1"]) for r in split["train"])
    rep["train_realizations_per_(R,U1)"] = {"cells": len(cells), "min": min(cells.values()),
                                            "median": float(np.median(list(cells.values()))), "max": max(cells.values())}
    for k in ("val", "test", "heldout"):
        c = collections.Counter((r["R"], r["U1"]) for r in split[k])
        if c:
            rep[f"{k}_cells_covered"] = len(c)
    for k, rr in split.items():
        if rr:
            rep[f"class_balance_{k}"] = {f: dict(sorted(collections.Counter(r[f] for r in rr).items())) for f in ("R", "U1")}
    for k in ("val", "test", "heldout"):
        if k in M:
            v, i = nn_iou(M[k], M["train"], dev)
            same = np.array([split[k][j]["R"] == split["train"][i[j]]["R"] and split[k][j]["U1"] == split["train"][i[j]]["U1"]
                             for j in range(len(v))])
            rep[f"nn_iou_{k}_to_train"] = {"p50": float(np.median(v)), "p95": float(np.quantile(v, 0.95)),
                                           "max": float(v.max()), f"near_dup_rate(iou>={NEAR})": float((v >= NEAR).mean()),
                                           "nn_has_same_(R,U1)": float(same.mean())}
    pp = os.path.join(a.data, "deform_params.jsonl")
    if os.path.exists(pp):
        P = [json.loads(l) for l in open(pp)]
        keys = sorted({k for p in P for k in p if k not in ("id", "sha", "R", "U1", "tries")})
        vec = {tuple(round(p.get(k, np.nan), 9) for k in keys) for p in P}
        rep["param_vectors_distinct"] = f"{len(vec)} / {len(P)}"
        rep["ids_distinct"] = len({p["id"] for p in P}) == len(P)
        rep["mean_retries"] = float(np.mean([p["tries"] for p in P]))
        rep["frac_shrunk_to_fit"] = float(np.mean([p["shrink"] < 1 for p in P]))
    lab = {f: [r[f] for r in recs] for f in ("R", "U1", "U2")}
    for x, y in (("R", "U1"), ("U1", "U2"), ("R", "U2")):
        ct = np.zeros((max(lab[x]) + 1, max(lab[y]) + 1))
        np.add.at(ct, (lab[x], lab[y]), 1)
        rep[f"MI_bits_{x}_{y}"] = float(mutual_info_score(lab[x], lab[y]) / np.log(2))
        rep[f"chi2_p_{x}_{y}"] = float(chi2_contingency(ct)[1])
    rep["all_RxU1_cells_in_train"] = len(cells) == 150
    if a.m2_ref:
        same = sum(open(os.path.join(a.data, r["M2_path"]), "rb").read() == open(os.path.join(a.m2_ref, r["M2_path"]), "rb").read()
                   for r in recs)
        rep["M2_byte_identical_to_tri15_u2C"] = f"{same} / {len(recs)}"
    out = out_dir("exp06", "audit") / a.tag
    out.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out / "audit.json", "w"), indent=2)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
