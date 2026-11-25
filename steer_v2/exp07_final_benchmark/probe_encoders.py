"""Exp07 Phases 3 and 5: linear probes on FROZEN encoder features, one protocol for every model.

Representation: the AlexNetEncoder output (pareto_ssl/networks.py, 512-d, L2-normalised),
i.e. the encoder, never a projection head or a read-out. Images go through datasets._EVAL
(Resize 224, ToTensor, ImageNet normalisation), as in every V1 probe.

    rep m1   enc_m1(M1)        tasks R, U1  (+ U2: negative control, must be chance)
    rep m2   enc_m2(M2)        tasks R, U2  (+ U1: negative control, must be chance)
    rep cat  [enc_m1(M1), enc_m2(M2)] of the SAME record (1024-d): R, U1, U2 (fused)

Probe = StandardScaler + LogisticRegression (Cs 1e-2, 0.1, 1, 10, as benchmark._probe).
C is chosen on the VALIDATION split (200 records) and the classifier is fit on train;
test numbers are never used for any choice. Reported on the 3000-record held-out set
(every (R,U1,U2) twice) and, for reference, on the 200-record protocol test split.
    k=1   one example per class from train, matched draws 42..51 (benchmark._kshot_subsample)
    k=0   full supervision on the 2400 training records (+ held-out confusion matrix)
Negative controls also get a label-permutation baseline (train labels shuffled).

    python steer_v2/exp07_final_benchmark/probe_encoders.py --model random --seeds 42,43,44,45,46
    python steer_v2/exp07_final_benchmark/probe_encoders.py --model ckpt --ckpt <dir> --tag simclr_s42
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
sys.path.insert(0, V1_ROOT)
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
from pareto_ssl.networks import AlexNetEncoder            # noqa: E402
from pareto_ssl.datasets import _EVAL, N_TRAIN, N_TEST    # noqa: E402
from pareto_ssl.benchmark import _kshot_subsample         # noqa: E402
from lib.paths import out_dir                             # noqa: E402

CS = (1e-2, 0.1, 1.0, 10.0)
TASKS = [("m1", "R"), ("m1", "U1"), ("m2", "R"), ("m2", "U2"),
         ("cat", "R"), ("cat", "U1"), ("cat", "U2"),
         ("m1", "U2"), ("m2", "U1")]                       # last two: negative controls
NEG = {("m1", "U2"), ("m2", "U1")}
DRAWS = list(range(42, 52))


class Imgs(Dataset):
    def __init__(self, data, recs, key):
        self.p = [os.path.join(data, r[key]) for r in recs]

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return _EVAL(Image.open(self.p[i]).convert("RGB"))


@torch.no_grad()
def feats(enc, data, recs, key, device):
    enc.eval()
    return np.concatenate([enc(x.to(device)).cpu().numpy()
                           for x in DataLoader(Imgs(data, recs, key), batch_size=250, num_workers=8)])


def probe(Xtr, ytr, Xva, yva, tests, k, draw=None, n_cls=None):
    if k:
        Xtr, ytr = _kshot_subsample(Xtr, ytr, k, seed=draw)
    sc = StandardScaler().fit(Xtr)
    best = None
    for C in CS:
        clf = LogisticRegression(C=C, max_iter=1000, random_state=42).fit(sc.transform(Xtr), ytr)
        v = clf.score(sc.transform(Xva), yva)
        if best is None or v > best[0]:
            best = (v, C, clf)
    out = {"C": best[1], "val": float(best[0])}
    for name, (X, y) in tests.items():
        p = best[2].predict(sc.transform(X))
        out[name] = float((p == y).mean())
        if not k and name == "heldout":
            cm = np.zeros((n_cls, n_cls), int)
            np.add.at(cm, (y, p), 1)
            out["confusion"] = cm.tolist()
    return out


def encoders(a, seed):
    if a.model == "random":
        torch.manual_seed(seed)                       # same init order as exp01: enc_m1 then enc_m2
        e1, e2 = AlexNetEncoder(512), AlexNetEncoder(512)
    else:
        e1, e2 = AlexNetEncoder(512), AlexNetEncoder(512)
        e1.load_state_dict(torch.load(os.path.join(a.ckpt, "enc_m1.pth"), map_location="cpu"))
        e2.load_state_dict(torch.load(os.path.join(a.ckpt, "enc_m2.pth"), map_location="cpu"))
    return e1.to(a.device), e2.to(a.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=["random", "ckpt"], required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tag", default="random_alexnet")
    ap.add_argument("--seeds", default="42", help="random: init seeds; ckpt: recorded only")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    recs = json.load(open(os.path.join(a.data, "metadata.json")))
    held = json.load(open(os.path.join(a.data, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST],
             "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in ("R", "U1", "U2")} for s, rr in split.items()}
    out = out_dir("exp07", "probes") / a.tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        t0 = time.time()
        e1, e2 = encoders(a, seed)
        F = {s: {"m1": feats(e1, a.data, rr, "M1_path", a.device), "m2": feats(e2, a.data, rr, "M2_path", a.device)}
             for s, rr in split.items()}
        for s in F:
            F[s]["cat"] = np.concatenate([F[s]["m1"], F[s]["m2"]], 1)
        for rep, f in TASKS:
            n_cls = 15 if f == "R" else 10
            tests = {s: (F[s][rep], lab[s][f]) for s in ("test", "heldout")}
            args = (F["train"][rep], lab["train"][f], F["val"][rep], lab["val"][f], tests)
            base = dict(tag=a.tag, seed=seed, rep=rep, factor=f, chance=1 / n_cls, dim=F["train"][rep].shape[1],
                        control=(rep, f) in NEG)
            for d in DRAWS:
                rows.append(dict(base, k=1, draw=d, **probe(*args, k=1, draw=d)))
            rows.append(dict(base, k=0, draw=None, **probe(*args, k=0, n_cls=n_cls)))
            if (rep, f) in NEG:
                yp = np.random.default_rng(seed).permutation(lab["train"][f])
                rows.append(dict(base, k=0, draw=None, permuted=True,
                                 **probe(F["train"][rep], yp, F["val"][rep], lab["val"][f], tests, k=0, n_cls=n_cls)))
            k1 = [r["heldout"] for r in rows if r["seed"] == seed and r["rep"] == rep and r["factor"] == f and r["k"] == 1]
            full = [r["heldout"] for r in rows if r["seed"] == seed and r["rep"] == rep and r["factor"] == f
                    and r["k"] == 0 and not r.get("permuted")][0]
            print(f"{a.tag} s{seed} {rep:3s} {f:2s}  1-shot {np.mean(k1)*100:5.1f} +- {np.std(k1)*100:4.1f}   full {full*100:5.1f}"
                  f"   chance {100/n_cls:.1f}", flush=True)
        print(f"seed {seed}: {time.time() - t0:.0f}s", flush=True)
        json.dump(rows, open(out / "probes.json", "w"))
    print("->", out)


if __name__ == "__main__":
    main()
