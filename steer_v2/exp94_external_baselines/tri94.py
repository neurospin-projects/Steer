"""Exp94 on TriFeature: DeCUR, FOCALnoTemp and the supervised reference SupCon with the data, encoder, budget and optimiser of the other methods (Exp30: AlexNet 512, 9,600 pairs, 200 epochs of 18 batches of 128, AdamW 3e-4, decay 1e-4, cosine), then the features of Exp55 and the probes of the baselines, core55.py unchanged.
SupCon-R trains both encoders with the shape labels, SupCon-U1 the encoder of modality 1 with the deformation labels, SupCon-U2 that of modality 2 with the texture labels. Labels of the 9,600 training pairs (the probes of every method use 2,400): a supervised reference, not a competitor
    python3 tri94.py --method DeCUR --seed 42 --out <folder>"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler

H = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(H, ".."); sys.path[:0] = [H, os.path.join(V, "exp55_downstream"), os.path.join(V, "exp30_synthetic_comparison"), os.path.join(V, "exp08_steer_preference")]; ap = argparse.ArgumentParser(); ap.add_argument("--method", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--workers", type=int, default=20); ap.add_argument("--n-jobs", type=int, default=22); ap.add_argument("--test-batches", type=int, default=0); ap.add_argument("--stage", default="train,features,probes"); a = ap.parse_args(); sys.argv = sys.argv[:1]
name = f"{a.method}_s{a.seed}"; ck = os.path.join(a.out, "checkpoints", name); root = os.path.join(a.out, "tri", name); os.makedirs(ck, exist_ok=True); os.makedirs(root, exist_ok=True); dev = "cuda"; sup = a.method[7:] if a.method.startswith("SupCon") else None


class Indexed(Dataset):
    def __init__(s, d): s.d = d      # noqa: E704
    def __len__(s): return len(s.d)      # noqa: E704
    def __getitem__(s, i): return s.d[i], i      # noqa: E704


def build():
    from pareto_ssl.networks import AlexNetEncoder, ProjectionHead
    import loss94 as L
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.cuda.manual_seed_all(a.seed); e = [AlexNetEncoder(512) for _ in range(2)]; raw = lambda q, x, k: q.classifier(torch.flatten(q.avgpool(q.features(x)), 1))      # noqa: E731
    if a.method in ("InfMasking", "InfMaskingO"): import inf94 as I; return I.trifeature().to(dev)      # noqa: E701,E702
    return (torch.nn.ModuleDict(dict(e=torch.nn.ModuleList(e), p=torch.nn.ModuleList([ProjectionHead(512, 256) for _ in range(2)]))) if sup else L.Net(a.method, e, 512, raw)).to(dev)


def train():
    import loss94 as L
    import train_v1_method as T
    if os.path.exists(os.path.join(ck, "DONE")): return      # noqa: E701
    d = T.ExpandedTrain(T.C.DATA, T.XD); net = build(); y = None if sup is None else torch.as_tensor(np.unique([r[sup] for r in d.records], return_inverse=True)[1], device=dev); K = {None: (0, 1), "R": (0, 1), "U1": (0,), "U2": (1,)}[sup]; P = [p for p in net.parameters()] if sup is None else [p for k in K for q in ("e", "p") for p in net[q][k].parameters()]; print(name, "trained parameters", sum(p.numel() for p in P), "pairs", len(d), flush=True)
    off = a.method == "InfMaskingO"; a.epochs = 100 if off and a.epochs == 200 else a.epochs; bs, ns = (64, len(d)) if off else (128, 2400)      # O: batch, number of passes and constant learning rate of the released script
    opt = torch.optim.AdamW(P, lr=3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.) if off else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs); dl = DataLoader(Indexed(d), batch_size=bs, sampler=RandomSampler(d, replacement=False, num_samples=ns), num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=True); net.train(); log, t0 = [], time.time()
    for ep in range(a.epochs):
        o = []
        for it, (v, i) in enumerate(dl):
            if a.test_batches and it == a.test_batches: break      # noqa: E701
            x = [torch.cat([v[k][0], v[k][1]]).to(dev, non_blocking=True) for k in (0, 1)]; l_ = net.loss([v[k][0].to(dev, non_blocking=True) for k in (0, 1)], [v[k][1].to(dev, non_blocking=True) for k in (0, 1)], ep, a.epochs) if a.method[:3] == "Inf" else net.loss(x) if sup is None else sum(L.supcon(net["p"][k](net["e"][k](x[k])), y[i.to(dev)].repeat(2)) for k in K) / len(K); opt.zero_grad(); l_.backward(); opt.step(); o.append(float(l_.detach()))
        sch.step(); log.append(float(np.mean(o))); assert np.isfinite(log[-1])
        if (ep + 1) % 20 == 0 or ep == 0: print(f"epoch {ep + 1}/{a.epochs} loss {log[-1]:.3f} {(time.time() - t0) / 60:.1f} min", flush=True)      # noqa: E701
    torch.save(net.state_dict(), os.path.join(ck, "net.pth")); json.dump(dict(method=a.method, seed=a.seed, epochs=a.epochs, updates=a.epochs * len(dl), batch=bs, lr=3e-4, pairs=len(d), labels_used=0 if sup is None else len(d), minutes=(time.time() - t0) / 60, trained=sum(p.numel() for p in P), memory_gb=torch.cuda.max_memory_allocated() / 1e9, loss=log), open(os.path.join(ck, "manifest.json"), "w")); open(os.path.join(ck, "DONE"), "w").close()


def features():
    import extract55 as X
    fd = os.path.join(root, "features", name)
    if os.path.exists(os.path.join(fd, "audit.json")): return      # noqa: E701
    os.makedirs(fd, exist_ok=True); net = build(); net.load_state_dict(torch.load(os.path.join(ck, "net.pth"), map_location=dev, weights_only=True)); net.eval(); sp = X.rows(); np.savez(os.path.join(root, "labels.npz"), **{f"{t}|{s}": np.array([r[f] for r in rr]) for t, f in zip(X.TASKS, ("R", "U1", "U2")) for s, rr in sp.items()}); json.dump(X.TASKS, open(os.path.join(root, "tasks.json"), "w"))
    flat = [r for s in X.SPLITS for r in sp[s]]; I = [torch.cat(list(DataLoader(X.W.Imgs(X.W.DATA, flat, f"M{k}_path"), batch_size=250, num_workers=8))) for k in (1, 2)]; R = {}
    with torch.no_grad():
        for i in range(0, len(I[0]), 250):
            x = [q[i:i + 250].to(dev) for q in I]
            if sup is None: q = net.represent(x)      # noqa: E701
            else: h = [net["e"][k](x[k]) for k in (0, 1)]; q = dict(h1=h[0], h2=h[1]); q = {k: q[k] for k in {"R": ("h1", "h2"), "U1": ("h1",), "U2": ("h2",)}[sup]}      # noqa: E701,E702
            [R.setdefault(k, []).append(v.float().cpu()) for k, v in q.items()]
    R = {k: torch.cat(v).numpy() for k, v in R.items()}; assert all(np.isfinite(v).all() for v in R.values()); [np.save(os.path.join(fd, f"C__{k}.npy"), v) for k, v in R.items()]; json.dump(dict(name=name, seed=a.seed, conditional=False, preferences=dict(C=X.C), split_edges=np.cumsum([0] + [len(sp[s]) for s in X.SPLITS]).tolist(), blocks=sorted(R), dims={k: v.shape[1] for k, v in R.items()}), open(os.path.join(fd, "audit.json"), "w"))
    print(name, "features", {k: v.shape for k, v in R.items()}, flush=True)


PARTS = dict(EH=("h1", "h2", "cat"), common=("c1", "c2"), unique=("x1", "x2"), c1=("c1",), c2=("c2",), x1=("x1",), x2=("x2",), p=("p",), alone=("m1", "m2"))


def one(j):
    import core55 as K
    K.REPS.update(PARTS); return K.cell(root, name, spec=json.load(open(os.path.join(root, "tasks.json")))[j["task"]], **j)


def probes():
    """full labels: every block; 5, 10, 25 %: encoders and projections, choice inside the labelled images (five subsets), as for the other baselines"""
    import core55 as K
    from joblib import Parallel, delayed
    K.REPS.update(PARTS); B = set(json.load(open(os.path.join(root, "features", name, "audit.json")))["blocks"]); T = list(json.load(open(os.path.join(root, "tasks.json")))); have = [r for r, b in K.REPS.items() if set(b) <= B]; od = os.path.join(root, "cells"); os.makedirs(od, exist_ok=True)
    for g, J in (("full", [dict(pref="C", rep=r, task=t) for r in have for t in T]), ("cvlow", [dict(pref="C", rep=r, task=t, frac=f, sub=s, cv=True) for f in (.25, .1, .05) for s in range(5) for r in have if r in ("enc", "cat", "EH", "p", "alone") or sup and r in ("h1", "h2") for t in T])):
        fp = os.path.join(od, f"{g}_{name}.npz"); t0 = time.time()
        if os.path.exists(fp): continue      # noqa: E701
        R = [r for q in Parallel(a.n_jobs)(delayed(one)(j) for j in J) for r in q]; np.savez_compressed(fp + ".tmp.npz", rows=json.dumps([r[0] for r in R]), pred=np.stack([r[1] for r in R])); os.replace(fp + ".tmp.npz", fp); print(name, g, len(J), f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    [dict(train=train, features=features, probes=probes)[s]() for s in a.stage.split(",")]
