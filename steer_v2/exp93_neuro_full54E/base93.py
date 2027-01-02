"""Exp93: external methods with the same pretrained encoders (all weights trained, same starting tensors as P), training subjects, augmentations, batch, epochs and optimiser as STEER (AdamW 3e-4, decay 1e-4, cosine, no clipping); only the objective and its own modules differ. No method had its settings tuned.
CLIP      symmetric InfoNCE between the two modalities, both views, temperature 0.1 (L_R of STEER alone).            representation: r1, r2
SimCLR    NT-Xent inside each modality (L_U1 + L_U2 without conditioning).                                            representation: u1, u2
GMC       each modality against the joint embedding, temperature 0.1; normalised linear maps to 256, as in V1.         representation: joint, 256
CoMM      released fusion block (1 layer, 8 heads, width 512, class token) and projector (512-512-256); one token per modality; loss of Exp58.   representation: fusion output, 512
FactorCL  FactorCL-SSL: six objectives, concatenation critics (hidden 512), unnormalised projections of 128, one critic step per update. Two augmented views instead of clean + augmented.   representation: ten projections, 1280
Every method also gives h1, h2.    python3 base93.py --method GMC --seed 42 --split <json> --out <folder>      an interrupted run continues after its last complete epoch"""
import argparse
import importlib
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import net93 as X
from paired_dataset import PairedSkeletonDataset, paired_subjects
from pareto_ssl.factorcl import CLUBInfoNCECritic, InfoNCECritic      # noqa: E402
from pareto_ssl.losses import gmc_loss                                # noqa: E402

N, O, C = X.N, X.O, X.C; LR, WD = 3e-4, 1e-4; METHODS = ("CLIP", "SimCLR", "GMC", "CoMM", "FactorCL"); bare = lambda s: str(s).replace("sub-", ""); LAYERS = ("x1x2", "club", "self", "cond", "club_cond")      # noqa: E731
unit = lambda z: F.normalize(z, dim=-1)      # noqa: E731


def comm_dir():
    import pareto_ssl
    for p in (os.environ.get("COMM_CODE"), os.path.join(os.path.dirname(os.path.abspath(pareto_ssl.__file__)), "..", "CoMM")):
        if p and os.path.isdir(os.path.join(p, "models")): return os.path.abspath(p)      # noqa: E701
    raise FileNotFoundError("released CoMM code")


class Base(nn.Module):
    def __init__(s, method, seed, dev):
        super().__init__(); s.method = method; m = X.build("cpu", 4, seed, True); s.e1, s.e2 = m["enc_m1"], m["enc_m2"]; d = [dict(X.layers(e))["Linear"].base.out_features for e in (s.e1, s.e2)]; s.d = d
        if method in ("CLIP", "SimCLR"): f = "r" if method == "CLIP" else "u"; s.p = nn.ModuleList([m[f"proj_{f}{k}"] for k in (1, 2)])      # noqa: E701,E702
        elif method == "GMC": s.p = nn.ModuleList([nn.Linear(q, 256) for q in d]); s.joint = nn.Linear(512, 256)      # noqa: E701,E702
        elif method == "CoMM":
            pk = types.ModuleType("models"); pk.__path__ = [os.path.join(comm_dir(), "models")]; sys.modules["models"] = pk; s.p = nn.ModuleList([nn.Linear(q, 512) for q in d]); s.fusion = importlib.import_module("models.mmfusion").FusionTransformer(512, 8, 1, "concat", "cls", False, 0., batch_first=True)
            s.head = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 256))
        else:
            c = lambda K, n: K(n, n, 512, 1, "relu"); s.lin = nn.ModuleDict({k: nn.ModuleList([nn.Sequential(nn.Linear(q, q), nn.ReLU(), nn.Linear(q, 128)) for q in d]) for k in LAYERS}); s.nce = nn.ModuleDict(dict(x1x2=c(InfoNCECritic, 128), self1=c(InfoNCECritic, 128), self2=c(InfoNCECritic, 128), cond=c(InfoNCECritic, 256))); s.club = nn.ModuleDict(dict(club=c(CLUBInfoNCECritic, 128), club_cond=c(CLUBInfoNCECritic, 256)))      # noqa: E731
        s.to(dev); [e.to(memory_format=torch.channels_last_3d) for e in (s.e1, s.e2)]

    def train(s, mode=True): super().train(mode); s.e1.eval(); s.e2.eval(); return s                  # batch normalisation of the encoders: pretrained statistics, as in STEER      # noqa: E702,E704
    def raw(s, x): return [X.raw({f"enc_m{k}": e, "plain": True}, k, x[k], [C])[0] for k, e in ((1, s.e1), (2, s.e2))]      # noqa: E704
    def fuse(s, q): t = [p(v)[:, None] for p, v in zip(s.p, q)]; return [s.fusion([t[i] for i in ix]) for ix in ((0,), (1,), (0, 1))]      # noqa: E702,E704

    def embed(s, x):
        q = s.raw(x); h = [unit(v) for v in q]; o = dict(h1=h[0], h2=h[1])
        if s.method in ("CLIP", "SimCLR"): o["cat"] = torch.cat([p(v) for p, v in zip(s.p, h)], 1)      # noqa: E701
        elif s.method == "GMC": o["cat"] = unit(s.joint(torch.cat([unit(p(v)) for p, v in zip(s.p, h)], 1)))      # noqa: E701
        elif s.method == "CoMM": o["cat"] = s.fuse(q)[2]      # noqa: E701
        else: o["cat"] = torch.cat([s.lin[k][i](q[i]) for i in (0, 1) for k in LAYERS], 1)      # noqa: E701
        return o

    def loss(s, x):
        """x[k]: (2 B, ...), the two views one after the other. -> loss, loss of the two CLUB critics or None"""
        q = s.raw(x); B = len(q[0]) // 2; h = [unit(v) for v in q]; view = lambda z: [[v[:B] for v in z], [v[B:] for v in z]]      # noqa: E731
        if s.method == "CLIP": a, b = (p(v) for p, v in zip(s.p, h)); return (O.l_r(a[None, :B], b[None, :B])[0] + O.l_r(a[None, B:], b[None, B:])[0]) / 2, None      # noqa: E701,E702
        if s.method == "SimCLR": return sum(O.l_u(p(v)[None], None)[0] for p, v in zip(s.p, h)) / 2, None      # noqa: E701
        if s.method == "GMC":
            z = [unit(p(v)) for p, v in zip(s.p, h)]; j = unit(s.joint(torch.cat(z, 1))); return sum(gmc_loss([z[0][w], z[1][w]], j[w], 0.1) for w in (slice(0, B), slice(B, None))) / 2, None
        if s.method == "CoMM":
            z = [[unit(s.head(t)) for t in s.fuse(w)] for w in view(q)]; return sum(O.l_u(torch.cat([z[u][j], z[1 - u][2]])[None], None)[0] for u in (0, 1) for j in range(3)) / 6, None      # every embedding of one view against the joint embedding of the other
        a, b = view(q); p = lambda k, w: [l_(v) for l_, v in zip(s.lin[k], w)]; two = lambda k: [torch.cat(t, 1) for t in zip(p(k, a), p(k, b))]; u, v, cl, cc = p("self", a), p("self", b), p("club", a), two("club_cond")      # noqa: E731
        s.club.requires_grad_(False); l_ = s.nce["x1x2"](*p("x1x2", a)) + s.club["club"](*cl) + s.nce["self1"](u[0], v[0]) + s.nce["self2"](u[1], v[1]) + s.nce["cond"](*two("cond")) + s.club["club_cond"](*cc); s.club.requires_grad_(True)
        return l_, s.club["club"].learning_loss(*[t.detach() for t in cl]) + s.club["club_cond"].learning_loss(*[t.detach() for t in cc])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--method", choices=METHODS, required=True); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=24); ap.add_argument("--monitor", type=int, default=2000)
    ap.add_argument("--test-batches", type=int, default=0, help="TEST ONLY"); ap.add_argument("--test-subjects", type=int, default=0, help="TEST ONLY"); ap.add_argument("--stop-after", type=int, default=0, help="TEST ONLY"); a = ap.parse_args(); dev, t0 = "cuda", time.time(); os.makedirs(a.out, exist_ok=True); path = lambda f: os.path.join(a.out, f)      # noqa: E731
    if os.path.exists(path("DONE")): print("already trained", a.out); return      # noqa: E701,E702
    sp = json.load(open(a.split)); out_ = {bare(s) for s in sp["test"] + sp["val"]}; subs = paired_subjects()[:-16]; pool = [s for s in subs if bare(s) not in out_]; assert len(pool) == len(subs) - len(out_); pool = pool[:a.test_subjects] if a.test_subjects else pool
    net = Base(a.method, a.seed, dev); club = list(net.club.parameters()) if a.method == "FactorCL" else []; ids = {id(p) for p in club}; params = [p for p in net.parameters() if p.requires_grad and id(p) not in ids]; opts = [torch.optim.AdamW(params, lr=LR, weight_decay=WD)] + ([torch.optim.AdamW(club, lr=LR, weight_decay=WD)] if club else [])
    dl = DataLoader(PairedSkeletonDataset(subjects=pool), batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True, pin_memory=True); L = min(len(dl), a.test_batches or len(dl)); VX = []; torch.manual_seed(7); np.random.seed(7)
    for ca, cb, aa, ab, _ in DataLoader(PairedSkeletonDataset(subjects=sp["val"][:a.monitor]), batch_size=a.batch, num_workers=a.workers, drop_last=True): VX.append({1: torch.cat([ca, cb]).half(), 2: torch.cat([aa, ab]).half()})      # noqa: E701

    @torch.no_grad()
    def validate():
        net.eval(); l_ = float(np.mean([float(net.loss(x)[0]) for x in VX])); z = [net.embed({k: v[:a.batch] for k, v in x.items()}) for x in VX]; z = {k: torch.cat([q[k] for q in z]).double() for k in z[0]}; net.train(); o = dict(loss=l_)
        for k, v in z.items(): c = v - v.mean(0); s = torch.linalg.svdvals(c); p = s / s.sum(); o[f"erank/{k}"] = float(torch.exp(-(p * (p + 1e-12).log()).sum())); o[f"spread/{k}"] = float(c.norm() / v.norm())      # noqa: E701,E702
        return o
    st = dict(epoch=0, log=[], minutes=0.); f = path("state.pt")
    if os.path.exists(f): d = torch.load(f, map_location=dev, weights_only=False); net.load_state_dict(d["net"]); [o.load_state_dict(q) for o, q in zip(opts, d["opt"])]; st = d["st"]; print("continues after epoch", st["epoch"], flush=True)      # noqa: E701,E702
    else: st["log"].append(dict(epoch=0, **{"held/" + k: v for k, v in validate().items()}))      # noqa: E701
    prev = st["minutes"]; print(f"{a.method} seed {a.seed}: {len(pool)} training subjects, {a.epochs} epochs of {L} updates, batch {a.batch}, trained {sum(p.numel() for p in params + club)} | ready {time.time() - t0:.0f} s", flush=True); net.train(); t1, n0 = time.time(), st["epoch"] * L
    for ep in range(st["epoch"], a.epochs):
        for o in opts:
            for g in o.param_groups: g["lr"] = LR * .5 * (1 + math.cos(math.pi * ep / a.epochs))      # noqa: E701
        torch.manual_seed(a.seed * 1000 + ep); np.random.seed(a.seed * 1000 + ep); acc = []
        for it, (ca, cb, aa, ab, _) in enumerate(dl):
            if it == L: break      # noqa: E701
            l_, c = net.loss({1: torch.cat([ca, cb]).to(dev, non_blocking=True), 2: torch.cat([aa, ab]).to(dev, non_blocking=True)}); [o.zero_grad() for o in opts]; (l_ if c is None else l_ + c).backward(); [o.step() for o in opts]; acc.append(float(l_.detach())); n = ep * L + it + 1      # the two losses share no trained weight: the critics get only c, the rest only l_
            if not math.isfinite(acc[-1]): raise RuntimeError(f"non-finite at update {n}")      # noqa: E701
            if n % 200 == 1: print(f"update {n}/{a.epochs * L} loss {acc[-1]:.3f} {(time.time() - t0) / 60:.1f} min, {(time.time() - t1) / 60 / (n - n0) * (a.epochs * L - n):.0f} min left", flush=True)      # noqa: E701
        st["epoch"] = ep + 1; st["minutes"] = prev + (time.time() - t0) / 60; r = dict(epoch=ep + 1, loss=float(np.mean(acc)), **{"held/" + k: v for k, v in validate().items()}); st["log"].append(r); print("EPOCH", ep + 1, {k: round(v, 3) for k, v in r.items()}, flush=True); json.dump(st["log"], open(path("train_log.json"), "w"))
        torch.save(dict(st=st, net=net.state_dict(), opt=[o.state_dict() for o in opts]), path("state.tmp")); os.replace(path("state.tmp"), f)
        if a.stop_after and ep + 1 == a.stop_after: print("stopped (test)"); return      # noqa: E701,E702
    A = dict(experiment="exp93", method=a.method, epochs=a.epochs, updates=a.epochs * L, batch=a.batch, lr=LR, weight_decay=WD, seed=a.seed, training_subjects=len(pool), minutes=round(st["minutes"], 1), memory_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), trained=sum(p.numel() for p in params + club))
    torch.save(dict(net=net.state_dict(), args=A), path("final.pt")); json.dump(A, open(path("args.json"), "w"), indent=1); open(path("DONE"), "w").close(); os.remove(f); print("[done]", json.dumps(A), flush=True)


if __name__ == "__main__":
    main()
