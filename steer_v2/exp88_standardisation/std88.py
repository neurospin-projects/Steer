"""Exp88: standardisation of the encoder output, the mechanism of Exp87b (exp87_neuro_54E/net87.py, encode_many and table), as an add-on for the unchanged trainers and evaluations of AV-MNIST, MM-IMDb and TriFeature.
    encoder i:  raw output h (before the L2 norm) -> z = (h - mu) / sqrt(var + 1e-3 mean_d var_d) -> L2 norm, as before -> four heads, references, penalty
STD=pref    mu, var of each feature, over the rows of the batch, for each preference separately, with gradient (Exp87b "pref"; for P the only preference is the centroid: "P-Std")
STD=fixed   mu, var of the same batch at the CENTROID, no gradient, common to all preferences
STD=none    nothing is changed
Evaluation: mu, var of 3,000 clean training samples with the saved weights, one row per preference (fixed: the centroid row 16 times). They are computed when the weights are saved and stored in the encoder file (std_mean, std_var). Monitoring during training (functions "features" and "sizes") uses the same statistics, recomputed when the weights have changed.
A preference outside the 15 grid points and the centroid has no stored statistics: error.
    STD=pref DS=av|mm|tri python3 std88.py train <trainer> <arguments>   |   python3 std88.py run <evaluation> <arguments>      TriFeature trainers: trifeature_A1, trifeature_P, trifeature_54E"""
import glob
import json
import os
import random
import runpy
import sys

import numpy as np
import torch
import torch.nn.functional as F

H = os.path.dirname(os.path.abspath(__file__)); KIND, DS = os.environ.get("STD", "pref"), os.environ.get("DS", "av"); assert KIND in ("pref", "fixed", "none") and DS in ("av", "mm", "tri")
EPS, NSTAT, THIRD = 1e-3, 3000, 1 / 3; PAIRS = [(i / 4, j / 4) for i in range(5) for j in range(5 - i)] + [(THIRD, THIRD)]      # (weight of the R adapters, weight of the U adapters) of one encoder at the 15 grid points and the centroid
TRAIN, DATA, CACHE, LAST = False, {}, {}, {}


def z_(h, mu, var): return (h - mu) / (var + EPS * var.mean(-1, keepdim=True)).sqrt()
def moments(h): return h.mean(-2, keepdim=True), h.var(-2, keepdim=True, unbiased=False)
def place(wr, wu): return next(i for i, q in enumerate(PAIRS) if abs(q[0] - wr) + abs(q[1] - wu) < 1e-5)


def evaluating():
    """True inside the functions that read the model on whole splits"""
    f = sys._getframe(1)
    for _ in range(12):
        if f is None: return False      # noqa: E701
        if f.f_code.co_name in ("features", "sizes"): return True      # noqa: E701
        f = f.f_back
    return False


def version(enc): return sum(p._version for p in enc.parameters()) + sum(b._version for n, b in enc.named_buffers() if not n.startswith("std_"))


@torch.no_grad()
def table(enc, pairs):
    """mean and variance of the raw output over the clean training samples, weights as they are now"""
    v, c = version(enc), CACHE.setdefault(id(enc), {})
    if c.get("v") != v: c.clear(); c["v"] = v      # noqa: E701,E702
    todo = [q for q in pairs if q not in c]
    if todo:
        tr = enc.training; enc.train(False); S = [[0, 0, 0] for _ in todo]
        for x in DATA[enc.std_k]():
            for s, h in zip(S, enc.std_raw(x, todo)): h = h.double(); s[0] += len(h); s[1] = s[1] + h.sum(0); s[2] = s[2] + (h * h).sum(0)      # noqa: E701,E702
        enc.train(tr)
        for q, (n, a, b) in zip(todo, S): c[q] = ((a / n).float(), (b / n - (a / n) ** 2).clamp(min=0).float())      # noqa: E701
    return [c[q] for q in pairs]


def stored(enc, w):
    """statistics for evaluation at each (wr, wu) of w -> (preferences, 1, width)"""
    i = [15 if enc.std_plain or KIND == "fixed" else place(*q) for q in w]
    if TRAIN: t = table(enc, [PAIRS[j] for j in i]); return tuple(torch.stack([q[j] for q in t])[:, None] for j in (0, 1))      # noqa: E701,E702
    assert bool(enc.std_ready), "no stored statistics"; return enc.std_mean[i][:, None], enc.std_var[i][:, None]


def equip(enc, k, d, raw, plain):
    """raw(x, [(wr, wu)]) -> (preferences, rows, width) before the L2 norm"""
    enc.std_k, enc.std_raw, enc.std_plain, enc.std_off = k, raw, plain, False; dev = next(enc.parameters()).device
    for n, s in (("std_mean", (16, d)), ("std_var", (16, d)), ("std_ready", ())): enc.register_buffer(n, torch.zeros(s, device=dev))      # noqa: E701
    f = enc.state_dict

    def state_dict(*a, **b):
        if TRAIN and k in DATA:
            q = table(enc, [PAIRS[15]] * 16 if KIND == "fixed" or plain else PAIRS); enc.std_mean.copy_(torch.stack([v[0] for v in q])); enc.std_var.copy_(torch.stack([v[1] for v in q])); enc.std_ready.fill_(1)
        return f(*a, **b)
    enc.state_dict = state_dict; return enc


def output(enc, x, w):
    """standardised output before the L2 norm at the (wr, wu) of w -> (preferences, rows, width)"""
    if not TRAIN or evaluating(): return z_(enc.std_raw(x, w), *stored(enc, w))      # noqa: E701
    if KIND == "pref" or enc.std_plain: h = enc.std_raw(x, w); return z_(h, *moments(h))      # noqa: E701,E702
    j = next((i for i, q in enumerate(w) if abs(q[0] - THIRD) + abs(q[1] - THIRD) < 1e-6), None)
    if DS != "tri": h = enc.std_raw(x, w if j is not None else [*w, PAIRS[15]]); mu, var = moments(h[-1 if j is None else j].detach()); return z_(h[:len(w)], mu, var)      # noqa: E701,E702
    c, v = LAST.setdefault(id(enc), []), version(enc); hit = next((q[2] for q in c if q[0] == v and q[1].data_ptr() == x.data_ptr() and q[1].shape == x.shape), None)      # the 15 preferences of an update share their images; keeping x keeps its address
    if hit is None:
        with torch.no_grad(): hit = moments(enc.std_raw(x, [PAIRS[15]])[0])      # noqa: E701
        c.append((v, x, hit)); del c[:-4]
    return z_(enc.std_raw(x, w), *hit)


def quiet(f):
    """no random draw of the training is consumed"""
    s = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all(); r = f(); random.setstate(s[0]); np.random.set_state(s[1]); torch.set_rng_state(s[2]); torch.cuda.set_rng_state_all(s[3]); return r


def pick(n): return np.sort(np.random.default_rng(0).choice(n, min(NSTAT, n), replace=False))


def patch_real(P):
    """pipe72 or pipe67: the encoder class, and the data object of the trainer"""
    K, init, many, inst = P.Encoder, P.Encoder.__init__, P.Encoder.many, P.install; made = []

    def __init__(s, *a, **b):
        init(s, *a, **b); made.append(1); d = s.out.linear.out_features if DS == "av" else P.W; equip(s, 1 + (len(made) - 1) % 2, d, lambda x, w: many(s, x, *(torch.tensor([float(q[j]) for q in w], device=x.device, dtype=x.dtype) for j in (0, 1)), False), s.plain)

    def many_(s, x, wr, wu, normalise=True):
        if s.std_off: return many(s, x, wr, wu, normalise)      # noqa: E701
        h = output(s, x, [(float(a), float(b)) for a, b in zip(wr.tolist(), wu.tolist())]); return F.normalize(h, dim=-1) if normalise else h
    K.__init__, K.many = __init__, many_

    def install(*a, **b):
        inst(*a, **b)
        if not TRAIN: return      # noqa: E701
        real = P.TR.D.Real

        def Real(*a, **b):
            d = real(*a, **b); i = pick(len(d.len["train"])); i = i[np.argsort(d.len["train"][i], kind="stable")]
            for k in (1, 2): DATA[k] = lambda k=k: (d.clean("train", k, i[a:a + 500]) for a in range(0, len(i), 500))      # noqa: E701
            return d
        P.TR.D.Real = Real
    P.install = install


def patch_tri():
    """common.build is the only constructor of the TriFeature models, in training and in evaluation"""
    sys.path[:0] = [os.path.join(H, "..", q) for q in ("exp08_steer_preference", "exp07_final_benchmark", "exp48_conditional", "steer_exp50", "steer_exp50_lr", "steer_exp54")]; import common as M      # noqa: E702
    build = M.build

    def build_(arm, device, latent=M.LATENT, *a, **b):
        m = build(arm, device, latent, *a, **b)
        for k in (1, 2):
            e = m[f"enc_m{k}"]
            if getattr(e, "multilayer", False):
                equip(e, k, latent, lambda x, w, e=e: torch.stack([e.pre_norm_mix(x, *q) for q in w]), False); assert e.first == 0      # every layer is adapted: feat(x) = x
                e.head_mix_from_feat = lambda f, wr, wu, e=e: F.normalize(output(e, f, [(float(wr), float(wu))])[0], dim=-1)
            else:
                equip(e, k, latent, lambda x, w, e=e: e.classifier(torch.flatten(e.avgpool(e.features(x)), 1))[None].expand(len(w), -1, -1), True); e.forward = lambda x, e=e: F.normalize(output(e, x, [PAIRS[15]])[0], dim=-1)
        return m
    M.build = build_
    if TRAIN:
        import train48 as E; from probe_encoders import Imgs      # noqa: E401,E702
        B = E.MinedViews

        class MinedViews(B):
            def __init__(s, *a, **b):
                super().__init__(*a, **b); r = [s.records[i] for i in pick(len(s.records))]; q = {k: quiet(lambda: torch.cat([x.half() for x in torch.utils.data.DataLoader(Imgs(M.DATA, r, f"M{k}_path"), batch_size=250, num_workers=16)]).cuda()) for k in (1, 2)}
                for k in q: DATA[k] = lambda k=k: (x.float() for x in q[k].split(500))      # noqa: E701
        E.MinedViews = MinedViews


def main():
    global TRAIN
    mode, w, a = sys.argv[1], sys.argv[2], sys.argv[3:]; TRAIN = mode == "train"; print(f"Exp88: standardisation {KIND}, {DS}, {mode} {w}", flush=True)
    if KIND != "none":
        if DS == "tri": patch_tri()      # noqa: E701
        else:
            sys.path[:0] = [os.path.join(H, "..", q) for q in (dict(av="exp72_avmnist", mm="exp67_mmimdb")[DS], "exp53_realdata")]; import importlib; patch_real(importlib.import_module(dict(av="pipe72", mm="pipe67")[DS]))      # noqa: E702
    if w.startswith("trifeature_"):
        c = w.split("_")[1]; sys.path[:0] = [os.path.join(H, "..", q) for q in ("steer_exp50", "steer_exp50_lr", "steer_exp54")]
        if c == "54E": import train54 as L      # noqa: E701
        else: import train50f as L      # noqa: E701
        sys.argv = [L.__file__, "--config", c] + a; L.main()
    else:
        p = os.path.abspath(w); sys.path.insert(0, os.path.dirname(p)); sys.argv = [p] + a
        try: runpy.run_path(p, run_name="__main__")      # noqa: E701
        except SystemExit as e:
            if e.code: raise      # noqa: E701
    if TRAIN:
        o = os.environ["STEER_V2_OUT"]
        for f in glob.glob(os.path.join(o, "checkpoints", "*", "config.json")) + glob.glob(os.path.join(o, "checkpoints", "*", "snapshots", "*", "config.json")) + glob.glob(os.path.join(o, "**", "runs", "*", "*", "config.json"), recursive=True):
            if os.path.realpath(f) != os.path.join(os.path.realpath(o), os.path.relpath(f, o)): continue      # reached through a link: an older experiment, never written      # noqa: E701
            c = json.load(open(f))
            if c.get("seed") == int(a[a.index("--seed") + 1]) and "standardisation" not in c: c |= dict(standardisation=KIND, standardisation_eps=EPS, standardisation_samples=NSTAT); json.dump(c, open(f, "w"), indent=1)      # noqa: E701,E702


if __name__ == "__main__":
    sys.modules["std88"] = sys.modules["__main__"]; main()
