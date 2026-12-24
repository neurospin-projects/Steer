"""Exp58 baselines on the repaired data of Exp53 (masks, independent views, controlled sampling), with the objective and optimiser of each published method and the same sequence encoders. These are comparisons on matched data, not reproductions of published numbers.
CoMM      three passes per view (vision, text, both) through encoders + one fusion block (class token), 3-layer projector, CoMM loss, temperature 0.1, AdamW 1e-3, weight decay 1e-2.   Difference: the fusion block ignores padded tokens (the released code attends to them)
FactorCL  FactorCL-SSL: six objectives with concatenation critics, first input clean and second augmented as in the released code, unnormalised embeddings, temperature 1, Adam 1e-4, one critic step per update
SimCLR    unimodal: each encoder alone, NT-Xent between its two views, temperature 0.1, AdamW 3e-4 (= P without L_R and without conditioning)
CLIP is the run exp53/shared_controlled.
    python3 base58.py --dataset humor --method CoMM"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "exp53_realdata")]
import data53 as D                                                  # noqa: E402
import enc53 as N                                                   # noqa: E402
import probe53 as PR                                                # noqa: E402

METHODS = ("CoMM", "FactorCL", "SimCLR"); OUT = os.environ.get("STEER_V2_OUT") or os.path.join(D.ROOT, "icml_outputs")


class Raw(nn.Module):
    """sequence encoder with unnormalised pooled output"""
    def __init__(self, enc):
        super().__init__(); self.enc = enc

    def forward(self, x): return self.enc(x, normalise=False)


class CoMMNet(nn.Module):
    def __init__(self, encs):
        super().__init__(); import importlib; import types      # the released fusion module, without the package's __init__ (it loads unrelated large models)
        pk = types.ModuleType("models"); pk.__path__ = [os.path.join(D.ROOT, "CoMM", "models")]; sys.modules["models"] = pk; FusionTransformer = importlib.import_module("models.mmfusion").FusionTransformer
        self.e = nn.ModuleList(encs); self.fusion = FusionTransformer(40, 8, 1, "concat", "cls", False, 0., batch_first=True); self.head = nn.Sequential(nn.Linear(40, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 256))

    def encode(self, x):
        q = [e.tokens(v) for e, v in zip(self.e, x)]; f = lambda ix: self.fusion([q[i][0] for i in ix], key_padding_mask=[~q[i][1] for i in ix]); return [f([0]), f([1]), f([0, 1])]      # noqa: E731


class FactorCLNet(nn.Module):
    """FactorCL-SSL as released (multibench_model.FactorCLSSL): five projections per modality, four InfoNCE critics, two CLUB critics"""
    PAIR = ("x1x2", "club_cond", "cond", "club"); LAYERS = ("x1x2", "club", "self", "cond", "club_cond")

    def __init__(self, encs, d=40, hidden=512):
        super().__init__(); from pareto_ssl.factorcl import CLUBInfoNCECritic, InfoNCECritic
        mlp = lambda: nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d)); self.backbones = nn.ModuleList(encs); self.lin = nn.ModuleDict({k: nn.ModuleList([mlp(), mlp()]) for k in self.LAYERS}); c = lambda K, n: K(n, n, hidden, 1, "relu", temperature=1)      # noqa: E731
        self.nce = nn.ModuleDict(dict(x1x2=c(InfoNCECritic, d), self1=c(InfoNCECritic, d), self2=c(InfoNCECritic, d), cond=c(InfoNCECritic, 2 * d))); self.club = nn.ModuleDict(dict(club=c(CLUBInfoNCECritic, d), club_cond=c(CLUBInfoNCECritic, 2 * d)))

    def _z(self, x, aug):
        h, g = [b(v) for b, v in zip(self.backbones, x)], [b(v) for b, v in zip(self.backbones, aug)]; p = lambda k, q: [l_(v) for l_, v in zip(self.lin[k], q)]; two = lambda k: [torch.cat(t, 1) for t in zip(p(k, h), p(k, g))]; return h, g, p, two      # noqa: E731

    def forward(self, x1, x2, a1, a2):
        h, g, p, two = self._z([x1, x2], [a1, a2]); s, t = p("self", h), p("self", g); return self.nce["x1x2"](*p("x1x2", h)) + self.club["club"](*p("club", h)) + self.nce["self1"](s[0], t[0]) + self.nce["self2"](s[1], t[1]) + self.nce["cond"](*two("cond")) + self.club["club_cond"](*two("club_cond"))

    def learning_loss(self, x1, x2, a1, a2):
        with torch.no_grad():                                          # only the critics are updated here
            h, g, p, two = self._z([x1, x2], [a1, a2]); u, v = p("club", h), two("club_cond")
        return self.club["club"].learning_loss(*u) + self.club["club_cond"].learning_loss(*v)

    def get_embedding(self, x1, x2):
        h = [b(v) for b, v in zip(self.backbones, (x1, x2))]; return [torch.cat([self.lin[k][i](h[i]) for k in self.LAYERS], 1) for i in (0, 1)]

    def get_optims(self):
        c = {id(q) for q in self.club.parameters()}; return [torch.optim.Adam([q for q in self.parameters() if q.requires_grad and id(q) not in c], lr=1e-4)], [torch.optim.Adam(self.club.parameters(), lr=1e-4)]


def build(method, data, seed, dev):
    m = N.make(data, seed, dev, True); encs = [m["enc_m1"], m["enc_m2"]]
    if method == "CoMM":
        return CoMMNet(encs).to(dev)
    if method == "FactorCL":
        return FactorCLNet([Raw(e) for e in encs]).to(dev)
    return nn.ModuleDict({k: m[k] for k in ("enc_m1", "enc_m2", "proj_u1", "proj_u2")})


@torch.no_grad()
def represent(method, net, data, s, bs=1024):
    """frozen representations of a split. CoMM: vision, text, both; FactorCL: the embedding the released code evaluates (five projections per modality) and the encoders; SimCLR: encoders and heads"""
    o = np.argsort(data.len[s], kind="stable"); back = torch.as_tensor(np.argsort(o), device=data.dev); R = {}; net.eval()
    for a in range(0, len(o), bs):
        x = [data.clean(s, k, o[a:a + bs]) for k in (1, 2)]
        if method == "CoMM":
            q = dict(zip(("m1", "m2", "cat"), net.encode(x)))
        elif method == "FactorCL":
            h = [b(v) for b, v in zip(net.backbones, x)]; e = net.get_embedding(*x); q = dict(h1=h[0], h2=h[1], m1=e[0], m2=e[1], cat=torch.cat(e, 1))
        else:
            h = [net[f"enc_m{k}"](x[k - 1]) for k in (1, 2)]; q = dict(h1=h[0], h2=h[1], u1=net["proj_u1"](h[0]), u2=net["proj_u2"](h[1]))
        [R.setdefault(k, []).append(v) for k, v in q.items()]
    return {k: torch.cat(v)[back] for k, v in R.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=list(D.TASKS), required=True); ap.add_argument("--method", choices=METHODS, required=True); ap.add_argument("--sampling", default="controlled"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--tag", default=""); ap.add_argument("--test-epochs", type=int, default=0, help="TEST ONLY"); ap.add_argument("--max-batches", type=int, default=0, help="TEST ONLY"); a = ap.parse_args()
    dev, t0 = "cuda", time.time(); EP = a.test_epochs or D.EPOCHS[a.dataset]; ck = os.path.join(OUT, "exp58", "runs", a.dataset, f"{a.method}{a.tag}_s{a.seed}"); os.makedirs(ck, exist_ok=True)
    if os.path.exists(os.path.join(ck, "DONE")):
        print("already trained", ck); return
    data = D.Real(a.dataset, dev); net = build(a.method, data, a.seed, dev); im = torch.arange(D.B, device=dev); st = dict(epoch=0, log=[], minutes=0.0); live = {max(1, round(f * EP)) for f in (.05, .1, .2, .4, .6, .8, 1.)}
    if a.method == "FactorCL":
        opts, club = net.get_optims(); sch = []
    else:
        p = [q for q in net.parameters() if q.requires_grad]; lr, wd = (1e-3, 1e-2) if a.method == "CoMM" else (3e-4, 1e-4); opts, club = [torch.optim.AdamW(p, lr=lr, weight_decay=wd)], []; sch = [torch.optim.lr_scheduler.CosineAnnealingLR(opts[0], T_max=EP)] if a.method == "SimCLR" else []      # CoMM: constant learning rate in the released configuration
    import obj53 as O
    f = os.path.join(ck, "state.pt"); every = opts + club + sch
    if os.path.exists(f):
        d = torch.load(f, map_location=dev, weights_only=False); net.load_state_dict(d["net"]); [o.load_state_dict(q) for o, q in zip(every, d["opt"])]; st = d["st"]; print("continues after epoch", st["epoch"], flush=True)
    prev = st["minutes"]; Y = {s: torch.as_tensor(data.y[s].T, device=dev) for s in ("train", "valid")}; print(a.dataset, a.method, f"trainable {sum(p.numel() for p in net.parameters() if p.requires_grad)}, data ready {time.time() - t0:.0f} s", flush=True)
    for ep in range(st["epoch"], EP):
        s_ = D.seed_of(a.seed, ep, 5) % 2 ** 31; random.seed(s_); np.random.seed(s_); torch.manual_seed(s_); torch.cuda.manual_seed_all(s_); net.train(); L = []
        for it, i in enumerate(D.batches(data, a.sampling, a.seed, ep)[:a.max_batches or None]):
            x = data.pair("train", i, D.seed_of(a.seed, ep, it)); v = [[x[k][:D.B] for k in (1, 2)], [x[k][D.B:] for k in (1, 2)]]
            if a.method == "CoMM":
                z = [[net.head(q) for q in net.encode(w)] for w in v]; z = [[nn.functional.normalize(q, dim=1) for q in w] for w in z]; l_ = sum(O.l_u(torch.cat([z[u][j], z[1 - u][2]])[None], None)[0] for u in (0, 1) for j in range(3)) / 6      # CoMM loss: every embedding of one view against the joint embedding of the other view
            elif a.method == "FactorCL":
                x4 = [data.clean("train", k, i) for k in (1, 2)] + v[1]; l_ = net(*x4)
            else:
                l_ = sum(O.l_u(net[f"proj_u{k}"](net[f"enc_m{k}"](x[k]))[None], None)[0] for k in (1, 2)) / 2
            [o.zero_grad() for o in opts]; l_.backward()
            if a.method == "SimCLR":
                torch.nn.utils.clip_grad_norm_(p, 1.0)
            [o.step() for o in opts]
            if club:
                q = net.learning_loss(*x4); [o.zero_grad() for o in club]; q.backward(); [o.step() for o in club]
            L.append(l_.detach())
        [s.step() for s in sch]; e = st["epoch"] = ep + 1; st["minutes"] = prev + (time.time() - t0) / 60; loss = float(torch.stack(L).mean())
        if not math.isfinite(loss):
            raise RuntimeError(f"non-finite loss in epoch {e}")
        if e in live:
            Z = {s: represent(a.method, net, data, s) for s in ("train", "valid")}; r = {k: [round(100 * float(q), 1) for q in PR.fit_eval(PR.join([Z["train"][k]]), Y["train"], dict(v=(PR.join([Z["valid"][k]]), Y["valid"])), cs=(.1,))[0]["v"]["bal"][:, 0]] for k in Z["train"]}; st["log"].append(dict(epoch=e, loss=loss, balanced_accuracy=r)); print(f"epoch {e}/{EP} {st['minutes']:.1f} min loss {loss:.3f} | validation balanced accuracy, mean over tasks {({k: round(float(np.mean(v)), 1) for k, v in r.items()})}", flush=True)
        if e % max(1, EP // 20) == 0 and e < EP:
            torch.save(dict(net=net.state_dict(), opt=[o.state_dict() for o in every], st=st), f + ".tmp"); os.replace(f + ".tmp", f)
    torch.save(net.state_dict(), os.path.join(ck, "net.pth")); json.dump(dict(experiment="exp58", method=a.method, dataset=a.dataset, sampling=a.sampling, seed=a.seed, epochs=EP, minutes=round(st["minutes"], 1), trainable_parameters=sum(q.numel() for q in net.parameters() if q.requires_grad)), open(os.path.join(ck, "config.json"), "w"), indent=1); json.dump(st["log"], open(os.path.join(ck, "train_log.json"), "w")); open(os.path.join(ck, "DONE"), "w").close(); os.path.exists(f) and os.remove(f); print("DONE", a.dataset, a.method, f"{st['minutes']:.1f} min, peak memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
