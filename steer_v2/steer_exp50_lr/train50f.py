"""steer_exp50_lr: routing x adapter learning rate, and a matched plain encoder. Trifeature, acquisition only (no removal). Protocol: STEER_EXP50_LR_protocol_*.md
config  exclusive routing  adapter learning rate
A10     yes                x10     (= steer_exp50 A)
N10     no                 x10     (= steer_exp50 AN)
A1      yes                x1
N1      no                 x1
P       plain encoder without adapters, one centroid objective; the base and head weights of the four others are copied into it
Schedules are those of 200 epochs; --until 30 stops after epoch 30 and keeps the whole state (weights, optimiser, scheduler, random states); --until 200 continues from there
    python3 steer_v2/steer_exp50_lr/train50f.py --config A10 --until 30"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "steer_exp50")]
import train50c as X                                               # noqa: E402
from train50 import build                                          # noqa: E402

E, T, MO = X.E, X.T, X.MO; HEADS, NETS, GRID, C, PREFS = X.HEADS, X.NETS, X.GRID, X.C, X.PREFS; cond_encode = X.encode
CONFIG = {"A10": (True, 10), "N10": (False, 10), "A1": (True, 1), "N1": (False, 1), "P": (None, None)}
EP, EP_A, RAMP, L = 200, 30, 10, 18; SNAP = (0, 1, 5, 10, 20, 30, 40, 50, 100, 150, 200); LIVE = (1, 5, 10, 15, 20, 25, 30, 35, 40, 60, 80, 100, 125, 150, 175, 200); STATE_EVERY = 10
AD = {"R": ("A_r", "B_r"), "U": ("A_u", "B_u")}; is_ad = lambda n: any(s in n for s in T.LORA_KEYS)      # noqa: E731
clean = lambda n: n.replace(".conv.", ".").replace("classifier.linear.", "classifier.")      # noqa: E731    name of the same tensor in the plain encoder


def models(config, seed, dev):
    """the conditioned model of steer_exp50; for P a plain model that receives its base and head tensors"""
    m = X.make(seed, dev)
    if config != "P":
        return m
    E.set_seed(seed); p = build("off", dev, 256, 128, seed=seed)
    for k in p:
        s = {clean(n): v for n, v in m[k].state_dict().items() if not is_ad(n)}; p[k].load_state_dict(s)      # strict: every tensor must exist on both sides
    return p


def use_plain(plain):
    """the loss code of steer_exp50 calls X.encode"""
    X.encode = (lambda m, k, x, lam: m[f"enc_m{k}"](x)) if plain else cond_encode


def reference(m, x1, x2):
    with torch.no_grad():
        return m["proj_r1"](X.encode(m, 1, x1, C)), m["proj_r2"](X.encode(m, 2, x2, C))


def parts(m):
    """(encoder, layer, family) -> parameters; and the heads"""
    o = {}
    for k in (1, 2):
        for n, p in m[f"enc_m{k}"].named_parameters():
            ly = "final" if n.startswith("classifier") else "conv" + n.split(".")[1]; f = next((f for f, q in AD.items() if any(a in n for a in q)), "base"); o.setdefault((f"M{k}", ly, f), []).append(p)
    return o | {(h, "head", "base"): list(m[f"proj_{h}"].parameters()) for h in HEADS}


def effective(m, lam=C):
    """weights the encoders really use at a preference: base + scaled adapters"""
    o = {}
    for k in (1, 2):
        w = X.T.mix(lam)[k - 1] if hasattr(X.T, "mix") else ((lam[0], lam[1]), (lam[0], lam[2]))[k - 1]; e = m[f"enc_m{k}"]
        for j, q in list(enumerate(e.features)) + [("final", e.classifier)]:
            if hasattr(q, "weight") or hasattr(q, "conv") or hasattr(q, "linear"):
                b = q.conv.weight if hasattr(q, "conv") else q.linear.weight if hasattr(q, "linear") else q.weight; d = {} if not hasattr(q, "A_r") else {f: adapter(q, a, b.shape) for f, a in (("R", (w[0], 0.0)), ("U", (0.0, w[1])))}
                o[f"M{k}", "final" if j == "final" else f"conv{j}"] = (b, d)
    return o


def adapter(q, w, shape):
    """scaled contribution of the adapters of one layer to its weight"""
    return (q.scale * (w[0] * _ab(q, "r") + w[1] * _ab(q, "u"))).view(shape)


def _ab(q, f):
    return getattr(q, f"A_{f}") @ getattr(q, f"B_{f}")


nrm = lambda ps: float(sum(float(p.detach().double().pow(2).sum()) for p in ps if p is not None) ** .5)      # noqa: E731


class Step:
    """what one optimiser step really does: gradients, parameter updates and changes of the effective weights"""
    def __init__(self, m):
        self.m, self.P = m, parts(m); self.old = {k: [p.detach().clone() for p in v] for k, v in self.P.items()}; self.g = {k: nrm([p.grad for p in v]) for k, v in self.P.items()}; self.w = self._w()

    def _w(self):
        with torch.no_grad():
            return {k: (b + sum(d.values())).clone() if d else b.clone() for k, (b, d) in effective(self.m).items()}

    def done(self):
        o = {}
        for k, v in self.P.items():
            n = "/".join(k); u = nrm([p.detach() - q for p, q in zip(v, self.old[k])]); o |= {f"grad/{n}": self.g[k], f"update/{n}": u, f"relative_update/{n}": u / (nrm(self.old[k]) + 1e-12)}
        new = self._w(); return o | {f"relative_change_effective_weight/{a}/{b}": float((new[a, b] - w).norm() / w.norm()) for (a, b), w in self.w.items()}


def fixed_batches(ds, n=2):
    """the same augmented training pairs for all runs of a seed; no training random state is used"""
    with MO.keep_rng():
        random.seed(5); np.random.seed(5); torch.manual_seed(5); ix = np.random.default_rng(5).permutation(len(ds))[:n * E.B]; q = [ds[int(i)] for i in ix]; st = lambda f: torch.stack([f(z) for z in q]).split(E.B)      # noqa: E731
        return [t for t in zip(st(lambda z: z[0][0]), st(lambda z: z[0][1]), st(lambda z: z[1][0]), st(lambda z: z[1][1]), torch.tensor([ds.records[int(i)]["R"] for i in ix]).split(E.B) if not isinstance(ds.records[0]["R"], str) else torch.tensor(np.unique([r["R"] for r in ds.records], return_inverse=True)[1][ix]).split(E.B))]


@torch.no_grad()
def fixed_stats(m, batches, lam, dev, full=True):
    """standard contrastive losses on the fixed pairs at one preference. Labels: for display only (loss if only shape were used; similarity to negatives of the same shape; how often the positive wins against them)"""
    out = {}
    for a1, b1, a2, b2, y in batches:
        a1, b1, a2, b2, y = (t.to(dev) for t in (a1, b1, a2, b2, y)); n = len(y); h1, h2 = X.encode(m, 1, torch.cat([a1, b1]), lam), X.encode(m, 2, torch.cat([a2, b2]), lam); o = {}
        r1, r2 = m["proj_r1"](h1[:n]), m["proj_r2"](h2[:n]); o["L_R"] = float(E.infonce_cross(r1, r2)); u = {1: m["proj_u1"](h1), 2: m["proj_u2"](h2)}
        for k in (1, 2):
            o[f"L_U{k}"] = float(E.cond_simclr(u[k][:n], u[k][n:]))
        if full:
            sh = y[:, None] == y[None]; ey = torch.eye(n, dtype=torch.bool, device=dev); S = r1 @ r2.T; o |= {"floor/L_R": float(sh.sum(1).double().log().mean()), "similarity/R_positive": float(S[ey].mean()), "similarity/R_negative_same_shape": float(S[sh & ~ey].mean()), "similarity/R_negative_other_shape": float(S[~sh].mean())}
            yy = torch.cat([y, y]); sh = yy[:, None] == yy[None]; me = torch.eye(2 * n, dtype=torch.bool, device=dev); pos = me.roll(n, 1); neg = sh & ~me & ~pos; fl = float((1 + neg.sum(1).double()).log().mean()); ch = float((1 / (1 + neg.sum(1).double())).mean())
            for k in (1, 2):
                S = u[k] @ u[k].T; o |= {f"floor/L_U{k}": fl, f"similarity/U{k}_positive": float(S[pos].mean()), f"similarity/U{k}_negative_same_shape": float(S[neg].mean()), f"similarity/U{k}_negative_other_shape": float(S[~sh].mean()),
                                         f"same_shape_choice/U{k}": float((S[pos] > S.masked_fill(~neg, -9).max(1).values).float().mean()), f"same_shape_choice_chance/U{k}": ch}
        for q, v in o.items():
            out.setdefault(q, []).append(v)
    return {q: float(np.mean(v)) for q, v in out.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", choices=list(CONFIG), required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--until", type=int, default=30); ap.add_argument("--workers", type=int, default=20, help="20 as in steer_exp50: the augmentations depend on it")
    ap.add_argument("--tag", default="", help="TEST ONLY"); a = ap.parse_args(); assert 0 < a.until <= EP
    from torch.utils.tensorboard import SummaryWriter
    dev, t0 = "cuda", time.time(); routed, mult = CONFIG[a.config]; plain = a.config == "P"; root = E.PHASES["exp29"].parent; name = f"steer_exp50_lr{a.tag}_{a.config}_s{a.seed}"; ck, out = root / "checkpoints" / name, root / "steer_exp50_lr"; use_plain(plain)
    if (ck / f"DONE{a.until:03d}").exists():
        print("already trained to epoch", a.until, name); return
    ck.mkdir(parents=True, exist_ok=True); m = models(a.config, a.seed, dev); groups = T.exclusive_groups(m) if routed else X.free_groups(m); named = [(n, p) for k in NETS for n, p in m[k].named_parameters()]
    opt = torch.optim.AdamW([{"params": [p for n, p in named if not is_ad(n)], "lr": 3e-4}] + ([] if plain else [{"params": [p for n, p in named if is_ad(n)], "lr": 3e-4 * mult}]), weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    ds = E.MinedViews(X.DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"), np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]); assert len(ds) == 9600
    gs, gl = torch.Generator(), torch.Generator(); dl = DataLoader(ds, batch_size=E.B, sampler=RandomSampler(ds, num_samples=2400, generator=gs), num_workers=a.workers, pin_memory=True, drop_last=True, generator=gl); assert len(dl) == L
    val = json.load(open(os.path.join(X.DATA, "metadata.json")))[E.N_TRAIN:E.N_TRAIN + 200]; fb = fixed_batches(ds); pts = ("C",) if plain else MO.PN
    with MO.keep_rng():
        probe = MO.TriProbe(X.DATA, E.N_TRAIN, val, a.workers, dev)
    st = dict(epoch=0, step=0, buf=([], []), s=None, log=[], minutes=0.0)
    if (ck / "state.pt").exists():
        d = torch.load(ck / "state.pt", map_location=dev, weights_only=False); st = d["st"]; opt.load_state_dict(d["opt"]); sch.load_state_dict(d["sch"])
        for k in m:
            m[k].load_state_dict(d["m"][k])
        r = d["rng"]; random.setstate(r["python"]); np.random.set_state(r["numpy"]); torch.set_rng_state(r["torch"].cpu()); torch.cuda.set_rng_state_all([q.cpu() for q in r["cuda"]]); print("continues after epoch", st["epoch"], flush=True)
    prev = st["minutes"]; total = EP * L; tb = SummaryWriter(str(out / "tb" / name), purge_step=st["step"] or None); tr = MO.Track(tb, str(out / "live" / f"{name}.csv"), st["step"], a.until * L, prev, t0)
    print(name, f"| data ready {time.time() - t0:.0f} s | exclusive routing {routed} | adapter lr x{mult} | adapter parameters {sum(p.numel() for n, p in named if is_ad(n))} | updates to do {a.until * L - st['step']}", flush=True)

    @torch.no_grad()
    def features(Xs, lam, bs=600):
        o = {k: [] for k in ("h1", "h2") + HEADS}
        for i in range(0, len(Xs[1]), bs):
            for k in (1, 2):
                h = X.encode(m, k, Xs[k][i:i + bs].float(), lam); o[f"h{k}"].append(h); o[f"r{k}"].append(m[f"proj_r{k}"](h)); o[f"u{k}"].append(m[f"proj_u{k}"](h))
        return {k: torch.cat(v) for k, v in o.items()}

    def save(ep_):
        p = ck / "snapshots" / f"ep{ep_:03d}"; p.mkdir(parents=True, exist_ok=True)
        for k, v in m.items():
            torch.save(v.state_dict(), p / f"{k}.pth")
        json.dump(dict(name=name, configuration=a.config, arm="off" if plain else "cond", lam=None, loss_weight="lambda", sigma=0.0, seed=a.seed, latent_dim=256, proj_dim=128, head_hidden=None, placement="final" if plain else "all", encoder="lora_alexnet", lora_alpha=X.LORA_ALPHA, lora_rank=X.LORA_RANK, lora_lr_mult=mult, adapter_init="steer",
                       routing="exclusive" if routed else "none", schedule="palora", prefs_per_step=1 if plain else len(GRID), active=["R", "U1", "U2"], penalties_applied=False, gradient_clipping=None, updates=st["step"], epochs=ep_, scheduler_epochs=EP, minutes=st["minutes"], command=" ".join(sys.argv)), open(p / "config.json", "w"), indent=1); (p / "DONE").touch()

    def keep(path):
        torch.save(dict(m={k: v.state_dict() for k, v in m.items()}, opt=opt.state_dict(), sch=sch.state_dict(), st=st, rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())), ck / "state.tmp"); os.replace(ck / "state.tmp", path)

    if st["epoch"] == 0:
        save(0)
    for ep in range(st["epoch"], a.until):
        gs.manual_seed(a.seed * 100000 + 500 + ep); gl.manual_seed(a.seed * 100000 + 50500 + ep)
        for it, (v1, v2, i, p, xp1, xp2) in enumerate(dl):              # the update of steer_exp50 A / AN, same order of operations
            step = st["step"]; to = lambda v: v.to(dev, non_blocking=True); rho = min(1.0, max(0.0, (ep - EP_A + it / L) / RAMP)); mined = rho > 0      # noqa: E731
            x1 = torch.cat([to(v1[0]), to(v1[1])] + ([to(xp1)] if mined else [])); x2 = torch.cat([to(v2[0]), to(v2[1])]); i, p = to(i), to(p)
            R1, R2 = reference(m, x1[:2 * E.B], torch.cat([x2, to(xp2)]) if mined else x2); R2, R2p = R2[:2 * E.B], R2[2 * E.B:]
            for b, R in zip(st["buf"], (R1, R2)):
                b.append(R); del b[:-8]
            if mined and (st["s"] is None or step % E.CAL == 0):
                st["s"] = (E.calibrate(st["buf"][1]), E.calibrate(st["buf"][0]))
            ctx = dict(rho=rho, s=st["s"], R2=R2, R2p=R2p, i=i, p=p, w2=E.kernel(R1, st["s"][1]) if mined else None, kernel="combo", im=torch.cat([i, i]))
            opt.zero_grad(set_to_none=True); prefs = [C] if plain else X.schedule_prefs("palora", GRID, step, total); q = X.accumulate(m, groups, prefs, x1, x2, ctx, {}, {}, False, False)
            if not all(math.isfinite(v) for v in q.values()):
                raise RuntimeError(f"non-finite loss at update {step}: {q}")
            look = step < 20 or step % 10 == 0; act = step % 50 == 0; before = {k: fixed_stats(m, fb, PREFS[k], dev) for k in pts} if act else None; s_ = Step(m) if look else None
            opt.step(); st["step"] += 1
            if look:
                info = {f"loss_weighted/L_{o}": q[o] for o in ("R", "U1", "U2")} | {"schedule/lr": opt.param_groups[0]["lr"], "schedule/conditional_ramp": rho}; up = s_.done()
                if not all(math.isfinite(v) for v in up.values()):
                    raise RuntimeError(f"non-finite update {step}")
                if act:
                    after = {k: fixed_stats(m, fb, PREFS[k], dev, False) for k in pts}; info |= {f"fixed/{n}/{k}": v for k, z in before.items() for n, v in z.items()} | {f"one_update_change/{n}/{k}": v - before[k][n] for k, z in after.items() for n, v in z.items()}
                tr(ep, step, info | {k: v for k, v in up.items() if k.startswith("relative_change")}); st["log"].append(dict(kind="step", step=step, epoch=ep, **{k: float(f"{v:.5g}") for k, v in (info | up).items()}))
        sch.step(); st["epoch"] = ep + 1; st["minutes"] = prev + (time.time() - t0) / 60
        if (ep + 1) % 5 == 0 or ep + 1 in LIVE:
            print(f"epoch {ep + 1} update {st['step']} {tr.progress(st['step'])} losses x3 {({k: round(3 * q[k], 3) for k in ('R', 'U1', 'U2')})}", flush=True)
        if ep + 1 in LIVE:
            with MO.keep_rng():
                lv = probe(features, PREFS)                            # P: the same value at the four points
            tr(ep + 1, st["step"], lv); st["log"].append(dict(kind="validation", step=st["step"], epoch=ep + 1, **{k: round(v, 2) for k, v in lv.items()})); print(f"  VALIDATION after epoch {ep + 1}\n{probe.show(lv)}", flush=True)
        if ep + 1 in SNAP or ep + 1 == a.until:
            save(ep + 1)
        if (ep + 1) % STATE_EVERY == 0 or ep + 1 == a.until:
            keep(ck / "state.pt"); json.dump(st["log"], open(ck / "train_log.json", "w"))
        if ep + 1 == EP_A:
            keep(ck / "state_ep030.pt")
    tb.close(); (ck / f"DONE{a.until:03d}").touch(); print("DONE", name, "epoch", a.until, f"{st['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
