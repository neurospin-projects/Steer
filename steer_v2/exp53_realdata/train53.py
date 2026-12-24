"""Exp53 (acquisition) and Exp58 (STEER) on UR-FUNNY and MOSEI multitask: one trainer, one repaired data pipeline.
Exp53 A   shared            L_R only, plain encoders;   --sampling standard | controlled
Exp53 B   vision | text | joint     L_U1 | L_U2 | (L_R + L_U1 + L_U2)/3, plain encoders from scratch, unique losses conditional from the first update on a FROZEN shared reference (--reference <run folder of Stage A>)
Exp58     P | A1 | 54E      (L_R + L_U1 + L_U2)/3 without adapters | adapters, 15 preferences per update, exclusive routing | A1 + encoder variance penalty. Reference = the model's own r of the other modality, centroid, no gradient; ordinary SimCLR for 15 % of the epochs, then a ramp of 5 %; the penalty starts after the ramp
Common: 5-layer sequence encoders of width 40 from the same starting tensors, AdamW 3e-4 (adapters too), weight decay 1e-4, cosine per epoch, gradient clipping at 1, batch 128 pairs, temperature 0.1, 100 epochs (humor) or 200 (MOSEI).
    python3 train53.py --exp exp58 --dataset humor --config 54E --sampling controlled        (an interrupted run continues from its last saved state; the result is the same)"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

import data53 as D
import enc53 as N
import obj53 as O
import probe53 as PR
from retrieval53 import Retrieval, short

S, Q, E = O.S, O.Q, O.E; HEADS = N.HEADS; VERT = {"C": O.C, "R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.)}; LIVE = (.05, .1, .2, .4, .6, .8, 1.); FA, FR, FG = .15, .05, .05; NCAL, MEAS, RECAL = S.NCAL, S.MEAS, S.RECAL
CONFIG = {"shared": ((1., 0., 0.), False, "none"), "vision": ((0., 1., 0.), False, "external"), "text": ((0., 0., 1.), False, "external"), "joint": (O.C, False, "external"), "P": (O.C, False, "own"), "A1": (O.C, True, "own"), "54E": (O.C, True, "own")}
OUT = os.environ.get("STEER_V2_OUT") or os.path.join(D.ROOT, "icml_outputs")


@torch.no_grad()
def features(m, data, s, lam, idx=None, bs=1024, seed=None):
    """encoder outputs and heads. seed: fixed augmented views instead of clean sequences. Batches are sorted by length; the output does not depend on the batch (validate53.py)"""
    idx = np.arange(len(data.len[s])) if idx is None else np.asarray(idx); o = np.argsort(data.len[s][idx], kind="stable"); back = torch.as_tensor(np.argsort(o), device=data.dev); R = {}
    for a in range(0, len(idx), bs):
        i = idx[o[a:a + bs]]
        for k in (1, 2):
            h = N.encode(m, k, data.clean(s, k, i) if seed is None else data.view(s, k, i, D.seed_of(seed, a)), lam); R.setdefault(f"h{k}", []).append(h); R.setdefault(f"r{k}", []).append(m[f"proj_r{k}"](h)); R.setdefault(f"u{k}", []).append(m[f"proj_u{k}"](h))
    return {k: torch.cat(v)[back] for k, v in R.items()}


def erank(z):
    s = torch.linalg.svdvals((z - z.mean(0)).double()); s = s / s.sum(); return float(torch.exp(-(s * torch.log(s + 1e-12)).sum()))


class keep:
    def __enter__(self): self.s = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()
    def __exit__(self, *_): random.setstate(self.s[0]); np.random.set_state(self.s[1]); torch.set_rng_state(self.s[2]); torch.cuda.set_rng_state_all(self.s[3])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exp", choices=["exp53", "exp58"], required=True); ap.add_argument("--dataset", choices=list(D.TASKS), required=True); ap.add_argument("--config", choices=list(CONFIG), required=True); ap.add_argument("--sampling", choices=["standard", "controlled"], required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--reference", default="")
    ap.add_argument("--tag", default="", help="TEST ONLY"); ap.add_argument("--test-epochs", type=int, default=0, help="TEST ONLY: compressed schedule"); ap.add_argument("--max-batches", type=int, default=0, help="TEST ONLY"); ap.add_argument("--stop-after", type=int, default=0, help="TEST ONLY: exit after this epoch"); a = ap.parse_args()
    fixed, steer, ref = CONFIG[a.config]; dev, t0 = "cuda", time.time(); EP = a.test_epochs or D.EPOCHS[a.dataset]; EP_A, RAMP, EV = (max(1, round(f * EP)) for f in (FA, FR, FG)); EP_R = EP_A + RAMP; name = f"{a.config}{'_' + a.sampling if a.exp == 'exp53' and a.config == 'shared' else ''}{a.tag}_s{a.seed}"; ck = os.path.join(OUT, a.exp, "runs", a.dataset, name); os.makedirs(ck, exist_ok=True)
    if os.path.exists(os.path.join(ck, "DONE")):
        print("already trained", ck); return
    assert (ref == "external") == bool(a.reference); torch.backends.cuda.matmul.allow_tf32 = False; data = D.Real(a.dataset, dev); m = N.make(data, a.seed, dev, not steer); G = O.groups(m, steer); params = [p for v in m.values() for p in v.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    ext = N.load(N.make(data, a.seed, dev, True), a.reference) if ref == "external" else None; L = len(D.batches(data, a.sampling, a.seed, 0)); L = min(L, a.max_batches) if a.max_batches else L; total = EP * L; penal = a.config == "54E"
    st = dict(epoch=0, step=0, buf=([], []), s=None, med=None, start=None, gm={1: [], 2: []}, gam={}, gam1={}, log=[], minutes=0.0)
    if os.path.exists(os.path.join(ck, "state.pt")):
        d = torch.load(os.path.join(ck, "state.pt"), map_location=dev, weights_only=False); st = d["st"]; opt.load_state_dict(d["opt"]); sch.load_state_dict(d["sch"]); [m[k].load_state_dict(d["m"][k]) for k in m]; print("continues after epoch", st["epoch"], flush=True)
    prev, s0 = st["minutes"], st["step"]; Yt, Yv = (torch.as_tensor(data.y[s].T, device=dev) for s in ("train", "valid")); use = data.usable["valid"]; ret = Retrieval(data.len["valid"][use], data.group["valid"][use], draws=2); live = {max(1, round(f * EP)) for f in LIVE}; g_ = {s: erank for s in ()}
    print(f"{a.exp} {a.dataset} {name}: {len(data.len['train'])} training samples, {EP} epochs of {L} updates, sampling {a.sampling}, trainable {sum(p.numel() for p in params)} | data ready {time.time() - t0:.0f} s", flush=True)

    def validate(e):
        """validation split only: retrieval with controlled length, acquisition losses on fixed augmented views, rank, and linear probes trained on the training split (monitoring, C = 0.1)"""
        N.mode(m, False); r = dict(kind="validation", epoch=e, step=st["step"]); txt = []
        with keep():
            for v, lam in (VERT.items() if steer else [("C", O.C)]):
                Z, T = features(m, data, "valid", lam), features(m, data, "train", lam); r[f"erank/{v}"] = {k: round(erank(z), 1) for k, z in Z.items()}; acc = {}
                for k in ("h1", "h2") + HEADS:
                    q, _ = PR.fit_eval(PR.join([T[k]]), Yt, dict(v=(PR.join([Z[k]]), Yv)), cs=(.1,)); acc[k] = [round(100 * float(x), 1) for x in q["v"]["bal"][:, 0]]
                r[f"balanced_accuracy/{v}"] = acc
                if fixed[0] > 0 and v in "CR":
                    r[f"retrieval/{v}"] = ret(Z["r1"][use], Z["r2"][use], ci=False); txt.append(f"    {v} clean      {short(r[f'retrieval/{v}'])}")
                    W = features(m, data, "valid", lam, use, seed=99); r[f"retrieval_augmented/{v}"] = ret(W["r1"], W["r2"], ci=False)
                mean = {k: round(float(np.mean(x)), 1) for k, x in acc.items()}; txt.append(f"    {v} balanced accuracy, mean over tasks {mean}   rank {r[f'erank/{v}']}")
            b = [use[j:j + 128] for j in range(0, len(use) - 127, 128)]; q = {}
            with torch.no_grad():
                for t, i in enumerate(b):
                    x = data.pair("valid", i, D.seed_of(98, t)); w = refs(x)[1]; A = O.acquisition(m, x, [O.C], dict(im=torch.arange(128, device=dev).repeat(2), w=w))[0]; [q.setdefault(k, []).append(float(v[0])) for k, v in A.items()]
            r["validation_loss_centroid"] = {k: round(float(np.mean(v)), 3) for k, v in q.items()}
        N.mode(m, True); st["log"].append(r); print(f"  VALIDATION after epoch {e}: acquisition losses {r['validation_loss_centroid']}\n" + "\n".join(txt), flush=True)

    def refs(x):
        """detached references of both modalities, and the negative weights they give (None before conditioning starts)"""
        if ref == "none":
            return None, {1: None, 2: None}
        q = ext if ext is not None else m; tr = m["enc_m1"].training; N.mode(q, False)
        with torch.no_grad():
            R = {k: q[f"proj_r{k}"](N.encode(q, k, x[k], O.C)) for k in (1, 2)}
        N.mode(m, tr); return R, {1: None, 2: None} if st["s"] is None else {k: (1 - st["rho"]) + st["rho"] * E.kernel(R[3 - k], st["s"][k - 1]) for k in (1, 2)}

    def save(path, e, final=False):
        N.save(m, path); json.dump(dict(experiment=a.exp, dataset=a.dataset, configuration=a.config, sampling=a.sampling, seed=a.seed, epoch=e, epochs=EP, updates=st["step"], minutes=round(st["minutes"], 1), plain=not steer, reference=os.path.basename(a.reference.rstrip("/")) or ref, first_gamma=st["gam1"], last_gamma=st["gam"], penalty_start_update=st["start"], trainable_parameters=sum(p.numel() for p in params), gpu=torch.cuda.get_device_name()), open(os.path.join(path, "config.json"), "w"), indent=1)
        if final:
            json.dump(st["log"], open(os.path.join(path, "train_log.json"), "w")); open(os.path.join(path, "DONE"), "w").close()

    st.setdefault("rho", 0.0); N.mode(m, True)
    for ep in range(st["epoch"], EP):
        s_ = D.seed_of(a.seed, ep, 5) % 2 ** 31; random.seed(s_); np.random.seed(s_); torch.manual_seed(s_); torch.cuda.manual_seed_all(s_); B = D.batches(data, a.sampling, a.seed, ep)[:L]
        if penal and ep >= EP_R and (ep - EP_R) % EV == 0:
            N.mode(m, False); Z = features(m, data, "train", O.C); N.mode(m, True); sub = np.random.default_rng(0).choice(len(Z["h1"]), min(3000, len(Z["h1"])), replace=False); st["med"] = {k: Q.median_sqdist(Z[k][sub]) for k in ("h1", "h2")}; st["start"] = st["step"] if st["start"] is None else st["start"]
        for it, i in enumerate(B):
            step = st["step"]; x = data.pair("train", i, D.seed_of(a.seed, ep, it)); im = torch.arange(D.B, device=dev).repeat(2); st["rho"] = 1.0 if ref == "external" else min(1.0, max(0.0, (ep - EP_A + it / L) / RAMP)) if ref == "own" else 0.0; info = {}; gam, ramp = {}, 0.0
            R, _ = refs(x)
            if R is not None:
                for b, k in zip(st["buf"], (1, 2)):
                    b.append(R[k]); del b[:-8]
                if st["rho"] > 0 and (st["s"] is None or step % E.CAL == 0):
                    st["s"] = (E.calibrate(st["buf"][1]), E.calibrate(st["buf"][0]))
            ctx = dict(im=im, w={1: None, 2: None} if R is None or st["s"] is None else {k: (1 - st["rho"]) + st["rho"] * E.kernel(R[3 - k], st["s"][k - 1]) for k in (1, 2)}, med=st["med"], kernel="combo")
            if st["start"] is not None:
                since = step - st["start"]; ctx["nb"] = {k: Q.neighbours(R[3 - k], im) for k in (1, 2)}
                if since < NCAL or step % MEAS == 0:
                    ends = S.endpoints(m, x[1], x[2], ctx); [st["gm"][k].append(ends[k]) for k in (1, 2)]; [st["gm"][k].__delitem__(slice(None, -50)) for k in (1, 2)]
                if since >= NCAL and (since - NCAL) % RECAL == 0:
                    n_ = NCAL if since == NCAL else RECAL // MEAS
                    for k in (1, 2):
                        st["gam"][k] = S.gamma(st["gm"][k][-n_:], st["gam"].get(k), st["gam1"].get(k)); st["gam1"].setdefault(k, st["gam"][k])
                ramp = min(1.0, max(0.0, (since - NCAL + 1) / (RAMP * L))) if since >= NCAL else 0.0; gam = {k: ramp * v for k, v in st["gam"].items()}
            prefs = [tuple(v) for v in S.X.schedule_prefs("palora", S.GRID, step, total)] if steer else [fixed]
            if step % 100 == 0:
                N.mode(m, False); info |= O.conflicts(m, x, ctx) | (S.residual(m, x[1], x[2], ctx) if gam else {}); N.mode(m, True); old = [p.detach().clone() for p in params]
            opt.zero_grad(set_to_none=True); q = O.step(m, G, prefs, x, ctx, gam)
            if not all(math.isfinite(v) for v in q.values()):
                raise RuntimeError(f"non-finite loss at update {step}: {q}")
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step(); st["step"] += 1
            if step % 100 == 0:
                ids = {id(p): j for j, p in enumerate(params)}; mv = lambda ps: float(torch.sqrt(sum(((p.detach() - old[ids[id(p)]]) ** 2).sum() for p in ps if id(p) in ids)))      # noqa: E731
                info |= {f"update_norm/base_M{k}": mv(S.base(m, k)) for k in (1, 2)} | {f"update_norm/{h}": mv(m[f"proj_{h}"].parameters()) for h in HEADS}
                if steer:
                    info |= {f"update_norm/{f}_adapters_M{k}": mv(S.family(m, k, f)) for k in (1, 2) for f in "ru"} | {f"adapter_over_base/{f}_M{k}": float(np.mean([float((getattr(l_, f"A_{f}") @ getattr(l_, f"B_{f}")).norm() / l_.linear.weight.norm()) for l_ in m[f"enc_m{k}"].modules() if hasattr(l_, "A_r")])) for k in (1, 2) for f in "ru"}
            if step % 20 == 0:
                if gam:
                    info |= {f"penalty_over_acquisition_base/M{k}_{s}": gam[k] * st["gm"][k][-1][f"pen_{s}"] / (st["gm"][k][-1][f"acq_{s}"] + 1e-12) for k in (1, 2) for s in "RU"} | {f"within_share_{s}/M{k}": st["gm"][k][-1][f"within_{s}"] for k in (1, 2) for s in "RU"}
                st["log"].append(dict(kind="step", step=step, epoch=ep, gradient_norm=gn, rho=round(st["rho"], 3), ramp=round(ramp, 3), lengths=[int(data.len["train"][i].min()), int(data.len["train"][i].max())], **{f"loss/{k}": float(f"{v:.5g}") for k, v in (q | info).items()}, **{f"gamma/M{k}": float(f"{v:.4g}") for k, v in gam.items()}))
        sch.step(); e = st["epoch"] = ep + 1; st["minutes"] = prev + (time.time() - t0) / 60; w = {k: round(v / (1 if not k[0] in "RU" else fixed[O.OBJ.index(k)]), 3) for k, v in q.items()}
        if e % max(1, EP // 50) == 0 or e in live:
            left = (time.time() - t0) / 60 / max(1, st["step"] - s0) * (total - st["step"]); print(f"epoch {e}/{EP} update {st['step']} {st['minutes']:.1f} min, about {left:.0f} min left | losses {w} gradient norm {gn:.2f} rho {st['rho']:.2f} gamma {({k: round(v, 3) for k, v in gam.items()})}", flush=True)
        if e in live:
            validate(e); save(os.path.join(ck, "snapshots", f"ep{e:03d}"), e)
        if (e % max(1, EP // 20) == 0 or a.stop_after == e) and e < EP:
            f = os.path.join(ck, "state.pt"); torch.save(dict(m={k: v.state_dict() for k, v in m.items()}, opt=opt.state_dict(), sch=sch.state_dict(), st=st), f + ".tmp"); os.replace(f + ".tmp", f)
        if a.stop_after == e:
            print("stopped (test)"); return
    save(ck, EP, True); f = os.path.join(ck, "state.pt"); os.path.exists(f) and os.remove(f); print("DONE", a.exp, a.dataset, name, f"{st['minutes']:.1f} min, peak memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
