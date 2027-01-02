"""Exp93: P, A1 or full 54E on cortical folding x tractography with the recipe of the original Exp54E runs (net93.py, EXP93_PROTOCOL.md). Objective, routing, penalty and calibration are the original functions.
AdamW 3e-4 for every weight, decay 1e-4, cosine per epoch, batch 64, 5 preferences per update (annealed from the centroid), no clipping. Phases 15 % ordinary SimCLR, 5 % ramp to conditional negatives, then the penalty, ramp 5 %
    python3 train93.py --config 54E|A1|P --rank 4 --epochs 40 --seed 42 --split split_ukb.json --out <folder>       an interrupted run continues after its last complete epoch"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import net93 as X
from extract_embeddings import PairedInferenceDataset                # noqa: E402
from paired_dataset import COHORT, SIDE, PairedSkeletonDataset, paired_subjects

N, O, S, C = X.N, X.O, X.S, X.C; Q, E, NCAL, MEAS, RECAL = S.Q, S.E, S.NCAL, S.MEAS, S.RECAL; LR, WD = 3e-4, 1e-4
PTS = {"C": C, "R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.), "RU1": (.5, .5, 0.), "RU2": (.5, 0., .5)}
ap = argparse.ArgumentParser(); ap.add_argument("--config", choices=["54E", "A1", "P"], required=True); ap.add_argument("--rank", type=int, default=4); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--prefs", type=int, default=5); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--split", required=True); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=24); ap.add_argument("--monitor", type=int, default=2000); ap.add_argument("--test-batches", type=int, default=0, help="TEST ONLY"); ap.add_argument("--test-subjects", type=int, default=0, help="TEST ONLY"); ap.add_argument("--stop-after", type=int, default=0, help="TEST ONLY")
bare = lambda s: str(s).replace("sub-", "")      # noqa: E731


def erank(z): s = torch.linalg.svdvals(z.double() - z.double().mean(0)); p = s / s.sum(); return float(torch.exp(-(p * (p + 1e-12).log()).sum()))      # noqa: E704


def cka(a, b): a, b = a.double() - a.double().mean(0), b.double() - b.double().mean(0); return float((a.T @ b).pow(2).sum() / ((a.T @ a).norm() * (b.T @ b).norm() + 1e-30))      # noqa: E704


def main():
    a = ap.parse_args(); dev, t0 = "cuda", time.time(); assert (SIDE, COHORT) == ("left", "ukb"); os.makedirs(a.out, exist_ok=True); path = lambda f: os.path.join(a.out, f)      # noqa: E731
    if os.path.exists(path("DONE")): print("already trained", a.out); return      # noqa: E701,E702
    plain, penal = a.config == "P", a.config == "54E"; sp = json.load(open(a.split)); out_ = {bare(s) for s in sp["test"] + sp["val"]}; subs = paired_subjects()[:-16]; pool = [s for s in subs if bare(s) not in out_]; assert len(pool) == len(subs) - len(out_); mon = sp["val"][:a.monitor]; pool = pool[:a.test_subjects] if a.test_subjects else pool
    EP = a.epochs; EP_A, RAMP, EV = (max(1, round(f * EP)) for f in (.15, .05, .05)); EP_R = EP_A + RAMP; m = X.build(dev, a.rank, a.seed, plain); G = X.groups(m); params = X.trained(m); assert {id(p) for v in G.values() for p in v} == {id(p) for p in params}
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD); W0 = {k: [p.detach().clone() for p in X.base(m, k)] for k in (1, 2)}; PT = {n: v for n, v in PTS.items() if not plain or n == "C"}; grid = N.simplex_grid(4)
    dl = DataLoader(PairedSkeletonDataset(subjects=pool), batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True, pin_memory=True); L = min(len(dl), a.test_batches or len(dl)); total = EP * L; im = torch.arange(a.batch, device=dev).repeat(2)
    sub = np.random.default_rng(0).choice(len(pool), min(3000, len(pool)), replace=False); T = {1: [], 2: []}      # clean training subjects: kernel bandwidths
    for c, l_, _ in DataLoader(PairedInferenceDataset([pool[i] for i in sorted(sub)]), batch_size=100, num_workers=a.workers):
        for k, v in ((1, c), (2, l_)): T[k].append(v.half())      # noqa: E701
    VX = []; torch.manual_seed(7); np.random.seed(7)                 # two fixed augmented views of unseen subjects
    for ca, cb, aa, ab, _ in DataLoader(PairedSkeletonDataset(subjects=mon), batch_size=128, num_workers=a.workers, drop_last=True): VX.append({1: torch.cat([ca, cb]).half(), 2: torch.cat([aa, ab]).half()})      # noqa: E701
    with torch.no_grad(): H0 = {k: torch.cat([X.encode(m, k, x[k], C) for x in VX]) for k in (1, 2)}      # pretrained encoders (adapters start at zero)

    @torch.no_grad()
    def validate():
        o, acc, i2 = {}, {}, torch.arange(128, device=dev).repeat(2); add = lambda q, v: acc.setdefault(q, []).append(float(v)); Z = {}; lams = list(PT.values())      # noqa: E731
        for x in VX:
            z = X.features(m, x, lams); [Z.setdefault(q, []).append(v) for q, v in z.items()]
            for j, n in enumerate(PT):
                add(f"L_R/{n}", O.l_r(z["r1"][j:j + 1, :128], z["r2"][j:j + 1, :128])[0]); [add(f"L_U{k}/{n}", O.l_u(z[f"u{k}"][j:j + 1], None)[0]) for k in (1, 2)]; s = z["r1"][j, :128] @ z["r2"][j, :128].T; add(f"retrieval128/{n}", (s.argmax(1) == i2[:128]).float().mean()); add(f"similarity_true/{n}", s.diagonal().mean()); add(f"similarity_shuffled/{n}", (s.sum() - s.trace()) / (128 * 127))
            for k in (1, 2):
                V, W, B = O.shares(z[f"h{k}"], k, dict(im=i2, med={f"h{k}": Q.median_sqdist(z[f"h{k}"][0])}, nb={k: Q.neighbours(z[f"r{3 - k}"][0], i2)}))
                for j, n in enumerate(PT): add(f"V/M{k}_{n}", V[j]); add(f"B_over_V/M{k}_{n}", B[j] / V[j]); add(f"W_over_V/M{k}_{n}", W[j] / V[j])      # noqa: E701,E702
        o = {q: float(np.mean(v)) for q, v in acc.items()}; idx = torch.cat([torch.arange(128) + 256 * b for b in range(len(VX))]).to(dev); spec = {}
        for q, v in Z.items():
            v = torch.cat(v, 1)
            for j, n in enumerate(PT):
                z = v[j][idx]; o[f"erank/{q}_{n}"] = erank(z); o[f"angular_variance/{q}_{n}"] = float(1 - z.mean(0).pow(2).sum())
                if q[0] == "h": o[f"cka_pretrained/{q}_{n}"] = cka(z, H0[int(q[1])][idx]); o[f"displacement/{q}_{n}"] = float((z - H0[int(q[1])][idx]).norm() / H0[int(q[1])][idx].norm()); e = torch.linalg.svdvals(z.double() - z.double().mean(0))[:64] ** 2; spec[f"{q}_{n}"] = [round(float(t), 6) for t in e / e.sum()]      # noqa: E701,E702
        for j, n in enumerate(PT): s = torch.cat(Z["r1"], 1)[j][idx] @ torch.cat(Z["r2"], 1)[j][idx].T; o[f"retrieval_all/{n}"] = float((s.argmax(1) == torch.arange(len(s), device=dev)).float().mean())      # noqa: E701,E702
        return o, spec

    @torch.no_grad()
    def adapters():
        """rho = |effective update| / |base weight| per layer at every monitored preference; each family alone; effective rank of the updates; output of the update over output of the base layer"""
        r = {}
        for k in (1, 2):
            r[f"base_displacement/M{k}"] = float(torch.sqrt(sum(((p - q) ** 2).sum() for p, q in zip(X.base(m, k), W0[k])) / sum((q ** 2).sum() for q in W0[k])))
            if plain: continue      # noqa: E701
            for n, c in X.layers(m[f"enc_m{k}"]):
                d, w = X.deltas(c), c.base.weight.norm(); r |= {f"rho_{f}/M{k}_{n}": float(t.norm() / w) for f, t in zip("RU", d)} | {f"rho_{p}/M{k}_{n}": float((v[0] * d[0] + v[k] * d[1]).norm() / w) for p, v in PT.items()} | {f"rank_{f}/M{k}_{n}": erank(t.flatten(1) + 0.) if t.norm() > 0 else 0. for f, t in zip("RU", d)}
        if not plain:
            x = VX[0]
            for k in (1, 2):
                h = x[k][:16].to(dev).float(); hook = {}; e = m[f"enc_m{k}"]; w = torch.ones(1, device=dev) / 3
                for n, c in e.convnet.encoder._modules.items():
                    if isinstance(c, N.WRAP):
                        b = c.base(h); d = X.deltas(c); W = c.base.weight.data; B_ = c.base.bias; u = {}
                        for f, t in zip("RU", d): c.base.weight.data = t; z = c.base(h); u[f] = z - B_.view(1, -1, *[1] * (z.dim() - 2)) if B_ is not None else z      # noqa: E701,E702
                        c.base.weight.data = W; r |= {f"output_{f}/M{k}_{n}": float(t.norm() / b.norm()) for f, t in u.items()}; h = b + w * (u["R"] + u["U"])
                    else: h = c(h)      # noqa: E701
        return r
    st = dict(epoch=0, step=0, buf=([], []), s=None, med=None, start=None, gm={1: [], 2: []}, gam={}, gam1={}, log=[], minutes=0., rho=0.)
    if os.path.exists(path("state.pt")): d = torch.load(path("state.pt"), map_location=dev, weights_only=False); st = d["st"]; X.load(m, d["m"]); opt.load_state_dict(d["opt"]); W0 = d["W0"]; H0 = d["H0"]; print("continues after epoch", st["epoch"], flush=True)      # noqa: E701,E702
    else: v, sp_ = validate(); st["log"].append(dict(epoch=0, **{"held/" + q: t for q, t in v.items()}, spectrum=sp_))      # noqa: E701,E702
    prev, s0 = st["minutes"], st["step"]; keep = {EP_A: "before_conditional", EP_R: "before_penalty", EP_R + 1: "after_penalty_start", EP_R + EV + 1: "after_penalty_ramp", (EP + EP_R) // 2: "middle"}
    print(f"{a.config} rank {a.rank} seed {a.seed}: {len(pool)} training subjects, {EP} epochs of {L} updates, batch {a.batch}, trained {sum(p.numel() for p in params)}, adapters {sum(p.numel() for k in (1, 2) for n, p in m[f'enc_m{k}'].named_parameters() if X.fam(n) != 'base' and p.requires_grad)}, conditional from epoch {EP_A}, penalty from {EP_R} | ready {time.time() - t0:.0f} s", flush=True)

    for ep in range(st["epoch"], EP):
        for g_ in opt.param_groups: g_["lr"] = LR * .5 * (1 + math.cos(math.pi * ep / EP))      # noqa: E701
        torch.manual_seed(a.seed * 1000 + ep); np.random.seed(a.seed * 1000 + ep); t1, acc = time.time(), {}
        if penal and ep >= EP_R and (ep - EP_R) % EV == 0:
            with torch.no_grad(): st["med"] = {f"h{k}": Q.median_sqdist(torch.cat([X.encode(m, k, v, C) for v in T[k]])) for k in (1, 2)}      # noqa: E701
            st["start"] = st["step"] if st["start"] is None else st["start"]
        for it, (ca, cb, aa, ab, _) in enumerate(dl):
            if it == L: break      # noqa: E701
            step = st["step"]; x = {1: torch.cat([ca, cb]).to(dev, non_blocking=True), 2: torch.cat([aa, ab]).to(dev, non_blocking=True)}; st["rho"] = min(1., max(0., (ep - EP_A + it / L) / RAMP)); gam, ramp = {}, 0.
            with torch.no_grad(): R = {k: m[f"proj_r{k}"](X.encode(m, k, x[k], C)) for k in (1, 2)}      # noqa: E701      detached reference: r of the other modality at the centroid
            for b, k in zip(st["buf"], (1, 2)): b.append(R[k]); del b[:-8]      # noqa: E701,E702
            if st["rho"] > 0 and (st["s"] is None or step % E.CAL == 0): st["s"] = (E.calibrate(st["buf"][1]), E.calibrate(st["buf"][0]))      # noqa: E701
            ctx = dict(im=im, w={1: None, 2: None} if st["s"] is None else {k: (1 - st["rho"]) + st["rho"] * E.kernel(R[3 - k], st["s"][k - 1]) for k in (1, 2)}, med=st["med"], kernel="combo")
            if st["start"] is not None:
                since = step - st["start"]; ctx["nb"] = {k: Q.neighbours(R[3 - k], im) for k in (1, 2)}
                if since < NCAL or step % MEAS == 0:
                    ends = S.endpoints(m, x[1], x[2], ctx)
                    for k in (1, 2): st["gm"][k].append(ends[k]); del st["gm"][k][:-50]; [acc.setdefault(f"end/M{k}_{q}", []).append(v) for q, v in ends[k].items()]      # noqa: E701,E702
                if since >= NCAL and (since - NCAL) % RECAL == 0:
                    n_ = NCAL if since == NCAL else RECAL // MEAS
                    for k in (1, 2): st["gam"][k] = S.gamma(st["gm"][k][-n_:], st["gam"].get(k), st["gam1"].get(k)); st["gam1"].setdefault(k, st["gam"][k])      # noqa: E701,E702
                ramp = min(1., max(0., (since - NCAL + 1) / (RAMP * L))) if since >= NCAL else 0.; gam = {k: ramp * v for k, v in st["gam"].items()}
            prefs = [C] if plain else [N.anneal(p, tau=step / max(total - 1, 1)) for p in N.sample_preferences(grid, a.prefs)]
            q = X.update(m, G, prefs, x, ctx, gam); g = {}
            if step % 20 == 0:
                for k in (1, 2):
                    for n, p in m[f"enc_m{k}"].named_parameters():
                        if p.grad is not None: g[f"grad/{X.fam(n)}_M{k}"] = g.get(f"grad/{X.fam(n)}_M{k}", 0.) + p.grad.pow(2).sum()      # noqa: E701
                for o, v in g.items(): acc.setdefault(o, []).append(float(v.sqrt()))      # noqa: E701
                for o, v in O.conflicts(m, x, ctx).items(): acc.setdefault(o, []).append(v)      # noqa: E701
            if not all(math.isfinite(v) for v in q.values()): raise RuntimeError(f"non-finite at update {step}: {q}")      # noqa: E701
            opt.step(); st["step"] += 1
            for o, v in q.items(): acc.setdefault(f"loss/{o}", []).append(v)      # noqa: E701
            if step % 200 == 0: print(f"epoch {ep} update {step}/{total} losses {({o: round(v, 3) for o, v in q.items()})} gamma {({k: round(v, 3) for k, v in gam.items()})} {(time.time() - t0) / 60:.1f} min, {(time.time() - t0) / 60 / max(1, st['step'] - s0) * (total - st['step']):.0f} min left", flush=True)      # noqa: E701
        st["epoch"] = ep + 1; st["minutes"] = prev + (time.time() - t0) / 60; v, sp_ = validate(); r = dict(epoch=ep + 1, step=st["step"], lr=opt.param_groups[0]["lr"], minutes=round((time.time() - t1) / 60, 2), ramp=ramp, gamma=dict(st["gam"]), **{o: float(np.mean(t)) for o, t in acc.items()}, **{"held/" + q: t for q, t in v.items()}, **adapters(), spectrum=sp_); st["log"].append(r)
        print("EPOCH", ep + 1, {o[5:]: round(t, 3) for o, t in r.items() if o.startswith("held/") and o.split("/")[1] in ("L_R", "L_U1", "L_U2", "retrieval_all", "angular_variance") and not o.endswith(("RU1", "RU2"))}, flush=True); json.dump(st["log"], open(path("train_log.json"), "w"))
        if ep + 1 in keep: torch.save(dict(m=X.state(m), epoch=ep + 1), path(f"{keep[ep + 1]}.pt"))      # noqa: E701
        torch.save(dict(st=st, m=X.state(m), opt=opt.state_dict(), W0=W0, H0=H0), path("state.tmp")); os.replace(path("state.tmp"), path("state.pt"))
        if a.stop_after and ep + 1 == a.stop_after: print("stopped (test)"); return      # noqa: E701,E702
    A = dict(experiment="exp93", config=a.config, rank=a.rank, adapter_scale=X.SCALE, head="d-d-128", epochs=EP, updates=st["step"], batch=a.batch, prefs=1 if plain else a.prefs, lr=LR, weight_decay=WD, seed=a.seed, training_subjects=len(pool), first_gamma=st["gam1"], last_gamma=st["gam"], penalty_start=st["start"], minutes=round(st["minutes"], 1), memory_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), trained=sum(p.numel() for p in params))
    torch.save(dict(m=X.state(m), args=A), path("final.pt")); json.dump(A, open(path("args.json"), "w"), indent=1); open(path("DONE"), "w").close(); os.remove(path("state.pt")); print("[done]", json.dumps(A), flush=True)


if __name__ == "__main__":
    main()
