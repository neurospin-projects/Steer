"""Exp87: 54E on cortical folding x tractography with the training protocol of STEER V1 (steer_neuro/train_steer_neuro.py).
From V1      data, two views and augmentation, batch 16 without the last incomplete one, 16 subjects kept out, 20 epochs, 5 preferences of the 15 per update (V1 has both 4 and 5; 5 chosen by the user), annealing from the centroid, AdamW 1e-3, weight decay 0.01, no learning-rate schedule, no clipping, adapters (last stage, rank 15 %, alpha 4 and 0.25), heads 128 -> 64
From 54E     L_R, unique losses with negatives weighted by the other modality's reference, exclusive routing, encoder variance penalty with its calibration, no CLUB. Phases in the proportions of every 54E run: ordinary SimCLR for 15 % of the epochs, ramp of 5 %, then the penalty with a ramp of 5 %
    python3 train87.py --seed 42 --out <folder>         an interrupted run continues after its last complete epoch. Output: steer_neuro_final.pt in the V1 format"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import net87 as N
from extract_embeddings import PairedInferenceDataset                # noqa: E402   (V1 folder, added to the path by net87)
from paired_dataset import COHORT, SIDE, PairedSkeletonDataset, paired_subjects

O, S, Q, E, VERT = N.O, N.S, N.Q, N.E, N.VERT; NCAL, MEAS, RECAL = S.NCAL, S.MEAS, S.RECAL
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--prefs", type=int, default=5); ap.add_argument("--workers", type=int, default=24)
ap.add_argument("--norm", choices=["none", "fixed", "batch"], default="none", help="Exp87b: standardisation of the encoder outputs"); ap.add_argument("--top", action="store_true", help="Exp87b: adapters on top of the frozen encoders only"); ap.add_argument("--holdout", type=int, default=0, help="Exp87b: training subjects kept out for validation")
ap.add_argument("--test-batches", type=int, default=0, help="TEST ONLY: updates per epoch"); ap.add_argument("--test-subjects", type=int, default=0, help="TEST ONLY"); ap.add_argument("--stop-after", type=int, default=0, help="TEST ONLY")


def main():
    a = ap.parse_args(); dev, t0 = "cuda", time.time(); os.makedirs(a.out, exist_ok=True); final, state = (os.path.join(a.out, f) for f in ("steer_neuro_final.pt", "state.pt")); assert (SIDE, COHORT) == ("left", "ukb"), (SIDE, COHORT)
    if os.path.exists(final): print("already trained", a.out); return      # noqa: E701,E702
    torch.manual_seed(a.seed); np.random.seed(a.seed); subs = paired_subjects(); pool = subs[:-16]; ho = np.random.default_rng(1).permutation(len(pool)); held, pool = [pool[i] for i in sorted(ho[:a.holdout])], [pool[i] for i in sorted(ho[a.holdout:])]; pool = pool[:a.test_subjects] if a.test_subjects else pool; EP = a.epochs; EP_A, RAMP, EV = max(1, round(.15 * EP)), max(1, round(.05 * EP)), max(1, round(.05 * EP)); EP_R = EP_A + RAMP
    M, m = N.build(dev, top=a.top); N.NORM["kind"] = a.norm; G = N.groups(m); params = list(M.adapter_and_head_parameters()); opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=.01); ids = {id(p) for p in params}; assert ids == {id(p) for v in G.values() for p in v} and len(ids) == len(params)
    dl = DataLoader(PairedSkeletonDataset(subjects=pool), batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True, pin_memory=True); L = min(len(dl), a.test_batches or len(dl)); total = EP * L; grid = N.simplex_grid(4); im = torch.arange(a.batch, device=dev).repeat(2)
    sub = np.random.default_rng(0).choice(len(pool), min(3000, len(pool)), replace=False); T = {1: [], 2: []}      # clean training subjects for the kernel bandwidth, frozen part computed once
    for c, l_, _ in DataLoader(PairedInferenceDataset([pool[i] for i in sorted(sub)]), batch_size=64, num_workers=a.workers):
        for k, v in ((1, c), (2, l_)): T[k].append(N.trunk(m[f"enc_m{k}"], v.to(dev)))      # noqa: E701
    if a.top:                                                        # fixed statistics of the frozen outputs
        for k in (1, 2): q = m[f"enc_m{k}"].convnet.encoder._modules["Standard"]; z = torch.cat(T[k]); q.mu.copy_(z.mean(0)); q.sd.copy_(z.std(0).clamp(min=1e-6)); T[k] = [q(t) for t in T[k]]      # noqa: E701,E702
    if a.norm == "fixed":
        for k in (1, 2): z = torch.cat([N.many(m[f"enc_m{k}"], t, torch.zeros(1, device=dev), torch.zeros(1, device=dev))[0].detach() for t in T[k]]); N.NORM["fixed"][k] = (z.mean(0), z.std(0).clamp(min=1e-6))      # noqa: E701,E702
    VX = {1: [], 2: []}                                              # two fixed augmented views of the held-out subjects, frozen part
    if held:
        torch.manual_seed(7); np.random.seed(7)
        for ca, cb, aa, ab, _ in DataLoader(PairedSkeletonDataset(subjects=held), batch_size=128, num_workers=a.workers, drop_last=True):
            for k, v in ((1, (ca, cb)), (2, (aa, ab))): VX[k].append(torch.stack([N.trunk(m[f"enc_m{k}"], q.to(dev)) for q in v]))      # noqa: E701

    @torch.no_grad()
    def validate():
        """held-out subjects: losses with 128 and 16 subjects, spread of the outputs, share of variance explained by the other modality"""
        V = {"C": O.C, "R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.)}; N.NORM["table"] = N.table(m, T, list(V.values())) if a.norm == "batch" else None; o = {}; add = lambda q, v: o.setdefault(q, []).append(float(v)); i2 = torch.arange(128, device=dev).repeat(2)      # noqa: E731
        for x1, x2 in zip(VX[1], VX[2]):
            H = {k: N.encode_many(m, k, x.flatten(0, 1), list(V.values())) for k, x in ((1, x1), (2, x2))}; z = {f"{f}{k}": m[f"proj_{f}{k}"](H[k]) for f in "ru" for k in (1, 2)}
            for j, v in enumerate(V):
                if v in "CR": add(f"L_R/{v}", O.l_r(z["r1"][j:j + 1, :128], z["r2"][j:j + 1, :128])[0]); add(f"L_R16/{v}", torch.stack([O.l_r(z["r1"][j:j + 1, b:b + 16], z["r2"][j:j + 1, b:b + 16])[0] for b in range(0, 128, 16)]).mean())      # noqa: E701,E702
                for k in (1, 2):
                    if v in ("C", f"U{k}"): add(f"L_U{k}/{v}", O.l_u(z[f"u{k}"][j:j + 1], None)[0])      # noqa: E701
            for k in (1, 2):
                u = N.unit(H[k]); md = Q.median_sqdist(u[0]); S_ = O.shares(H[k], k, dict(im=i2, med={f"h{k}": md}, nb={k: Q.neighbours(z[f"r{3 - k}"][0], i2)}))
                for j, v in enumerate(V):
                    if v in ("C", "R", f"U{k}"): add(f"V/M{k}_{v[0]}", 1 - u[j].mean(0).pow(2).sum()); add(f"B_over_V/M{k}_{v[0]}", S_[2][j] / S_[0][j])      # noqa: E701,E702
        N.NORM["table"] = None; return {"held/" + q: float(np.mean(v)) for q, v in o.items()}
    st = dict(epoch=0, step=0, buf=([], []), s=None, med=None, start=None, gm={1: [], 2: []}, gam={}, gam1={}, log=[], minutes=0., rho=0.)
    if os.path.exists(state): d = torch.load(state, map_location=dev, weights_only=False); st = d["st"]; M.load_state_dict(d["m"]); opt.load_state_dict(d["opt"]); print("continues after epoch", st["epoch"], flush=True)      # noqa: E701,E702
    prev, s0 = st["minutes"], st["step"]; print(f"54E seed {a.seed}: {len(pool)} subjects, {EP} epochs of {L} updates, batch {a.batch}, {a.prefs} preferences, trainable {sum(p.numel() for p in params)}, conditional from epoch {EP_A}, penalty from epoch {EP_R} | ready {time.time() - t0:.0f} s", flush=True)

    for ep in range(st["epoch"], EP):
        torch.manual_seed(a.seed * 1000 + ep); np.random.seed(a.seed * 1000 + ep); t1, acc = time.time(), {}
        if ep >= EP_R and (ep - EP_R) % EV == 0:
            with torch.no_grad(): st["med"] = {f"h{k}": Q.median_sqdist(N.unit(torch.cat([N.encode(m, k, v, O.C) for v in T[k]]))) for k in (1, 2)}      # noqa: E701
            st["start"] = st["step"] if st["start"] is None else st["start"]
        for it, (ca, cb, aa, ab, _) in enumerate(dl):
            if it == L: break      # noqa: E701
            step = st["step"]; x = {1: N.trunk(m["enc_m1"], torch.cat([ca, cb]).to(dev, non_blocking=True)), 2: N.trunk(m["enc_m2"], torch.cat([aa, ab]).to(dev, non_blocking=True))}; st["rho"] = min(1., max(0., (ep - EP_A + it / L) / RAMP)); gam, ramp = {}, 0.
            with torch.no_grad(): R = {k: m[f"proj_r{k}"](N.encode(m, k, x[k], O.C)) for k in (1, 2)}      # noqa: E701      own reference: the other modality's r at the centroid
            for b, k in zip(st["buf"], (1, 2)): b.append(R[k]); del b[:-8]      # noqa: E701,E702
            if st["rho"] > 0 and (st["s"] is None or step % E.CAL == 0): st["s"] = (E.calibrate(st["buf"][1]), E.calibrate(st["buf"][0]))      # noqa: E701
            ctx = dict(im=im, w={1: None, 2: None} if st["s"] is None else {k: (1 - st["rho"]) + st["rho"] * E.kernel(R[3 - k], st["s"][k - 1]) for k in (1, 2)}, med=st["med"], kernel="combo")
            if st["start"] is not None:
                since = step - st["start"]; ctx["nb"] = {k: Q.neighbours(R[3 - k], im) for k in (1, 2)}
                if since < NCAL or step % MEAS == 0:
                    with N.base_grad(m): ends = S.endpoints(m, x[1], x[2], ctx)      # noqa: E701
                    for k in (1, 2): st["gm"][k].append(ends[k]); del st["gm"][k][:-50]      # noqa: E701,E702
                if since >= NCAL and (since - NCAL) % RECAL == 0:
                    n_ = NCAL if since == NCAL else RECAL // MEAS
                    for k in (1, 2): st["gam"][k] = S.gamma(st["gm"][k][-n_:], st["gam"].get(k), st["gam1"].get(k)); st["gam1"].setdefault(k, st["gam"][k])      # noqa: E701,E702
                ramp = min(1., max(0., (since - NCAL + 1) / (RAMP * L))) if since >= NCAL else 0.; gam = {k: ramp * v for k, v in st["gam"].items()}
            prefs = [N.anneal(p, tau=step / max(total - 1, 1)) for p in N.sample_preferences(grid, a.prefs)]
            if step % 25 == 0:                                       # read-only: this batch has not been used yet in this epoch; the same unique losses as the training check of Exp72
                with torch.no_grad():
                    q = {f"centroid/{o}": float(v[0]) for o, v in O.acquisition(m, x, [O.C], ctx | dict(w={1: None, 2: None}))[0].items()}
                    for k in (1, 2):
                        H = N.unit(N.encode_many(m, k, x[k], [VERT[v] for v in ("C", "R", f"U{k}")])); q |= {f"variance/M{k}_{v}": float(1 - h.mean(0).pow(2).sum()) for v, h in zip("CRU", H)}
                        if ramp: V, W, _ = O.shares(H, k, ctx); q |= {f"within/M{k}_{v}": float(w) for v, w in zip("CRU", W / V)}      # noqa: E701,E702
                for o, v in q.items(): acc.setdefault(o, []).append(v)      # noqa: E701
            opt.zero_grad(set_to_none=True); q = O.step(m, G, prefs, x, ctx, gam); gn = torch.nn.utils.clip_grad_norm_(params, float("inf"))
            if not (all(math.isfinite(v) for v in q.values()) and math.isfinite(float(gn))): raise RuntimeError(f"non-finite at update {step}: {q} {float(gn)}")      # noqa: E701
            opt.step(); st["step"] += 1; acc.setdefault("gradient_norm", []).append(float(gn))
            for o, v in q.items(): acc.setdefault(f"loss/{o}", []).append(v)      # noqa: E701
            if step % 200 == 0: print(f"epoch {ep} update {step}/{total} losses {({o: round(v, 3) for o, v in q.items()})} gradient {float(gn):.2f} rho {st['rho']:.2f} gamma {({k: round(v, 3) for k, v in gam.items()})} {(time.time() - t0) / 60:.1f} min, {(time.time() - t0) / 60 / max(1, st['step'] - s0) * (total - st['step']):.0f} min left", flush=True)      # noqa: E701
        st["epoch"] = ep + 1; st["minutes"] = prev + (time.time() - t0) / 60; r = dict(epoch=ep + 1, minutes=round((time.time() - t1) / 60, 2), ramp=ramp, gamma=dict(st["gam"]), **{o: float(np.mean(v)) for o, v in acc.items()}, **M.mean_branch_norms(), **(validate() if held else {})); st["log"].append(r)
        print("EPOCH", ep + 1, {o: round(v, 3) if isinstance(v, float) else v for o, v in r.items()}, flush=True); torch.save(dict(st=st, m=M.state_dict(), opt=opt.state_dict()), state + ".tmp"); os.replace(state + ".tmp", state)
        if a.stop_after and ep + 1 == a.stop_after: print("stopped (test)"); return      # noqa: E701,E702
    json.dump(st["log"], open(os.path.join(a.out, "train_log.json"), "w"), indent=1); A = N.ARGS | dict(config="54E", norm=a.norm, top=a.top, holdout=a.holdout, seed=a.seed, epochs=EP, batch_size=a.batch, num_prefs=a.prefs, lr=1e-3, weight_decay=.01, grid_spacing=4, first_gamma=st["gam1"], last_gamma=st["gam"], penalty_start=st["start"], minutes=round(st["minutes"], 1)); json.dump(A, open(os.path.join(a.out, "args.json"), "w"), indent=1)
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as f: keys = sorted({k for r in st["log"] for k in r}); w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(st["log"])      # noqa: E701,E702
    torch.save(dict(model_state_dict=M.state_dict(), args=A, norm=dict(kind=a.norm, fixed=N.NORM["fixed"], table=N.table(m, T, [*grid, O.C]) if a.norm == "batch" else None)), final); os.remove(state); print(f"[done] {final} {st['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
