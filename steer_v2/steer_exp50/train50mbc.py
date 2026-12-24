"""steer_exp50 C and D on real data (MOSEI multitask, UR-FUNNY).   Protocol: STEER_EXP50_CD_protocol_*.md      (A and B: train50mb.py, unchanged; its model, data and routing are imported)
C = B of train50mb.py with continuous conditioning (conditional.py) instead of k-means groups; same start of the removal.   D = C with heads trained at equal weight over their active preferences (train50c.accumulate).
Gradient clipping at 1 as in B; in D the clipping factor is computed from the gradient that C would clip, so that the head weights change neither the encoder step nor the factor.
    python3 steer_v2/steer_exp50/train50mbc.py --dataset humor --config C"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp31_real_world")]
import train50mb as B                                              # noqa: E402
import train50c as X                                               # noqa: E402
import monitor50 as MO                                             # noqa: E402
TR = B.TR
Q, E, MB = X.Q, X.E, TR.MB; HEADS, C = X.HEADS, X.C; NCAL, MEAS, RECAL = X.NCAL, X.MEAS, X.RECAL
FA, FR, FG = B.FA, B.FR, B.FG; encode, make, routing, clean_batches = B.encode, B.make, B.routing, B.clean_batches


def terms(m, x1, x2, lam, ctx, need_pen):
    """train50.terms without the mined partner: both unique objectives are conditional SimCLR"""
    n = ctx["n"]; acq, pen, z, h, x = {}, {}, {}, {}, {1: x1, 2: x2}; two = need_pen; rho = ctx["rho"]
    for k in (1, 2):
        if lam[0] > 0 or lam[k] > 0:
            h[k] = encode(m, k, x[k] if two or lam[k] > 0 else x[k][:n], lam)
            if lam[0] > 0:
                z[f"r{k}"] = m[f"proj_r{k}"](h[k] if two else h[k][:n])
            if lam[k] > 0:
                z[f"u{k}"] = m[f"proj_u{k}"](h[k])
    if lam[0] > 0:
        acq["R"] = E.infonce_cross(z["r1"][:n], z["r2"][:n])
    for k in (1, 2):
        if lam[k] > 0:
            acq[f"U{k}"] = E.cond_simclr(z[f"u{k}"][:n], z[f"u{k}"][n:], None if rho == 0 else (1 - rho) + rho * ctx["w"][k])
    if need_pen:
        for k, v in z.items():
            pen[k] = Q.penalty(v, ctx["nb"][int(k[1])], ctx["im"], ctx["med"][k], ctx["kernel"], Q.KIND[k])[0]
    return acq, pen


X.encode, X.terms = encode, terms                                  # accumulate() and conflicts() of train50c now use the real-data model


def clip(params, shadow_of, shadow, limit=1.0):
    """the rule of B (total norm at most 1). With a shadow (D), the norm is that of the encoder gradient of D and the head gradient of C"""
    hs = {id(p) for p in shadow_of}; g = [p.grad for p in params if p.grad is not None and id(p) not in hs] + [t for t in shadow if t is not None]; f = min(1.0, limit / (float(torch.stack([t.norm() for t in g]).norm()) + 1e-6))
    for p in params:
        if p.grad is not None:
            p.grad.mul_(f)
    return f


def labels(d):
    return torch.as_tensor(np.asarray(d.labels)[:, :7] > 0) if hasattr(d, "ssl") else torch.as_tensor(np.asarray([np.asarray(d[i][1] if not isinstance(d[i][1], list) else d[i][1][0]).reshape(-1)[0] for i in range(len(d))])[:, None] > 0)


def validation(ds, base, clean, workers, dev):
    """validation split: clean samples, and fixed augmented views made with the training augmentations"""
    vl = TR.ssl_val_loader(ds, 128)
    if hasattr(base.dataset, "ssl"):
        vl.dataset.augment = base.dataset.augment
    with MO.keep_rng():
        random.seed(12345); np.random.seed(12345); torch.manual_seed(12345); views = [tuple(tuple(t.float() for t in v) for v in b) for _, b in zip(range(8), vl)]

    def plain(d):
        if hasattr(d, "ssl"):
            return d
        from pareto_ssl.multibench.affect_data import AffectDataset
        d = copy.copy(d); d.__class__ = AffectDataset; return d
    cv = clean_batches(vl, workers); return MO.RealProbe(clean, labels(plain(base.dataset)), cv, labels(plain(vl.dataset)), views, dev)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=["mosei_multitask", "humor"], required=True); ap.add_argument("--config", choices=["C", "D"], required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--kernel", choices=["combo", "gauss"], default="combo")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--tag", default=""); ap.add_argument("--test-epochs", type=int, default=0, help="TEST ONLY: length of the compressed schedule"); ap.add_argument("--max-batches", type=int, default=0, help="TEST ONLY"); a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    EP = a.test_epochs or TR.EPOCHS[a.dataset]; EP_A, RAMP, EV = (max(1, round(f * EP)) for f in (FA, FR, FG)); EP_R = EP_A + RAMP; dev, t0 = "cuda", time.time()
    root = E.PHASES["exp29"].parent / "steer_exp50mb"; name = f"steer_exp50mb{a.tag}_{a.config}_seed{a.seed}"; ck = root / "checkpoints" / a.dataset / name; ck.mkdir(parents=True, exist_ok=True)
    if (ck / "DONE").exists():
        print("already trained", a.dataset, name); return
    m, models = make(a.dataset, a.seed, dev); G = routing(m); nets = list(m.values()); params = [p for v in nets for p in v.parameters() if p.requires_grad]; enc_p = [p for k in ("enc_m1", "enc_m2") for p in m[k].parameters() if p.requires_grad]; head_p = [p for k in HEADS for p in m[f"proj_{k}"].parameters()]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": 3e-4}, {"params": head_p, "lr": 3e-4}], weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    base = MB._ssl_loader(a.dataset, 128, num_workers=a.workers); clean = clean_batches(base, a.workers); dl = TR.indexed(base, shuffle=True); N, n = len(base.dataset), 128; L = len(dl) if not a.max_batches else min(a.max_batches, len(dl)); total = EP * L; assert sum(len(v) for v, _ in clean) == N; equal = a.config == "D"; probe = validation(a.dataset, base, clean, a.workers, dev)
    st = dict(epoch=0, step=0, buf=([], []), s=None, med=None, start=None, coef=dict(E={}, H={}), first=dict(E={}, H={}), ga={}, gr={}, log=[], minutes=0.0)
    if (ck / "state.pt").exists():
        d = torch.load(ck / "state.pt", map_location=dev, weights_only=False); st = d["st"]; opt.load_state_dict(d["opt"]); sch.load_state_dict(d["sch"])
        for k in m:
            m[k].load_state_dict(d["m"][k])
        print("continues after epoch", st["epoch"], flush=True)
    tb = SummaryWriter(str(root / "tb" / a.dataset / name), purge_step=st["step"] or None); prev = st["minutes"]; tr = MO.Track(tb, str(root / "live" / f"{a.dataset}_{name}.csv"), st["step"], total, prev, t0); evals = MO.eval_epochs(EP, EP_R, RAMP, L, NCAL); shg = torch.Generator(dev).manual_seed(77)
    margs = argparse.Namespace(dataset=a.dataset, epochs=EP, seed=a.seed, prefs_per_update=15, anneal_q=1.0, lam_club=0.0, mode="cond", routing="exclusive", critic_chunk=0, critic_steps=0, anneal_schedule="palora", u_objective="conditional", res_targets=None, cov_gamma=0.0, cov_level=None, cov_mode="asym", cov_ref=None,
                               exp37=False, exp39=False, club_weight=None, club_route=None, club_ramp=None, critic_warmup=None, club_cap=0.0, club_beta_max=None, fix=C, loss_weight="pref", max_batches=a.max_batches or None)
    print(a.dataset, name, f"| {N} pairs, {EP} epochs, {total} updates | data ready {time.time() - t0:.0f} s", flush=True)

    def mode(train):
        for v in nets:
            v.train(train)

    def both(xs, lam):
        o = {}
        for k in (1, 2):
            h = encode(m, k, xs[k - 1].to(dev), lam); o |= {f"h{k}": h, f"r{k}": m[f"proj_r{k}"](h), f"u{k}": m[f"proj_u{k}"](h)}
        return o

    @torch.no_grad()
    def features(batches, lam):
        o = [both(xs, lam) for xs in batches]; return {k: torch.cat([q[k] for q in o]) for k in o[0]}

    def save(path, ep_, final):
        M = TR.meta(margs, st["step"], time.time() - st["minutes"] * 60, models[0], models[1], head_p, extra=dict(checkpoint="final" if final else f"epoch {ep_}", epoch=ep_))
        M["steer_exp50mb"] = dict(configuration=a.config, kernel=a.kernel, penalties_applied=True, conditioning="continuous", neighbour_fraction=Q.FRAC, head_weights="equal over active preferences" if equal else "preference", penalties_start_update=st["start"], first_coefficients=st["first"], last_coefficients=st["coef"], minutes=st["minutes"], updates=total)
        TR.save_v1_layout(path, models, M); json.dump(st["log"], open(path / "train_log.json", "w")); (path / "DONE").touch()

    mode(True)
    for ep in range(st["epoch"], EP):
        s_ = a.seed * 100000 + ep; random.seed(s_); np.random.seed(s_ % 2 ** 32); torch.manual_seed(s_)      # every epoch has its own streams: exact continuation, A = B until the penalties start
        if ep >= EP_R and (ep - EP_R) % EV == 0:
            mode(False); Z = features(clean, C); mode(True); sub = np.random.default_rng(0).choice(N, min(N, 3000), replace=False); st["med"] = {k: Q.median_sqdist(Z[k][sub]) for k in HEADS}; st["start"] = st["step"] if st["start"] is None else st["start"]; info = {f"median_sqdist/{k}": v for k, v in st["med"].items()}
            for k, z in Z.items():
                q_ = torch.linalg.svdvals(z - z.mean(0)); q_ = q_ / q_.sum(); info[f"collapse_erank_C/{k}"] = float(torch.exp(-(q_ * torch.log(q_ + 1e-12)).sum())); info[f"collapse_mean_cos_C/{k}"] = float(F.cosine_similarity(z, z.mean(0)[None]).mean())
            tr(ep, st["step"], info); st["log"].append(dict(kind="geometry", step=st["step"], epoch=ep, **info))
        for it, ((v1, v2), i) in enumerate(dl):
            if it == L:
                break
            step = st["step"]; rho = min(1.0, max(0.0, (ep - EP_A + it / L) / RAMP)); x = {k: torch.cat([v1[k - 1], v2[k - 1]]).float().to(dev, non_blocking=True) for k in (1, 2)}; i = i.to(dev)
            mode(False)
            with torch.no_grad():
                R = {k: m[f"proj_r{k}"](encode(m, k, x[k], C)) for k in (1, 2)}
            mode(True)
            for b, r in zip(st["buf"], (R[1], R[2])):
                b.append(r); del b[:-8]
            if rho > 0 and (st["s"] is None or step % E.CAL == 0):
                st["s"] = (E.calibrate(st["buf"][1]), E.calibrate(st["buf"][0]))
            ctx = dict(n=n, rho=rho, kernel=a.kernel, im=torch.cat([i, i]), w={1: E.kernel(R[2], st["s"][0]), 2: E.kernel(R[1], st["s"][1])} if rho > 0 else None)
            on = st["start"] is not None; since = step - st["start"] if on else -1; coef, ramp = dict(E={}, H={}), 0.0
            if on:
                ctx |= dict(nb={1: Q.neighbours(R[2], ctx["im"]), 2: Q.neighbours(R[1], ctx["im"])}, med=st["med"])
                if since >= NCAL and (since - NCAL) % RECAL == 0:
                    n_ = NCAL if since == NCAL else RECAL // MEAS
                    for w_ in "EH":
                        for k in HEADS:
                            q_ = w_, k; st["coef"][w_][k] = Q.coefficient(st["ga"][q_][-n_:], st["gr"][q_][-n_:], st["coef"][w_].get(k), st["first"][w_].get(k)); st["first"][w_].setdefault(k, st["coef"][w_][k])
                ramp = min(1.0, max(0.0, (since - NCAL + 1) / (RAMP * L))) if since >= NCAL else 0.0; coef = {w_: {k: ramp * v for k, v in st["coef"][w_].items()} for w_ in "EH"}
            meas = {} if on and (since < NCAL or step % MEAS == 0) else None; opt.zero_grad(set_to_none=True)
            prefs = X.schedule_prefs("palora", X.GRID, step, total); detail = {} if on and since >= NCAL and step % 100 == 0 else None; shadow = [] if equal else None
            q = X.accumulate(m, G, prefs, x[1], x[2], ctx, coef["E"], coef["H"], on, equal, meas, detail, shadow)
            if not all(math.isfinite(v) for v in q.values()):
                raise RuntimeError(f"non-finite loss at update {step}: {q}")
            if meas:
                for k in HEADS:
                    for w_ in "EH":
                        st["ga"].setdefault((w_, k), []).append(meas[f"{w_}/acq/{k}"]); st["gr"].setdefault((w_, k), []).append(meas[f"{w_}/rem/{k}"]); del st["ga"][w_, k][:-50], st["gr"][w_, k][:-50]
            if step % 10 == 0:
                info = {f"loss_weighted/L_{o}": q[o] for o in ("R", "U1", "U2")} | {f"penalty/{k}": q[f"D_{k}"] / q[f"w_{k}"] for k in HEADS if f"D_{k}" in q} | {"schedule/conditional_ramp": rho, "schedule/removal_ramp": ramp} | {f"coefficient_{n_}/{k}": v for w_, n_ in (("E", "encoder"), ("H", "head")) for k, v in coef[w_].items()}
                info |= {f"removal_over_acquisition_head/{k}": coef["H"].get(k, 0.0) * meas[f"H/rem/{k}"] / meas[f"H/acq/{k}"] for k in HEADS} if meas else {}
                if on and step % 100 == 0:
                    mode(False)
                    with torch.no_grad():
                        zc = both((x[1], x[2]), C)
                    mode(True); info |= X.conflicts(m, G, x[1], x[2], ctx, coef["E"]) | X.watch(ctx["nb"], ctx, {k: zc[k] for k in HEADS}, n, shg)
                if detail:
                    rows, more = X.per_preference(detail, prefs); st["log"] += [dict(kind="preference", step=step, **r) for r in rows]; info |= more
                tr(ep, step, info); st["log"].append(dict(kind="step", step=step, epoch=ep, **{k: float(f"{v:.5g}") for k, v in info.items() if not k.startswith("per_preference")}))
            clip(params, head_p if equal else [], shadow or []); opt.step(); st["step"] += 1
        sch.step(); st["epoch"] = ep + 1; st["minutes"] = prev + (time.time() - t0) / 60
        if (ep + 1) % max(1, EP // 50) == 0 or ep + 1 in evals:
            print(f"epoch {ep + 1} update {st['step']} {tr.progress(st['step'])} losses {({k: round(q[k], 3) for k in ('R', 'U1', 'U2')})} penalties {({k: round(q[f'D_{k}'] / q[f'w_{k}'], 3) for k in HEADS if f'D_{k}' in q})} head coefficients {({k: round(v, 2) for k, v in coef['H'].items()})}", flush=True)
        if ep + 1 in evals:
            with MO.keep_rng():
                mode(False); lv = probe(features, both, X.PREFS); mode(True)
            tr(ep + 1, st["step"], lv); st["log"].append(dict(kind="validation", step=st["step"], epoch=ep + 1, when=evals[ep + 1], **{k: round(v, 4) for k, v in lv.items()})); print(f"  VALIDATION after epoch {ep + 1} ({evals[ep + 1]})\n{probe.show(lv)}", flush=True)
            cn = next((e for e in reversed(st["log"]) if e["kind"] == "step" and "neighbourhood/overlap_modalities" in e), None)
            if cn:
                g_ = lambda k: cn[f"neighbourhood/{k}"]; print(f"    neighbourhoods: overlap between modalities {g_('overlap_modalities'):.2f} (chance {g_('overlap_modalities_chance'):.2f}); between two views {g_('overlap_two_views/M1'):.2f} / {g_('overlap_two_views/M2'):.2f}", flush=True)      # noqa: E731
        if (ep + 1) % max(1, EP // 20) == 0 and ep + 1 < EP:
            save(ck / "snapshots" / f"ep{ep + 1:03d}", ep + 1, False); torch.save(dict(m={k: v.state_dict() for k, v in m.items()}, opt=opt.state_dict(), sch=sch.state_dict(), st=st), ck / "state.tmp"); os.replace(ck / "state.tmp", ck / "state.pt")
    save(ck, EP, True); tb.close(); (ck / "state.pt").unlink(missing_ok=True); print("DONE", a.dataset, name, f"{st['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
