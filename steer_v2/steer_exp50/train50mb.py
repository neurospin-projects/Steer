"""steer_exp50 on real data: MOSEI multitask and UR-FUNNY (humor). Protocol: STEER_EXP50MB_protocol_*.md
Model, data, augmentations, optimiser and saved layout are those of the earlier real-data STEER runs (exp31_real_world/train_mb_v2.py: CoMM transformers of width 40 with R / U adapters in the input projection and
the five FFN layers, heads of 64, AdamW 3e-4, clip 1, exclusive routing, 15 preferences; PaLoRA annealing as Exp39), so every existing evaluator applies and Exp39 B is a matched reference.
From steer_exp50 (train50.py, removal.py: imported, unchanged): conditional negatives, D_W(r) in L_R, D_B(u) in L_Ui, balancing, group recovery. Modality 1 = vision, 2 = text.
Differences: no mined partner (synthetic only); schedule in fractions of the training (15 % ordinary, 5 % ramp, groups every 5 %, 5 % removal ramp); no CLUB; and the penalties start at the FIRST group recovery
whatever the r1-r2 agreement, because real data has no reason to form discrete classes. The agreement is logged and limits what B can claim.
    python3 steer_v2/steer_exp50/train50mb.py --dataset humor --config B"""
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
import train50 as X                                                # noqa: E402
import train_mb_v2 as TR                                           # noqa: E402
Q, E, MB = X.Q, X.E, TR.MB; HEADS, C = X.HEADS, X.C; NCAL, MEAS, RECAL = X.NCAL, X.MEAS, X.RECAL
FA, FR, FG = 0.15, 0.05, 0.05                                       # fractions of the epochs: ordinary SimCLR, ramps, time between group recoveries


def encode(m, k, x, lam):
    return TR.fwd(m[f"enc_m{k}"], x, *((lam[0], lam[1]) if k == 1 else (lam[0], lam[2])))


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
            pen[k] = Q.penalty(v, ctx["g"][int(k[1])], ctx["im"], ctx["med"][k], ctx["kernel"], Q.KIND[k])[0]
    return acq, pen


X.encode, X.terms = encode, terms                                  # accumulate() and conflicts() of train50 now use the real-data model


def make(ds, seed, dev):
    X.E.set_seed(seed); enc_v, enc_t, heads, club_v, club_t = TR.build(ds, dev)
    return dict(enc_m1=enc_v, enc_m2=enc_t, proj_r1=heads["v_r"], proj_r2=heads["t_r"], proj_u1=heads["v_u"], proj_u2=heads["t_u"]), (enc_v, enc_t, heads, club_v, club_t)


def routing(m):
    return {o: [p for p in ps if p.requires_grad] for o, ps in X.T.exclusive_groups(m).items()}


def clean_batches(loader, workers):
    """the training samples without augmentation, in index order"""
    d = copy.copy(loader.dataset)
    if hasattr(d, "ssl"):
        from pareto_ssl.multibench.mosei_multitask import collate_probe as col
        d.ssl, d.task = False, None
    else:
        from pareto_ssl.multibench.affect_data import AffectDataset, collate_affect as col
        d = copy.copy(d); d.__class__ = AffectDataset               # same rows, plain __getitem__
    return [(a[0].float(), a[1].float()) for a, _ in torch.utils.data.DataLoader(d, batch_size=256, shuffle=False, num_workers=workers, collate_fn=col)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=["mosei_multitask", "humor"], required=True); ap.add_argument("--config", choices=["A", "B"], required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--kernel", choices=["combo", "gauss"], default="combo")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--tag", default=""); ap.add_argument("--test-epochs", type=int, default=0, help="TEST ONLY: length of the compressed schedule"); ap.add_argument("--max-batches", type=int, default=0, help="TEST ONLY"); a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    from sklearn.metrics import adjusted_rand_score
    EP = a.test_epochs or TR.EPOCHS[a.dataset]; EP_A, RAMP, EV = (max(1, round(f * EP)) for f in (FA, FR, FG)); EP_R = EP_A + RAMP; dev, t0 = "cuda", time.time()
    root = E.PHASES["exp29"].parent / "steer_exp50mb"; name = f"steer_exp50mb{a.tag}_{a.config}_seed{a.seed}"; ck = root / "checkpoints" / a.dataset / name; ck.mkdir(parents=True, exist_ok=True)
    if (ck / "DONE").exists():
        print("already trained", a.dataset, name); return
    m, models = make(a.dataset, a.seed, dev); G = routing(m); nets = list(m.values()); params = [p for v in nets for p in v.parameters() if p.requires_grad]; enc_p = [p for k in ("enc_m1", "enc_m2") for p in m[k].parameters() if p.requires_grad]; head_p = [p for k in HEADS for p in m[f"proj_{k}"].parameters()]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": 3e-4}, {"params": head_p, "lr": 3e-4}], weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    base = MB._ssl_loader(a.dataset, 128, num_workers=a.workers); clean = clean_batches(base, a.workers); dl = TR.indexed(base, shuffle=True); N, n = len(base.dataset), 128; L = len(dl) if not a.max_batches else min(a.max_batches, len(dl)); total = EP * L; assert sum(len(v) for v, _ in clean) == N
    st = dict(epoch=0, step=0, buf=([], []), s=None, G=None, med=None, start=None, coef={}, first={}, ga={}, gr={}, log=[], minutes=0.0)
    if (ck / "state.pt").exists():
        d = torch.load(ck / "state.pt", map_location=dev, weights_only=False); st = d["st"]; opt.load_state_dict(d["opt"]); sch.load_state_dict(d["sch"])
        for k in m:
            m[k].load_state_dict(d["m"][k])
        print("continues after epoch", st["epoch"], flush=True)
    tb = SummaryWriter(str(root / "tb" / a.dataset / name), purge_step=st["step"] or None); prev = st["minutes"]
    margs = argparse.Namespace(dataset=a.dataset, epochs=EP, seed=a.seed, prefs_per_update=15, anneal_q=1.0, lam_club=0.0, mode="cond", routing="exclusive", critic_chunk=0, critic_steps=0, anneal_schedule="palora", u_objective="conditional", res_targets=None, cov_gamma=0.0, cov_level=None, cov_mode="asym", cov_ref=None,
                               exp37=False, exp39=False, club_weight=None, club_route=None, club_ramp=None, critic_warmup=None, club_cap=0.0, club_beta_max=None, fix=C, loss_weight="pref", max_batches=a.max_batches or None)
    print(a.dataset, name, f"| {N} pairs, {EP} epochs, {total} updates | data ready {time.time() - t0:.0f} s", flush=True)

    def mode(train):
        for v in nets:
            v.train(train)

    @torch.no_grad()
    def features():
        mode(False); o = {k: [] for k in ("h1", "h2") + HEADS}
        for xs in clean:
            for k in (1, 2):
                h = encode(m, k, xs[k - 1].to(dev), C); o[f"h{k}"].append(h); o[f"r{k}"].append(m[f"proj_r{k}"](h)); o[f"u{k}"].append(m[f"proj_u{k}"](h))
        mode(True); return {k: torch.cat(v) for k, v in o.items()}

    mode(True)
    for ep in range(st["epoch"], EP):
        s_ = a.seed * 100000 + ep; random.seed(s_); np.random.seed(s_ % 2 ** 32); torch.manual_seed(s_)      # every epoch has its own streams: exact continuation, A = B until the penalties start
        if ep >= EP_R and (ep - EP_R) % EV == 0:
            Z = features(); old = st["G"]; g_, info = X.recover(Z["r1"], Z["r2"]); st["G"] = g_; sub = np.random.default_rng(0).choice(N, min(N, 3000), replace=False); st["med"] = {k: Q.median_sqdist(Z[k][sub]) for k in HEADS}
            info |= {f"stability_{k}": float(adjusted_rand_score(old[k], g_[k])) for k in (1, 2) if old} | {f"median_sqdist_{k}": v for k, v in st["med"].items()}
            for k, z in Z.items():
                q_ = torch.linalg.svdvals(z - z.mean(0)); q_ = q_ / q_.sum(); info[f"erank_{k}"] = float(torch.exp(-(q_ * torch.log(q_ + 1e-12)).sum())); info[f"mean_cos_{k}"] = float(F.cosine_similarity(z, z.mean(0)[None]).mean())
            st["start"] = st["step"] if st["start"] is None else st["start"]; st["log"].append(dict(kind="groups", epoch=ep, step=st["step"], **info))
            for k, v in info.items():
                tb.add_scalar(f"groups/{k}", v, st["step"])
            print(f"epoch {ep} groups {({k: round(v, 3) for k, v in info.items() if not k.startswith(('erank', 'mean_cos', 'median'))})}", flush=True)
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
            on = st["start"] is not None; since = step - st["start"] if on else -1; coef, ramp = {}, 0.0
            if on:
                ctx |= dict(g={k: torch.as_tensor(st["G"][k], device=dev)[i].repeat(2) for k in (1, 2)}, med=st["med"])
                if since >= NCAL and (since - NCAL) % RECAL == 0:
                    for k in HEADS:
                        w_ = NCAL if since == NCAL else RECAL // MEAS; st["coef"][k] = Q.coefficient(st["ga"][k][-w_:], st["gr"][k][-w_:], st["coef"].get(k), st["first"].get(k)); st["first"].setdefault(k, st["coef"][k])
                ramp = min(1.0, max(0.0, (since - NCAL + 1) / (RAMP * L))) if since >= NCAL else 0.0; coef = {k: ramp * v for k, v in st["coef"].items()}
            meas = {} if on and (since < NCAL or step % MEAS == 0) else None; opt.zero_grad(set_to_none=True)
            q = X.accumulate(m, G, X.schedule_prefs("palora", X.GRID, step, total), x[1], x[2], ctx, coef if a.config == "B" else {}, on and (a.config == "B" or meas is not None), meas)
            if not all(math.isfinite(v) for v in q.values()):
                raise RuntimeError(f"non-finite loss at update {step}: {q}")
            if meas:
                for k in HEADS:
                    st["ga"].setdefault(k, []).append(meas[f"acq/{k}"]); st["gr"].setdefault(k, []).append(meas[f"rem/{k}"]); del st["ga"][k][:-50], st["gr"][k][:-50]
            if step % 10 == 0:
                info = {f"loss_weighted/L_{o}": q[o] for o in ("R", "U1", "U2")} | {f"penalty/{k}": q[f"D_{k}"] / q[f"w_{k}"] for k in HEADS if f"D_{k}" in q} | {"schedule/conditional_ramp": rho, "schedule/removal_ramp": ramp} | {f"coefficient/{k}": v for k, v in coef.items()}
                info |= {f"removal_over_acquisition_head/{k}": coef.get(k, 0.0) * meas[f"rem/{k}"] / meas[f"acq/{k}"] for k in HEADS} if meas else {}
                info |= X.conflicts(m, G, x[1], x[2], ctx, coef) if on and step % 100 == 0 else {}
                for k, v in info.items():
                    tb.add_scalar(k, v, step)
                st["log"].append(dict(kind="step", step=step, epoch=ep, **{k: float(f"{v:.5g}") for k, v in info.items()}))
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); st["step"] += 1
        sch.step(); st["epoch"] = ep + 1; st["minutes"] = prev + (time.time() - t0) / 60
        if (ep + 1) % max(1, EP // 20) == 0 or ep + 1 == EP:
            print(f"epoch {ep + 1} update {st['step']} losses {({k: round(q[k], 3) for k in ('R', 'U1', 'U2')})} penalties {({k: round(q[f'D_{k}'] / q[f'w_{k}'], 3) for k in HEADS if f'D_{k}' in q})} coefficients {({k: round(v, 3) for k, v in coef.items()})} ({st['minutes']:.1f} min)", flush=True)
            if ep + 1 < EP:
                torch.save(dict(m={k: v.state_dict() for k, v in m.items()}, opt=opt.state_dict(), sch=sch.state_dict(), st=st), ck / "state.tmp"); os.replace(ck / "state.tmp", ck / "state.pt")
    M = TR.meta(margs, st["step"], time.time() - st["minutes"] * 60, models[0], models[1], head_p, extra=dict(checkpoint="final", epoch=EP)); M["steer_exp50mb"] = dict(configuration=a.config, kernel=a.kernel, penalties_applied=a.config == "B", penalties_start_update=st["start"], first_coefficients=st["first"], last_coefficients=st["coef"], minutes=st["minutes"])
    TR.save_v1_layout(ck, models, M); json.dump(st["log"], open(ck / "train_log.json", "w")); tb.close(); (ck / "DONE").touch(); (ck / "state.pt").unlink(missing_ok=True); print("DONE", a.dataset, name, f"{st['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
