"""steer_exp50_heads: do heads stay selective at every preference if their gradient no longer depends on the preference?   Protocol: STEER_EXP50_HEADS_protocol_*.md
Copy of steer_exp50/train50.py (same model, acquisition, mining, routing, PaLoRA preferences, kernel, balancing, schedule, seeds) with two changes:
1. both configurations: the removal is conditioned continuously on r of the other modality (conditional.py), not on k-means groups. It starts at epoch 40, like the penalties of steer_exp50
2. configuration B only: the HEADS see their own objective (acquisition + coefficient x removal) with the same weight 1/n at each of the n preferences where its weight is not exactly zero, plus the
   exact centroid, which the 15 training preferences do not contain. The centroid pass uses detached encoder outputs. The ENCODERS keep l_o (L_o + coefficient x D) / 15 exactly
A = original routing: heads and encoders both weighted by the preference.  Both apply the penalties.
B has two coefficients per head, by the same rule: one from preference-weighted head gradients (for the encoder, as in A) and one from the equal-weight gradients (for the head)
    python3 steer_v2/steer_exp50_heads/train50h.py --config B        (an interrupted run continues from its last saved epoch)"""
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "steer_exp50"), os.path.join(HERE, "..", "exp48_conditional"), os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark")]
import train48 as E                                                # noqa: E402
import conditional as Q                                            # noqa: E402
import live                                                        # noqa: E402
from train50 import make, encode, reference                        # noqa: E402
from common import schedule_prefs, DATA, PREFS, LORA_RANK, LORA_ALPHA, LORA_LR_MULT      # noqa: E402

T = E.T; HEADS = ("r1", "r2", "u1", "u2"); NETS = E.NETS; GRID = T.GRID; C = PREFS["C"]
OF = {"r1": "R", "r2": "R", "u1": "U1", "u2": "U2"}
EP, EP_A, RAMP, EVERY_EP, SNAP = 200, 30, 10, 10, (100,)              # epochs
NCAL, MEAS, RECAL = 20, 5, 50                                       # updates


def terms(m, x1, x2, lam, ctx, need_pen, detach=False):
    """acquisition terms and penalties of one preference. x1 = [a; b (; partner)] of M1, x2 = [a; b] of M2. Objectives with zero weight are skipped (their gradient is zero).
    detach: encoder outputs without gradient, for the head-only pass."""
    n = E.B if ctx.get("n") is None else ctx["n"]; acq, pen, z = {}, {}, {}
    on = {"R": lam[0] > 0, "U1": lam[1] > 0, "U2": lam[2] > 0}; h = {}
    if on["R"] or on["U1"]:
        h[1] = encode(m, 1, x1 if on["U1"] else x1[:2 * n] if need_pen else x1[:n], lam)
    if on["R"] or on["U2"]:
        h[2] = encode(m, 2, x2 if on["U2"] or need_pen else x2[:n], lam)
    if detach:
        h = {k: v.detach() for k, v in h.items()}
    if on["R"]:
        for k in (1, 2):
            z[f"r{k}"] = m[f"proj_r{k}"](h[k][:2 * n] if need_pen else h[k][:n])
        acq["R"] = E.infonce_cross(z["r1"][:n], z["r2"][:n])
    rho, s = ctx["rho"], ctx["s"]
    if on["U1"]:
        zu = m["proj_u1"](h[1]); z["u1"] = zu[:2 * n]
        acq["U1"] = E.cond_simclr(zu[:n], zu[n:2 * n]) if rho == 0 else E.cond_unified(zu[:n], zu[n:2 * n], zu[2 * n:], ctx["R2"], ctx["R2p"], ctx["i"], ctx["p"], s[0], rho, rho)[0]
    if on["U2"]:
        z["u2"] = m["proj_u2"](h[2][:2 * n]); acq["U2"] = E.cond_simclr(z["u2"][:n], z["u2"][n:], None if rho == 0 else (1 - rho) + rho * ctx["w2"])
    if need_pen:
        for k, v in z.items():
            pen[k] = Q.penalty(v, ctx["nb"][int(k[1])], ctx["im"], ctx["med"][k], ctx["kernel"], Q.KIND[k])[0]
    return acq, pen


def split(m, groups):
    """per objective: its encoder parameters and its head parameters (together exactly the routing group of Exp27 D)"""
    hd = {o: [p for k in HEADS if OF[k] == o for p in m[f"proj_{k}"].parameters()] for o in groups}; ids = {o: {id(p) for p in v} for o, v in hd.items()}
    return {o: [p for p in v if id(p) not in ids[o]] for o, v in groups.items()}, hd


def _add(ps, gs):
    for q, g in zip(ps, gs):
        if g is not None:
            q.grad = g.clone() if q.grad is None else q.grad + g


flat = lambda gs: torch.cat([g.flatten() for g in gs if g is not None]).double()      # noqa: E731


def accumulate(m, groups, prefs, x1, x2, ctx, cE, cH, need_pen, equal, meas=None, detail=None):
    """adds the routed gradient to .grad, one preference at a time.   encoder: l_o / N (acq_o + sum cE D), always.   heads: the same with cH if not equal, else 1 / n_o (acq_o + sum cH D) over the active preferences and the centroid.
    meas: norms of the summed head gradients of acquisition and removal, "E" preference-weighted, "H" with the head weights.   detail: strength of the removal at each active preference (indexed as in GRID)"""
    enc, hd = split(m, groups); N, tot, mg = len(prefs), {}, {}; n_on = {o: sum(l_[j] > 0 for l_ in prefs) + 1 for j, o in enumerate(("R", "U1", "U2"))}
    for ip, lam in enumerate([*prefs] + ([C] if equal else [])):
        only = ip == N; acq, pen = terms(m, x1, x2, lam, ctx, need_pen, detach=only); w = dict(zip(("R", "U1", "U2"), lam)); wE = {o: 0.0 if only else w[o] / N for o in acq}; wH = {o: 1 / n_on[o] if equal else wE[o] for o in acq}
        if meas is not None or detail is not None:
            for k, p in pen.items():
                o = OF[k]; ps = list(m[f"proj_{k}"].parameters()); ga, gr = (flat(torch.autograd.grad(l_, ps, retain_graph=True)) for l_ in (acq[o], p))
                if meas is not None:
                    for nm, g in (("acq", ga), ("rem", gr)):
                        mg["E", nm, k] = mg.get(("E", nm, k), 0) + wE[o] * g; mg["H", nm, k] = mg.get(("H", nm, k), 0) + wH[o] * g
                if detail is not None:
                    c = cH.get(k, 0.0); d = dict(penalty=float(p), head_ratio=c * float(gr.norm() / (ga.norm() + 1e-12)), head_removal_applied=wH[o] * c * float(gr.norm()), head_acquisition_applied=wH[o] * float(ga.norm()), head_cos=float(F.cosine_similarity(ga, gr, 0)))
                    if not only:
                        ea, er = (flat(torch.autograd.grad(l_, enc[o], retain_graph=True, allow_unused=True, materialize_grads=True)) for l_ in (acq[o], p)); d |= dict(encoder_ratio=cE.get(k, 0.0) * float(er.norm() / (ea.norm() + 1e-12)), encoder_removal_applied=wE[o] * cE.get(k, 0.0) * float(er.norm()))
                    detail[k, "centroid" if only else ip] = d
        for j, o in enumerate(acq):
            mine = [k for k in pen if OF[k] == o]; lE = acq[o] + sum(cE[k] * pen[k] for k in mine if cE.get(k)); lH = acq[o] + sum(cH[k] * pen[k] for k in mine if cH.get(k))
            if not only:
                _add(enc[o], torch.autograd.grad(wE[o] * lE, enc[o], retain_graph=True, allow_unused=True))
            _add(hd[o], torch.autograd.grad(wH[o] * lH, hd[o], retain_graph=j < len(acq) - 1))
            tot[o] = tot.get(o, 0) + wE[o] * acq[o].detach()
        for k, p in pen.items():
            tot[f"D_{k}"] = tot.get(f"D_{k}", 0) + p.detach() * wE[OF[k]]; tot[f"w_{k}"] = tot.get(f"w_{k}", 0) + wE[OF[k]]
    if meas is not None:
        meas.update({f"{s_}/{nm}/{k}": float(v.norm()) for (s_, nm, k), v in mg.items()})
    return {k: float(v) for k, v in tot.items()}


def conflicts(m, groups, x1, x2, ctx, coef):
    """read-only, at the centroid: on the parts of the encoder that objectives share or that a penalty reaches, cosines and strength (penalties with their present coefficient)"""
    acq, pen = terms(m, x1, x2, C, ctx, True); out = {}
    for k in (1, 2):
        ad = ("A_r", "B_r", "A_u", "B_u"); P = dict(m[f"enc_m{k}"].named_parameters()); fam = {"base": [p for n, p in P.items() if not any(a in n for a in ad)], "R": [p for n, p in P.items() if "A_r" in n or "B_r" in n],
                                                                                              "U": [p for n, p in P.items() if "A_u" in n or "B_u" in n]}
        def f(l_, ps): return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(ps, torch.autograd.grad(l_, ps, retain_graph=True, allow_unused=True))])      # noqa: E306
        b = {n: f(l_, fam["base"]) for n, l_ in (("LR", acq["R"]), ("LU", acq[f"U{k}"]), ("DW", pen[f"r{k}"]), ("DB", pen[f"u{k}"]))}; c = lambda x, y: float(F.cosine_similarity(x, y, 0))      # noqa: E731
        out |= {f"conflict_base/M{k}_LR_vs_LU": c(b["LR"], b["LU"]), f"conflict_base/M{k}_LR_vs_DB": c(b["LR"], b["DB"]), f"conflict_base/M{k}_LU_vs_DB": c(b["LU"], b["DB"]), f"conflict_base/M{k}_LR_vs_DW": c(b["LR"], b["DW"]), f"conflict_base/M{k}_LU_vs_DW": c(b["LU"], b["DW"])}
        for nm, o, h, a in (("r", "R", f"r{k}", "R"), ("u", f"U{k}", f"u{k}", "U")):
            ga, gp = f(acq[o], fam[a]), f(pen[h], fam[a]); co = coef.get(h) or 0.0
            out |= {f"removal_over_acquisition_encoder/{nm}{k}_base": co * float(b["DW" if nm == "r" else "DB"].norm() / b["LR" if nm == "r" else "LU"].norm()), f"removal_over_acquisition_encoder/{nm}{k}_adapters": co * float(gp.norm() / (ga.norm() + 1e-12)), f"conflict_adapters/{nm}{k}_acquisition_vs_removal": c(ga, gp)}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", choices=["A", "B"], required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--kernel", choices=["combo", "gauss"], default="combo")
    ap.add_argument("--workers", type=int, default=11); ap.add_argument("--tag", default=""); ap.add_argument("--test-epochs", type=int, default=0, help="TEST ONLY: compress the schedule to this many epochs"); a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    from probe_encoders import Imgs
    global EP, EP_A, RAMP, EVERY_EP, SNAP
    if a.test_epochs:
        EP, EP_A, RAMP, EVERY_EP, SNAP = a.test_epochs, 1, 1, 1, (a.test_epochs - 1,)
    EP_R = EP_A + RAMP; dev, t0 = "cuda", time.time(); root = E.PHASES["exp29"].parent; name = f"steer_exp50_heads{a.tag}_{a.config}_s{a.seed}"; ck = root / "checkpoints" / name; out = root / "steer_exp50_heads"; equal = a.config == "B"
    if (ck / "DONE").exists():
        print("already trained", name); return
    ck.mkdir(parents=True, exist_ok=True); m = make(a.seed, dev); groups = T.exclusive_groups(m); is_ad = lambda n: any(s in n for s in T.LORA_KEYS)      # noqa: E731
    named = [(n, p) for k in NETS for n, p in m[k].named_parameters()]
    opt = torch.optim.AdamW([{"params": [p for n, p in named if not is_ad(n)], "lr": 3e-4}, {"params": [p for n, p in named if is_ad(n)], "lr": 3e-4 * LORA_LR_MULT}], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    ds = E.MinedViews(DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"), np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]); assert len(ds) == 9600
    gs, gl = torch.Generator(), torch.Generator()
    dl = DataLoader(ds, batch_size=E.B, sampler=RandomSampler(ds, num_samples=2400, generator=gs), num_workers=a.workers, pin_memory=True, drop_last=True, generator=gl)
    load = lambda recs, k: torch.cat([x.half() for x in DataLoader(Imgs(DATA, recs, f"M{k}_path"), batch_size=300, num_workers=a.workers)]).to(dev)      # noqa: E731
    val = json.load(open(os.path.join(DATA, "metadata.json")))[E.N_TRAIN:E.N_TRAIN + 200]; Xv = {k: load(val, k).float() for k in (1, 2)}; Xt = {k: load(ds.records, k) for k in (1, 2)}      # un-augmented training images, for the median distances
    probe = live.Live(DATA, val, a.workers, dev); inside = torch.as_tensor([r["R"] for r in ds.records], device=dev)      # labels: LOGGED ONLY, never used by the training
    st = dict(epoch=0, step=0, buf=([], []), s=None, med=None, start=None, coef=dict(E={}, H={}), first=dict(E={}, H={}), ga={}, gr={}, log=[], minutes=0.0)
    if (ck / "state.pt").exists():
        d = torch.load(ck / "state.pt", map_location=dev, weights_only=False); st = d["st"]; opt.load_state_dict(d["opt"]); sch.load_state_dict(d["sch"])
        for k in m:
            m[k].load_state_dict(d["m"][k])
        print("continues after epoch", st["epoch"], flush=True)
    tb = SummaryWriter(str(out / "tb" / name), purge_step=st["step"] or None); L = len(dl); total = EP * L; prev_min = st["minutes"]
    print(name, "| data ready", f"{time.time() - t0:.0f} s | updates {total} | adapters {sum(p.numel() for n, p in named if is_ad(n))} | parameters {sum(p.numel() for _, p in named)}", flush=True)

    @torch.no_grad()
    def features(X, lam, bs=600):
        o = {k: [] for k in ("h1", "h2") + HEADS}
        for i in range(0, len(X[1]), bs):
            for k in (1, 2):
                h = encode(m, k, X[k][i:i + bs].float(), lam); o[f"h{k}"].append(h); o[f"r{k}"].append(m[f"proj_r{k}"](h)); o[f"u{k}"].append(m[f"proj_u{k}"](h))
        return {k: torch.cat(v) for k, v in o.items()}

    def geometry(step):
        q = {}
        for pn, lam in PREFS.items():
            if pn not in ("R", "U1", "U2", "C"):
                continue
            Z = features(Xv, lam)
            for k, z in Z.items():
                s = torch.linalg.svdvals(z - z.mean(0)); p = s / s.sum(); q[f"collapse_erank_{pn}/{k}"] = float(torch.exp(-(p * torch.log(p + 1e-12)).sum())); q[f"collapse_mean_cos_{pn}/{k}"] = float(F.cosine_similarity(z, z.mean(0)[None]).mean())
                q[f"collapse_dead_{pn}/{k}"] = float((z.std(0) < 1e-4).sum())
            q[f"val_L_R/{pn}"] = float(E.infonce_cross(Z["r1"], Z["r2"]))
        for k, v in q.items():
            tb.add_scalar(k, v, step)
        return q

    def save(path, ep_):
        path.mkdir(parents=True, exist_ok=True)
        for k, v in m.items():                                         # club_1, club_2 = untrained parts of the common loader; no objective uses them
            torch.save(v.state_dict(), path / f"{k}.pth")
        cfg = dict(name=path.name, configuration=a.config, arm="cond", lam=None, loss_weight="lambda", sigma=0.0, seed=a.seed, latent_dim=256, proj_dim=128, head_hidden=None, placement="all", encoder="lora_alexnet", lora_alpha=LORA_ALPHA, lora_rank=LORA_RANK, lora_lr_mult=LORA_LR_MULT, adapter_init="steer",
                  routing="exclusive", schedule="palora", prefs_per_step=len(GRID), active=["R", "U1", "U2"], kernel=a.kernel, rho=Q.RHO, penalties_applied=True, conditioning="continuous", width=Q.WIDTH, equal_head_weights=equal, penalties_start_update=st["start"], first_coefficients=st["first"], last_coefficients=st["coef"], updates=st["step"], epochs=ep_, minutes=st["minutes"], command=" ".join(sys.argv))
        json.dump(cfg, open(path / "config.json", "w"), indent=1); json.dump(st["log"], open(path / "train_log.json", "w")); (path / "DONE").touch()

    for ep in range(st["epoch"], EP):
        gs.manual_seed(a.seed * 100000 + 500 + ep); gl.manual_seed(a.seed * 100000 + 50500 + ep)
        if ep >= EP_R and (ep - EP_R) % EVERY_EP == 0:                 # median squared distances at the centroid, every 10 epochs
            Z = features(Xt, C); sub = np.random.default_rng(0).choice(9600, 3000, replace=False); st["med"] = {k: Q.median_sqdist(Z[k][sub]) for k in HEADS}; st["start"] = st["step"] if st["start"] is None else st["start"]
            for k, v in st["med"].items():
                tb.add_scalar(f"median_sqdist/{k}", v, st["step"])
            print(f"epoch {ep} median squared distances {({k: round(v, 3) for k, v in st['med'].items()})} | removal on since update {st['start']}", flush=True)
        for it, (v1, v2, i, p, xp1, xp2) in enumerate(dl):
            step = st["step"]; to = lambda v: v.to(dev, non_blocking=True); rho = min(1.0, max(0.0, (ep - EP_A + it / L) / RAMP)); mined = rho > 0      # noqa: E731
            x1 = torch.cat([to(v1[0]), to(v1[1])] + ([to(xp1)] if mined else [])); x2 = torch.cat([to(v2[0]), to(v2[1])]); i, p = to(i), to(p)
            R1, R2 = reference(m, x1[:2 * E.B], torch.cat([x2, to(xp2)]) if mined else x2); R2, R2p = R2[:2 * E.B], R2[2 * E.B:]
            for b, R in zip(st["buf"], (R1, R2)):
                b.append(R); del b[:-8]
            if mined and (st["s"] is None or step % E.CAL == 0):
                st["s"] = (E.calibrate(st["buf"][1]), E.calibrate(st["buf"][0]))
            ctx = dict(rho=rho, s=st["s"], R2=R2, R2p=R2p, i=i, p=p, w2=E.kernel(R1, st["s"][1]) if mined else None, kernel=a.kernel, im=torch.cat([i, i]))
            on = st["start"] is not None; since = step - st["start"] if on else -1; coef, ramp = dict(E={}, H={}), 0.0
            if on:
                ctx |= dict(nb={1: Q.neighbours(R2, ctx["im"], st["med"]["r2"]), 2: Q.neighbours(R1, ctx["im"], st["med"]["r1"])}, med=st["med"])
                if since >= NCAL and (since - NCAL) % RECAL == 0:      # numbers only: no gradient passes through the coefficient
                    n_ = NCAL if since == NCAL else RECAL // MEAS
                    for w_ in "EH":
                        for k in HEADS:
                            q_ = w_, k; st["coef"][w_][k] = Q.coefficient(st["ga"][q_][-n_:], st["gr"][q_][-n_:], st["coef"][w_].get(k), st["first"][w_].get(k)); st["first"][w_].setdefault(k, st["coef"][w_][k])
                ramp = min(1.0, max(0.0, (since - NCAL + 1) / (RAMP * L))) if since >= NCAL else 0.0
                coef = {w_: {k: ramp * v for k, v in st["coef"][w_].items()} for w_ in "EH"}
            meas = {} if on and (since < NCAL or step % MEAS == 0) else None; detail = {} if on and since >= NCAL and step % 50 == 0 else None
            opt.zero_grad(set_to_none=True); prefs = schedule_prefs("palora", GRID, step, total)
            q = accumulate(m, groups, prefs, x1, x2, ctx, coef["E"], coef["H"], on, equal, meas, detail)
            if not all(math.isfinite(v) for v in q.values()):
                raise RuntimeError(f"non-finite loss at update {step}: {q}")
            if meas:
                for k in HEADS:
                    for w_ in "EH":
                        st["ga"].setdefault((w_, k), []).append(meas[f"{w_}/acq/{k}"]); st["gr"].setdefault((w_, k), []).append(meas[f"{w_}/rem/{k}"]); del st["ga"][w_, k][:-50], st["gr"][w_, k][:-50]
            if step % 10 == 0:
                info = {f"loss_weighted/L_{o}": q[o] for o in ("R", "U1", "U2")} | {f"penalty/{k}": q[f"D_{k}"] / q[f"w_{k}"] for k in HEADS if f"D_{k}" in q} | {"schedule/conditional_ramp": rho, "schedule/removal_ramp": ramp, "schedule/lr": opt.param_groups[0]["lr"]}
                info |= {f"coefficient_{n_}/{k}": v for w_, n_ in (("E", "encoder"), ("H", "head")) for k, v in coef[w_].items()} | ({f"removal_over_acquisition_head/{k}": coef["H"].get(k, 0.0) * meas[f"H/rem/{k}"] / meas[f"H/acq/{k}"] for k in HEADS} if meas else {})
                if on and step % 50 == 0:
                    info |= conflicts(m, groups, x1, x2, ctx, coef["E"]); y_ = inside[ctx["im"]]
                    info |= {f"conditioning_effective_neighbours/M{k}": float((1 / (n_ ** 2).sum(1)).mean()) for k, n_ in ctx["nb"].items()} | {f"LOG_ONLY_weight_on_same_shape/M{k}": float((n_ * (y_[:, None] == y_[None])).sum(1).mean()) for k, n_ in ctx["nb"].items()}
                for k, v in info.items():
                    tb.add_scalar(k, v, step)
                for (k, ip), d in (detail or {}).items():             # removal strength at each active preference
                    pn = ip if ip == "centroid" else "grid_" + "_".join(f"{v:g}" for v in GRID[ip])
                    for n_ in ("head_ratio", "encoder_ratio", "penalty"):
                        if n_ in d:
                            tb.add_scalar(f"per_preference_{n_}_{k}/{pn}", d[n_], step)
                    st["log"].append(dict(kind="preference", step=step, head=k, preference=pn, weights=list(C if ip == "centroid" else map(float, prefs[ip])), **{n_: float(f"{v:.5g}") for n_, v in d.items()}))
                st["log"].append(dict(kind="step", step=step, epoch=ep, **{k: float(f"{v:.5g}") for k, v in info.items()}))
            opt.step(); st["step"] += 1
        sch.step(); st["epoch"] = ep + 1
        if (ep + 1) % 10 == 0 or ep + 1 == EP or a.test_epochs:
            geo = geometry(st["step"]); st["log"].append(dict(kind="geometry", step=st["step"], epoch=ep + 1, **geo)); st["minutes"] = prev_min + (time.time() - t0) / 60
            print(f"epoch {ep + 1} update {st['step']} losses {({k: round(q[k], 3) for k in ('R', 'U1', 'U2')})} penalties {({k: round(q[f'D_{k}'] / q[f'w_{k}'], 3) for k in HEADS if f'D_{k}' in q})} head coefficients {({k: round(v, 3) for k, v in coef['H'].items()})} ({st['minutes']:.1f} min)", flush=True)
            cn = next((e for e in reversed(st["log"]) if e["kind"] == "step" and "conditioning_effective_neighbours/M1" in e), None)
            if cn:
                print("  conditioning: effective neighbours of 254 for M1, M2:", *(round(cn[f"conditioning_effective_neighbours/M{k}"]) for k in (1, 2)), "| weight on the same shape (label, display only):", *(round(cn[f"LOG_ONLY_weight_on_same_shape/M{k}"], 2) for k in (1, 2)), flush=True)
            lv = probe(lambda X, lam: features(X, lam), PREFS); print(live.show(lv), flush=True); st["log"].append(dict(kind="live", step=st["step"], epoch=ep + 1, **lv))
            for k, v in lv.items():
                tb.add_scalar(f"live_{k}", v, st["step"])
            if ep + 1 in SNAP:
                save(root / "checkpoints" / f"{name}_ep{ep + 1}", ep + 1)
            if ep + 1 < EP:                                            # written whole, then renamed
                torch.save(dict(m={k: v.state_dict() for k, v in m.items()}, opt=opt.state_dict(), sch=sch.state_dict(), st=st), ck / "state.tmp"); os.replace(ck / "state.tmp", ck / "state.pt")
    save(ck, EP); tb.close(); (ck / "state.pt").unlink(missing_ok=True); print("DONE", name, f"{st['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
