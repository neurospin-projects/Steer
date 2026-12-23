"""steer_exp50: end-to-end STEER with label-free removal inside the three objectives.  Protocol: STEER_EXP50_protocol_*.md
model       Exp27 D conditioning (rank-4 R and U adapters in conv1-5 and the last layer of each AlexNet), encoders 256, four heads 256 -> 256 -> 128 (Exp48 F). From scratch, everything trainable
objective   mean over the 15 PaLoRA-annealed preferences of  l_R L_R + l_U1 L_U1 + l_U2 L_U2,   L_R = cross InfoNCE + a1 D_W(r1) + a2 D_W(r2),   L_Ui = conditional SimCLR (u1: + mined partner) + b_i D_B(u_i)
routing     exclusive (Exp27 D): L_R -> bases, R adapters, r1, r2;  L_U1 -> base M1, U adapters M1, u1;  L_U2 -> base M2, U adapters M2, u2.  A penalty follows the objective it belongs to
schedule    epochs 1-30 ordinary SimCLR; 31-40 conditional negatives and mined partner ramp in (Exp48 F);  from 40: groups refreshed every 10 epochs; penalties start at the first refresh where the
            groups of r1 and of r2 agree (same K and adjusted Rand index >= 0.8, no labels; wrong groups would confirm themselves), after 20 calibration updates, and ramp in over 10 epochs
detached r  negative weights and groups both use r of the OTHER modality at the CENTROID: the same for all 15 preferences
A = penalties measured but not applied;  B = applied.  Everything else, including all random streams, is identical
    python3 steer_v2/steer_exp50/train50.py --config B        (an interrupted run continues from its last saved epoch)"""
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
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp48_conditional"), os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark")]
import train48 as E                                                # noqa: E402
import removal as Q                                                # noqa: E402
from common import build, schedule_prefs, mix, trunk, head, DATA, PREFS, LORA_RANK, LORA_ALPHA, LORA_LR_MULT      # noqa: E402

T = E.T; HEADS = ("r1", "r2", "u1", "u2"); NETS = E.NETS; GRID = T.GRID; C = PREFS["C"]
EP, EP_A, RAMP, EVERY_EP, ARI_MIN = 200, 30, 10, 10, 0.8            # epochs
NCAL, MEAS, RECAL = 20, 5, 50                                       # updates


def make(seed, dev):
    E.set_seed(seed); return build("cond", dev, 256, 128, placement="all", lora_alpha=LORA_ALPHA, adapter_init="steer", seed=seed)


def encode(m, k, x, lam):
    return head(m[f"enc_m{k}"], trunk(m[f"enc_m{k}"], x), *mix(lam)[k - 1])


@torch.no_grad()
def reference(m, x1, x2):
    """detached shared representations at the centroid; x1, x2 = [view a; view b (; partner)]"""
    return m["proj_r1"](encode(m, 1, x1, C)), m["proj_r2"](encode(m, 2, x2, C))


def terms(m, x1, x2, lam, ctx, need_pen):
    """acquisition terms and penalties of one preference. x1 = [a; b (; partner)] of M1, x2 = [a; b] of M2. Objectives with zero weight are skipped (their gradient is zero)."""
    n = E.B if ctx.get("n") is None else ctx["n"]; acq, pen, z = {}, {}, {}
    on = {"R": lam[0] > 0, "U1": lam[1] > 0, "U2": lam[2] > 0}; h = {}
    if on["R"] or on["U1"]:
        h[1] = encode(m, 1, x1 if on["U1"] else x1[:2 * n] if need_pen else x1[:n], lam)
    if on["R"] or on["U2"]:
        h[2] = encode(m, 2, x2 if on["U2"] or need_pen else x2[:n], lam)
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
            pen[k] = Q.penalty(v, ctx["g"][int(k[1])], ctx["im"], ctx["med"][k], ctx["kernel"], Q.KIND[k])[0]
    return acq, pen


OF = {"r1": "R", "r2": "R", "u1": "U1", "u2": "U2"}


def accumulate(m, groups, prefs, x1, x2, ctx, coef, need_pen, meas=None):
    """adds the routed gradient of the whole objective to .grad, one preference at a time. meas: dict filled with the norms of the summed head gradients of acquisition and removal."""
    tot, mg = {}, {}
    for lam in prefs:
        acq, pen = terms(m, x1, x2, lam, ctx, need_pen); w = dict(zip(("R", "U1", "U2"), lam))
        if meas is not None:
            for k, p in pen.items():
                ps = list(m[f"proj_{k}"].parameters())
                for nm, l_ in (("acq", acq[OF[k]]), ("rem", p)):
                    g = torch.cat([t.flatten() for t in torch.autograd.grad(w[OF[k]] / len(prefs) * l_, ps, retain_graph=True)]); mg[nm, k] = mg.get((nm, k), 0) + g
        names = list(acq)
        for j, o in enumerate(names):
            extra = [coef[k] * p for k, p in pen.items() if OF[k] == o and coef.get(k)]; loss = w[o] / len(prefs) * (acq[o] + sum(extra))
            for q, g in zip(groups[o], torch.autograd.grad(loss, groups[o], retain_graph=j < len(names) - 1, allow_unused=True)):
                if g is not None:
                    q.grad = g.clone() if q.grad is None else q.grad + g
            tot[o] = tot.get(o, 0) + w[o] / len(prefs) * acq[o].detach()
        for k, p in pen.items():
            tot[f"D_{k}"] = tot.get(f"D_{k}", 0) + p.detach() * w[OF[k]] / len(prefs); tot[f"w_{k}"] = tot.get(f"w_{k}", 0) + w[OF[k]] / len(prefs)
    if meas is not None:
        meas.update({f"{nm}/{k}": float(v.norm()) for (nm, k), v in mg.items()})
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


def recover(R1, R2):
    """label-free groups of every training pair: k-means, K by the silhouette (Exp48DIAG). Key k = groups used by the heads of modality k, found in r of the OTHER modality."""
    from sklearn.metrics import adjusted_rand_score
    from diag48 import groups as kmeans
    G, info = {}, {}
    for k, R in ((1, R2), (2, R1)):
        M, K, sil = kmeans(R.cpu().numpy(), 0); G[k] = M[K].labels_.astype(np.int64); info[f"K_for_{k}"] = K; info[f"silhouette_for_{k}"] = sil[K]; info[f"smallest_for_{k}"] = int(np.bincount(G[k]).min())
    info["agreement_r1_r2"] = float(adjusted_rand_score(G[1], G[2])); return G, info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", choices=["A", "B"], required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--kernel", choices=["combo", "gauss"], default="combo")
    ap.add_argument("--workers", type=int, default=11); ap.add_argument("--tag", default=""); ap.add_argument("--test-epochs", type=int, default=0, help="TEST ONLY: compress the schedule to this many epochs and force the activation"); a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    from sklearn.metrics import adjusted_rand_score
    from probe_encoders import Imgs
    global EP, EP_A, RAMP, EVERY_EP, ARI_MIN
    if a.test_epochs:
        EP, EP_A, RAMP, EVERY_EP, ARI_MIN = a.test_epochs, 1, 1, 1, -2.0
    EP_R = EP_A + RAMP; dev, t0 = "cuda", time.time(); root = E.PHASES["exp29"].parent; name = f"steer_exp50{a.tag}_{a.config}_s{a.seed}"; ck = root / "checkpoints" / name; out = root / "steer_exp50"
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
    val = json.load(open(os.path.join(DATA, "metadata.json")))[E.N_TRAIN:E.N_TRAIN + 200]; Xv = {k: load(val, k).float() for k in (1, 2)}; Xt = {k: load(ds.records, k) for k in (1, 2)}      # un-augmented training images, for the groups
    shape = np.array([r["R"] for r in ds.records])                   # LOGGED ONLY (quality of the groups); never enters the training
    st = dict(epoch=0, step=0, buf=([], []), s=None, G=None, med=None, start=None, coef={}, first={}, ga={}, gr={}, log=[], minutes=0.0)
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

    for ep in range(st["epoch"], EP):
        gs.manual_seed(a.seed * 100000 + 500 + ep); gl.manual_seed(a.seed * 100000 + 50500 + ep)
        if ep >= EP_R and (ep - EP_R) % EVERY_EP == 0:                 # recover / refresh the groups
            Z = features(Xt, C); old = st["G"]; G, info = recover(Z["r1"], Z["r2"]); st["G"] = G; sub = np.random.default_rng(0).choice(9600, 3000, replace=False); st["med"] = {k: Q.median_sqdist(Z[k][sub]) for k in HEADS}
            info |= {f"stability_{k}": float(adjusted_rand_score(old[k], G[k])) for k in (1, 2) if old} | {f"LOG_ONLY_agreement_with_true_shape_{k}": float(adjusted_rand_score(shape, G[k])) for k in (1, 2)} | {f"median_sqdist_{k}": v for k, v in st["med"].items()}
            if st["start"] is None and info["agreement_r1_r2"] >= ARI_MIN and (info["K_for_1"] == info["K_for_2"] or a.test_epochs):
                st["start"] = st["step"]
            for k, v in info.items():
                tb.add_scalar(f"groups/{k}", v, st["step"])
            st["log"].append(dict(kind="groups", epoch=ep, step=st["step"], active=st["start"] is not None, **info)); print(f"epoch {ep} groups {({k: round(v, 3) for k, v in info.items()})} penalties {'on since update ' + str(st['start']) if st['start'] is not None else 'waiting'}", flush=True)
        for it, (v1, v2, i, p, xp1, xp2) in enumerate(dl):
            step = st["step"]; to = lambda v: v.to(dev, non_blocking=True); rho = min(1.0, max(0.0, (ep - EP_A + it / L) / RAMP)); mined = rho > 0      # noqa: E731
            x1 = torch.cat([to(v1[0]), to(v1[1])] + ([to(xp1)] if mined else [])); x2 = torch.cat([to(v2[0]), to(v2[1])]); i, p = to(i), to(p)
            R1, R2 = reference(m, x1[:2 * E.B], torch.cat([x2, to(xp2)]) if mined else x2); R2, R2p = R2[:2 * E.B], R2[2 * E.B:]
            for b, R in zip(st["buf"], (R1, R2)):
                b.append(R); del b[:-8]
            if mined and (st["s"] is None or step % E.CAL == 0):
                st["s"] = (E.calibrate(st["buf"][1]), E.calibrate(st["buf"][0]))
            ctx = dict(rho=rho, s=st["s"], R2=R2, R2p=R2p, i=i, p=p, w2=E.kernel(R1, st["s"][1]) if mined else None, kernel=a.kernel, im=torch.cat([i, i]))
            on = st["start"] is not None; since = step - st["start"] if on else -1; coef, ramp = {}, 0.0
            if on:
                ctx |= dict(g={k: torch.as_tensor(st["G"][k], device=dev)[i].repeat(2) for k in (1, 2)}, med=st["med"])
                if since >= NCAL and (since - NCAL) % RECAL == 0:      # numbers only: no gradient passes through the coefficient
                    for k in HEADS:
                        n_ = NCAL if since == NCAL else RECAL // MEAS; st["coef"][k] = Q.coefficient(st["ga"][k][-n_:], st["gr"][k][-n_:], st["coef"].get(k), st["first"].get(k)); st["first"].setdefault(k, st["coef"][k])
                ramp = min(1.0, max(0.0, (since - NCAL + 1) / (RAMP * L))) if since >= NCAL else 0.0
                coef = {k: ramp * v for k, v in st["coef"].items()}
            meas = {} if on and (since < NCAL or step % MEAS == 0) else None; applied = coef if a.config == "B" else {}
            opt.zero_grad(set_to_none=True); prefs = schedule_prefs("palora", GRID, step, total)
            q = accumulate(m, groups, prefs, x1, x2, ctx, applied, on and (a.config == "B" or meas is not None), meas)
            if not all(math.isfinite(v) for v in q.values()):
                raise RuntimeError(f"non-finite loss at update {step}: {q}")
            if meas:
                for k in HEADS:
                    st["ga"].setdefault(k, []).append(meas[f"acq/{k}"]); st["gr"].setdefault(k, []).append(meas[f"rem/{k}"]); del st["ga"][k][:-50], st["gr"][k][:-50]
            if step % 10 == 0:
                info = {f"loss_weighted/L_{o}": q[o] for o in ("R", "U1", "U2")} | {f"penalty/{k}": q[f"D_{k}"] / q[f"w_{k}"] for k in HEADS if f"D_{k}" in q} | {"schedule/conditional_ramp": rho, "schedule/removal_ramp": ramp, "schedule/lr": opt.param_groups[0]["lr"]}
                info |= {f"coefficient/{k}": v for k, v in coef.items()} | ({f"removal_over_acquisition_head/{k}": coef.get(k, 0.0) * meas[f"rem/{k}"] / meas[f"acq/{k}"] for k in HEADS} if meas else {})
                if on and step % 50 == 0:
                    info |= conflicts(m, groups, x1, x2, ctx, coef)
                for k, v in info.items():
                    tb.add_scalar(k, v, step)
                st["log"].append(dict(kind="step", step=step, epoch=ep, **{k: float(f"{v:.5g}") for k, v in info.items()}))
            opt.step(); st["step"] += 1
        sch.step(); st["epoch"] = ep + 1
        if (ep + 1) % 10 == 0 or ep + 1 == EP or a.test_epochs:
            geo = geometry(st["step"]); st["log"].append(dict(kind="geometry", step=st["step"], epoch=ep + 1, **geo)); st["minutes"] = prev_min + (time.time() - t0) / 60
            print(f"epoch {ep + 1} update {st['step']} losses {({k: round(q[k], 3) for k in ('R', 'U1', 'U2')})} penalties {({k: round(q[f'D_{k}'] / q[f'w_{k}'], 3) for k in HEADS if f'D_{k}' in q})} coefficients {({k: round(v, 3) for k, v in coef.items()})} ({st['minutes']:.1f} min)", flush=True)
            if ep + 1 < EP:                                            # written whole, then renamed
                torch.save(dict(m={k: v.state_dict() for k, v in m.items()}, opt=opt.state_dict(), sch=sch.state_dict(), st=st), ck / "state.tmp"); os.replace(ck / "state.tmp", ck / "state.pt")
    for k, v in m.items():                                             # club_1, club_2 = untrained parts of the common loader; no objective uses them
        torch.save(v.state_dict(), ck / f"{k}.pth")
    cfg = dict(name=name, configuration=a.config, arm="cond", lam=None, loss_weight="lambda", sigma=0.0, seed=a.seed, latent_dim=256, proj_dim=128, head_hidden=None, placement="all", encoder="lora_alexnet", lora_alpha=LORA_ALPHA, lora_rank=LORA_RANK, lora_lr_mult=LORA_LR_MULT, adapter_init="steer",
               routing="exclusive", schedule="palora", prefs_per_step=len(GRID), active=["R", "U1", "U2"], kernel=a.kernel, rho=Q.RHO, penalties_applied=a.config == "B", penalties_start_update=st["start"], first_coefficients=st["first"], last_coefficients=st["coef"], updates=st["step"], epochs=EP, minutes=st["minutes"], command=" ".join(sys.argv))
    json.dump(cfg, open(ck / "config.json", "w"), indent=1); json.dump(st["log"], open(ck / "train_log.json", "w")); tb.close(); (ck / "DONE").touch(); (ck / "state.pt").unlink(missing_ok=True); print("DONE", name, f"{st['minutes']:.1f} min", "" if st["start"] is not None else "WARNING: the groups never agreed, so no penalty was ever active", flush=True)


if __name__ == "__main__":
    main()
