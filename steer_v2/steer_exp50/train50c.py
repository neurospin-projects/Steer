"""steer_exp50 C and D on Trifeature.   Protocol: STEER_EXP50_CD_protocol_*.md      (A and B: train50.py, unchanged)
C = B with one change: the removal is conditioned continuously on r of the other modality (conditional.py), not on k-means groups. It starts at epoch 40, where the penalties of A and B started
D = C with one change: each HEAD receives its own objective (acquisition + coefficient x removal) with the same weight at every sampled preference where its weight is not exactly zero. The total weight per update is that
    of C.  The ENCODERS keep the preference-weighted objective of C.  Two coefficients per head by the same rule: from preference-weighted head gradients (encoder, as in C) and from the equal-weight ones (head)
E = C with one change: the COMPLETE objective of each unique head (acquisition + removal) is multiplied by a detached scalar eta_i, the same at all preferences. eta_i = median |grad L_R| / median |grad L_Ui| of the acquisition terms on the
    shared base of encoder i (no adapters), at the centroid, no labels. eta = 1 for 20 updates, then recomputed every 50 from the last 10 measurements (one every 5 updates), changed by at most x2, always within [1/4, 4]
AN, CN = A and C with one change: no exclusive routing. Each objective updates every encoder parameter it reaches (shared base, R adapters, U adapters), as in ordinary backpropagation; the heads keep their own objective.  Protocol: STEER_EXP50_NR_protocol_*.md
    C1 = C with one change: adapter learning rate x1 instead of x10. It equals steer_exp50_lr A1 until the removal starts, so it continues from the complete state A1 saved at epoch 30 (read only).  Protocol: STEER_EXP50_C1_protocol_*.md
    AN has no removal (penalties are measured for the logs only). Both add read-only probes and gradient norms during the first 40 epochs
Model, acquisition, mining, routing, 15 PaLoRA preferences, kernel, balancing, optimiser, schedule, seeds and number of loader workers are those of B
    python3 steer_v2/steer_exp50/train50c.py --config C        (an interrupted run continues from its last saved state)"""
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
import conditional as Q                                            # noqa: E402
import monitor50 as MO                                             # noqa: E402
from train50 import make, encode, reference                        # noqa: E402
from common import schedule_prefs, DATA, PREFS, LORA_RANK, LORA_ALPHA, LORA_LR_MULT      # noqa: E402

T = E.T; HEADS = ("r1", "r2", "u1", "u2"); NETS = E.NETS; GRID = T.GRID; C = PREFS["C"]
OF = {"r1": "R", "r2": "R", "u1": "U1", "u2": "U2"}
EP, EP_A, RAMP, EVERY_EP = 200, 30, 10, 10                         # epochs
NCAL, MEAS, RECAL = 20, 5, 50                                       # updates
ETA_MAX, ETA_KEEP = 4.0, 10                                         # E: bounds [1/4, 4]; measurements in the median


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
            pen[k] = Q.penalty(v, ctx["nb"][int(k[1])], ctx["im"], ctx["med"][k], ctx["kernel"], Q.KIND[k])[0]
    return acq, pen


def split(m, groups):
    """per objective: its encoder parameters and its head parameters (together exactly the routing group of Exp27 D)"""
    hd = {o: [p for k in HEADS if OF[k] == o for p in m[f"proj_{k}"].parameters()] for o in groups}; ids = {o: {id(p) for p in v} for o, v in hd.items()}
    return {o: [p for p in v if id(p) not in ids[o]] for o, v in groups.items()}, hd


def free_groups(m):
    """no routing: all parameters of the encoders that an objective reaches, and its own heads"""
    e, h = ({k: list(m[f"{t}{k}"].parameters()) for k in q} for t, q in (("enc_m", (1, 2)), ("proj_", HEADS)))
    return {"R": e[1] + e[2] + h["r1"] + h["r2"], "U1": e[1] + h["u1"], "U2": e[2] + h["u2"]}


def _add(ps, gs):
    for q, g in zip(ps, gs):
        if g is not None:
            q.grad = g.clone() if q.grad is None else q.grad + g


flat = lambda gs: torch.cat([g.flatten() for g in gs if g is not None]).double()      # noqa: E731


def accumulate(m, groups, prefs, x1, x2, ctx, cE, cH, need_pen, equal, meas=None, detail=None, shadow=None, eta=None):
    """adds the routed gradient to .grad, one preference at a time.   encoder: l_o / N (acq_o + sum cE D), always.   heads: the same with cH (C), or w_o (acq_o + sum cH D) at each of the n_o preferences with l_o > 0 (D),
    w_o = (sum of l_o / N) / n_o, so that the total weight is that of C.
    meas: norms of the summed head gradients of acquisition and removal, "E" preference-weighted, "H" with the head weights.   detail: removal strength at each active preference (index in GRID)
    shadow: list filled with the head gradients the preference-weighted objective would give (only for gradient clipping on real data)"""
    eta = eta or {}; enc, hd = split(m, groups); N, tot, mg, sh = len(prefs), {}, {}, {}; even = {o: sum(l_[j] for l_ in prefs) / N / max(1, sum(l_[j] > 0 for l_ in prefs)) for j, o in enumerate(("R", "U1", "U2"))}
    for ip, lam in enumerate(prefs):
        acq, pen = terms(m, x1, x2, lam, ctx, need_pen); w = dict(zip(("R", "U1", "U2"), lam)); w0 = {o: w[o] / N for o in acq}; wE = {o: v * eta[o] if o in eta else v for o, v in w0.items()}; wH = {o: v * eta[o] if o in eta else v for o, v in even.items()} if equal else wE      # eta (E only) multiplies acquisition and removal together
        if meas is not None or detail is not None:
            for k, p in pen.items():
                o = OF[k]; ps = list(m[f"proj_{k}"].parameters()); ga, gr = (flat(torch.autograd.grad(l_, ps, retain_graph=True)) for l_ in (acq[o], p))
                if meas is not None:
                    for nm, g in (("acq", ga), ("rem", gr)):
                        mg["E", nm, k] = mg.get(("E", nm, k), 0) + wE[o] * g; mg["H", nm, k] = mg.get(("H", nm, k), 0) + wH[o] * g
                if detail is not None:
                    c = cH.get(k, 0.0); ea, er = (flat(torch.autograd.grad(l_, enc[o], retain_graph=True, allow_unused=True, materialize_grads=True)) for l_ in (acq[o], p))
                    detail[k, ip] = dict(penalty=float(p), head_ratio=c * float(gr.norm() / (ga.norm() + 1e-12)), head_removal_applied=wH[o] * c * float(gr.norm()), head_acquisition_applied=wH[o] * float(ga.norm()), head_cos=float(F.cosine_similarity(ga, gr, 0)),
                                         encoder_ratio=cE.get(k, 0.0) * float(er.norm() / (ea.norm() + 1e-12)), encoder_removal_applied=wE[o] * cE.get(k, 0.0) * float(er.norm()), encoder_cos=float(F.cosine_similarity(ea, er, 0)))
        for j, o in enumerate(acq):
            mine = [k for k in pen if OF[k] == o]; lE = acq[o] + sum(cE[k] * pen[k] for k in mine if cE.get(k)); more = j < len(acq) - 1
            if not equal:                                            # C: one backward pass, the step of B
                g = torch.autograd.grad(wE[o] * lE, enc[o] + hd[o], retain_graph=more, allow_unused=True); _add(enc[o] + hd[o], g)
            else:
                lH = acq[o] + sum(cH[k] * pen[k] for k in mine if cH.get(k)); g = torch.autograd.grad(wE[o] * lE, enc[o] + (hd[o] if shadow is not None else []), retain_graph=True, allow_unused=True); _add(enc[o], g[:len(enc[o])])
                if shadow is not None:
                    sh[o] = [x + y for x, y in zip(sh[o], g[len(enc[o]):])] if o in sh else list(g[len(enc[o]):])
                _add(hd[o], torch.autograd.grad(wH[o] * lH, hd[o], retain_graph=more))
            tot[o] = tot.get(o, 0) + w0[o] * acq[o].detach()      # logged without eta
        for k, p in pen.items():
            tot[f"D_{k}"] = tot.get(f"D_{k}", 0) + p.detach() * w0[OF[k]]; tot[f"w_{k}"] = tot.get(f"w_{k}", 0) + w0[OF[k]]
    if meas is not None:
        meas.update({f"{s_}/{nm}/{k}": float(v.norm()) for (s_, nm, k), v in mg.items()})
    if shadow is not None:
        shadow += [g for v in sh.values() for g in v]
    return {k: float(v) for k, v in tot.items()}


def base_norms(m, x1, x2, ctx):
    """E: norms of the acquisition gradients of L_R and L_Ui on the shared base of encoder i, at the centroid, not weighted; and their cosine"""
    acq, _ = terms(m, x1, x2, C, ctx, False); o = {}
    for k in (1, 2):
        ps = [p for n, p in m[f"enc_m{k}"].named_parameters() if not any(a in n for a in ("A_r", "B_r", "A_u", "B_u"))]; gr, gu = (flat(torch.autograd.grad(acq[q], ps, retain_graph=True, allow_unused=True, materialize_grads=True)) for q in ("R", f"U{k}")); o[k] = float(gr.norm()), float(gu.norm()), float(F.cosine_similarity(gr, gu, 0))
    return o


def family_norms(m, x1, x2, ctx):
    """read-only, acquisition at the centroid, not weighted: gradient norms of L_R and L_Ui and their cosine on the base, the R adapters and the U adapters of encoder i (whether or not the routing uses them)"""
    acq, _ = terms(m, x1, x2, C, ctx, False); o = {}
    for k in (1, 2):
        P = dict(m[f"enc_m{k}"].named_parameters()); ad = {"R_adapters": ("A_r", "B_r"), "U_adapters": ("A_u", "B_u")}; fam = {f: [p for n, p in P.items() if any(a in n for a in q)] for f, q in ad.items()}; fam["base"] = [p for n, p in P.items() if not any(a in n for q in ad.values() for a in q)]
        for f, ps in fam.items():
            gr, gu = (flat(torch.autograd.grad(acq[q], ps, retain_graph=True, allow_unused=True, materialize_grads=True)) for q in ("R", f"U{k}")); o |= {f"gradient_centroid_{f}/LR_M{k}": float(gr.norm()), f"gradient_centroid_{f}/LU_M{k}": float(gu.norm()), f"gradient_centroid_{f}/cos_M{k}": float(F.cosine_similarity(gr, gu, 0))}
    return o


def new_eta(norms, old=1.0):
    """median |L_R| / median |L_Ui|, at most x2 from the last value, within [1/4, 4]"""
    e = float(np.median([q[0] for q in norms])) / (float(np.median([q[1] for q in norms])) + 1e-8); return float(np.clip(np.clip(e, old / 2, old * 2), 1 / ETA_MAX, ETA_MAX))


def watch(nb, ctx, z, n, gen):
    """label-free quality of the neighbourhoods, and the penalties of the four heads at the centroid with true and with shuffled references"""
    o = {f"neighbourhood/{k}": v for k, v in Q.quality(nb, n).items()}
    for k, v in z.items():
        p = nb[int(k[1])]; o[f"penalty_centroid/{k}"] = float(Q.penalty(v, p, ctx["im"], ctx["med"][k], ctx["kernel"], Q.KIND[k])[0]); o[f"penalty_centroid_shuffled/{k}"] = float(np.mean([float(Q.penalty(v, Q.shuffled(p, n, gen), ctx["im"], ctx["med"][k], ctx["kernel"], Q.KIND[k])[0]) for _ in range(10)]))
    return o


def per_preference(detail, prefs):
    """rows for the log and for TensorBoard / CSV"""
    rows, info = [], {}
    for (k, ip), d in detail.items():
        pn = "_".join(f"{v:g}" for v in GRID[ip]); rows.append(dict(head=k, preference=pn, weights=[float(v) for v in prefs[ip]], **{n_: float(f"{v:.5g}") for n_, v in d.items()})); info |= {f"per_preference_{n_}_{k}/{pn}": d[n_] for n_ in ("head_ratio", "encoder_ratio", "penalty")}
    return rows, info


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


def branch(path, m, opt, sch, st, steps):
    """C1: takes over the complete state saved by A1 (weights, optimiser, scheduler, calibration buffers, log, random states). Loading is strict: anything missing or left over is an error"""
    d = torch.load(path, map_location="cuda", weights_only=False); a1 = d["st"]; assert set(a1) == {"epoch", "step", "buf", "s", "log", "minutes"} and set(d["m"]) == set(m) and a1["step"] == steps and a1["epoch"] == d["sch"]["last_epoch"], "not the expected state of A1"
    g, h = d["opt"]["param_groups"], opt.state_dict()["param_groups"]; assert [{k: v for k, v in q.items() if k != "lr"} for q in g] == [{k: v for k, v in q.items() if k != "lr"} for q in h] and d["sch"]["T_max"] == sch.T_max, "optimiser or schedule differ"
    for k in m:
        m[k].load_state_dict(d["m"][k])
    opt.load_state_dict(d["opt"]); sch.load_state_dict(d["sch"]); st.update(a1); r = d["rng"]
    random.setstate(r["python"]); np.random.set_state(r["numpy"]); torch.set_rng_state(r["torch"].cpu()); torch.cuda.set_rng_state_all([q.cpu() for q in r["cuda"]]); print("branched from", path, "after epoch", st["epoch"], "update", st["step"], flush=True)


def same_as(ck, m):
    """largest difference between the present weights and a saved snapshot"""
    return max(float((v.float() - w.to(v.device).float()).abs().max()) for k in NETS for v, w in zip(m[k].state_dict().values(), torch.load(ck / f"{k}.pth", map_location="cpu", weights_only=True).values()))


def sizes(m, Xv):
    """C1, read-only: per layer, encoder and vertex, the median activation norm (final = encoder output before normalisation) and the adapter-to-base weight ratio; CKA of the encoder between vertices"""
    sys.path.insert(0, os.path.join(HERE, "..", "steer_exp50_lr")); import measure50f as ME      # noqa: E702
    o, H = {}, {}
    with torch.no_grad():
        for p in ("C", "R", "U1", "U2"):
            lam = PREFS[p]
            for k in (1, 2):
                for ly, z in ME.layers(m[f"enc_m{k}"], Xv[k], (lam[0], lam[k])):
                    o[f"size/{p}_M{k}_{ly}"] = float(z.norm(dim=1).median())
                H[p, k] = encode(m, k, Xv[k], lam)
            for (mm, ly), (b, d) in ME.Y.effective(m, lam).items():
                o[f"adapter_over_base/{p}_{mm}_{ly}"] = float(sum(d.values()).norm() / b.norm()) if d else 0.0
        for k in (1, 2):
            o |= {f"cka/h{k}_{p}_{q}": MO.cka(H[p, k], H[q, k]) for p, q in (("C", "R"), ("C", "U1"), ("C", "U2"), ("R", "U1"), ("R", "U2"), ("U1", "U2"))}
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", choices=["C", "D", "E", "AN", "CN", "C1"], required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--kernel", choices=["combo", "gauss"], default="combo")
    ap.add_argument("--workers", type=int, default=20, help="20 as in A and B: the augmentations depend on it"); ap.add_argument("--tag", default=""); ap.add_argument("--test-epochs", type=int, default=0, help="TEST ONLY: compress the schedule to this many epochs"); ap.add_argument("--branch", default="", help="C1: run folder of A1 (default steer_exp50_lr_A1_s<seed>), or scratch"); a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    from probe_encoders import Imgs
    global EP, EP_A, RAMP, EVERY_EP
    if a.test_epochs:
        EP, EP_A, RAMP, EVERY_EP = a.test_epochs, 1, 1, 1
    EP_R = EP_A + RAMP; dev, t0 = "cuda", time.time(); root = E.PHASES["exp29"].parent; name = f"steer_exp50{a.tag}_{a.config}_s{a.seed}"; ck = root / "checkpoints" / name; out = root / "steer_exp50"; equal, balance = a.config == "D", a.config == "E"; free, removal = a.config in ("AN", "CN"), a.config != "AN"; one = a.config == "C1"; mult = 1 if one else LORA_LR_MULT; src = root / "checkpoints" / (a.branch or f"steer_exp50_lr_A1_s{a.seed}")
    if (ck / "DONE").exists():
        print("already trained", name); return
    ck.mkdir(parents=True, exist_ok=True); m = make(a.seed, dev); groups = free_groups(m) if free else T.exclusive_groups(m); is_ad = lambda n: any(s in n for s in T.LORA_KEYS)      # noqa: E731
    named = [(n, p) for k in NETS for n, p in m[k].named_parameters()]
    opt = torch.optim.AdamW([{"params": [p for n, p in named if not is_ad(n)], "lr": 3e-4}, {"params": [p for n, p in named if is_ad(n)], "lr": 3e-4 * mult}], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    ds = E.MinedViews(DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"), np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]); assert len(ds) == 9600
    gs, gl = torch.Generator(), torch.Generator()
    dl = DataLoader(ds, batch_size=E.B, sampler=RandomSampler(ds, num_samples=2400, generator=gs), num_workers=a.workers, pin_memory=True, drop_last=True, generator=gl)
    load = lambda recs, k: torch.cat([x.half() for x in DataLoader(Imgs(DATA, recs, f"M{k}_path"), batch_size=300, num_workers=a.workers)]).to(dev)      # noqa: E731
    val = json.load(open(os.path.join(DATA, "metadata.json")))[E.N_TRAIN:E.N_TRAIN + 200]; Xv = {k: load(val, k).float() for k in (1, 2)}; Xt = {k: load(ds.records, k) for k in (1, 2)}      # un-augmented training images, for the median distances
    probe = MO.TriProbe(DATA, E.N_TRAIN, val, a.workers, dev); inside = torch.as_tensor([r["R"] for r in ds.records], device=dev)      # labels: LOGGED ONLY, never used by the training
    st = dict(epoch=0, step=0, buf=([], []), s=None, med=None, start=None, coef=dict(E={}, H={}), first=dict(E={}, H={}), ga={}, gr={}, log=[], minutes=0.0)
    if (ck / "state.pt").exists():
        d = torch.load(ck / "state.pt", map_location=dev, weights_only=False); st = d["st"]; opt.load_state_dict(d["opt"]); sch.load_state_dict(d["sch"])
        for k in m:
            m[k].load_state_dict(d["m"][k])
        print("continues after epoch", st["epoch"], flush=True)
    elif one and a.branch != "scratch":
        branch(src / "state_ep030.pt", m, opt, sch, st, EP_A * len(dl))
    if balance:
        st.setdefault("eta", {"U1": 1.0, "U2": 1.0}); st.setdefault("norms", {1: [], 2: []})
    tb = SummaryWriter(str(out / "tb" / name), purge_step=st["step"] or None); L = len(dl); total = EP * L; prev_min = st["minutes"]
    tr = MO.Track(tb, str(out / "live" / f"{name}.csv"), st["step"], total, prev_min, t0); evals = MO.eval_epochs(EP, EP_R, RAMP, L, NCAL) | ({e: "early training" for e in range(5, EP_R, 5) if e not in MO.eval_epochs(EP, EP_R, RAMP, L, NCAL)} if free else {}); evals = {e: "C1" for e in (30, 40, 50, 60, 80, 100, 120, 150, 175, 200)} | {EP_R + 1 + NCAL // L: "just after removal starts"} if one else evals; big = [e["size/worst"] for e in st["log"] if "size/worst" in e][:1]; shg = torch.Generator(dev).manual_seed(77)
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
        return q

    def save(path, ep_):
        path.mkdir(parents=True, exist_ok=True)
        for k, v in m.items():                                         # club_1, club_2 = untrained parts of the common loader; no objective uses them
            torch.save(v.state_dict(), path / f"{k}.pth")
        cfg = dict(name=name, configuration=a.config, arm="cond", lam=None, loss_weight="lambda", sigma=0.0, seed=a.seed, latent_dim=256, proj_dim=128, head_hidden=None, placement="all", encoder="lora_alexnet", lora_alpha=LORA_ALPHA, lora_rank=LORA_RANK, lora_lr_mult=mult, adapter_init="steer",
                  routing="none" if free else "exclusive", schedule="palora", prefs_per_step=len(GRID), active=["R", "U1", "U2"], kernel=a.kernel, rho=Q.RHO, penalties_applied=removal, conditioning="continuous", neighbour_fraction=Q.FRAC, equal_head_weights=equal, acquisition_balance=dict(eta=st["eta"], bounds=[1 / ETA_MAX, ETA_MAX]) if balance else None, penalties_start_update=st["start"], first_coefficients=st["first"], last_coefficients=st["coef"], updates=st["step"], epochs=ep_, minutes=st["minutes"], command=" ".join(sys.argv))
        json.dump(cfg, open(path / "config.json", "w"), indent=1); json.dump(st["log"], open(path / "train_log.json", "w")); (path / "DONE").touch()

    def look():
        """C1: sizes on the validation images; warns if an encoder output is more than 10 times its largest value at the start"""
        with MO.keep_rng():
            q = sizes(m, Xv)
        q["size/worst"] = w = max(v for k, v in q.items() if k.startswith("size/") and k.endswith("_final")); big[:] = big or [w]; tr(st["epoch"], st["step"], q); st["log"].append(dict(kind="size", step=st["step"], epoch=st["epoch"], **{k: float(f"{v:.5g}") for k, v in q.items()}))
        print(f"    encoder output before normalisation, C | R | U1 | U2: h1 {' | '.join('%.3g' % q[f'size/{p}_M1_final'] for p in ('C', 'R', 'U1', 'U2'))}; h2 {' | '.join('%.3g' % q[f'size/{p}_M2_final'] for p in ('C', 'R', 'U1', 'U2'))}; largest adapter/base {max(v for k, v in q.items() if k.startswith('adapter')):.2f}" + (f"  WARNING: more than 10 x the first value {big[0]:.3g}" if w > 10 * big[0] else ""), flush=True)

    if one and st["epoch"] == EP_A and a.branch != "scratch":         # the state of A1, saved again under this name for the evaluation at epoch 30
        print("largest difference to the epoch-30 snapshot of A1:", same_as(src / "snapshots" / f"ep{EP_A:03d}", m), flush=True); save(ck / "snapshots" / f"ep{EP_A:03d}", EP_A); look()
    for ep in range(st["epoch"], EP):
        if one and ep == EP_R and (src / "snapshots" / f"ep{EP_R:03d}" / "DONE").exists():
            print("before removal, largest difference to the weights of A1 at the same epoch:", same_as(src / "snapshots" / f"ep{EP_R:03d}", m), flush=True)
        gs.manual_seed(a.seed * 100000 + 500 + ep); gl.manual_seed(a.seed * 100000 + 50500 + ep)
        if ep >= EP_R and (ep - EP_R) % EVERY_EP == 0:                 # median squared distances at the centroid, every 10 epochs
            Z = features(Xt, C); sub = np.random.default_rng(0).choice(9600, 3000, replace=False); st["med"] = {k: Q.median_sqdist(Z[k][sub]) for k in HEADS}; st["start"] = st["step"] if st["start"] is None else st["start"]
            tr(ep, st["step"], {f"median_sqdist/{k}": v for k, v in st["med"].items()})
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
                ctx |= dict(nb={1: Q.neighbours(R2, ctx["im"]), 2: Q.neighbours(R1, ctx["im"])}, med=st["med"])
                if since >= NCAL and (since - NCAL) % RECAL == 0:      # numbers only: no gradient passes through the coefficient
                    n_ = NCAL if since == NCAL else RECAL // MEAS
                    for w_ in "EH":
                        for k in HEADS:
                            q_ = w_, k; st["coef"][w_][k] = Q.coefficient(st["ga"][q_][-n_:], st["gr"][q_][-n_:], st["coef"][w_].get(k), st["first"][w_].get(k)); st["first"][w_].setdefault(k, st["coef"][w_][k])
                ramp = min(1.0, max(0.0, (since - NCAL + 1) / (RAMP * L))) if since >= NCAL else 0.0
                coef = {w_: {k: ramp * v for k, v in st["coef"][w_].items()} for w_ in "EH"} if removal else coef
            meas = {} if on and (since < NCAL or step % MEAS == 0) else None; detail = {} if on and since >= NCAL and step % 50 == 0 else None
            if balance and (step < NCAL or step % MEAS == 0):          # read-only; numbers only
                for k, q_ in base_norms(m, x1, x2, ctx).items():
                    st["norms"][k].append(q_); del st["norms"][k][:-(NCAL if step < NCAL else ETA_KEEP)]
            if balance and step >= NCAL and (step - NCAL) % RECAL == 0:
                st["eta"] = {f"U{k}": new_eta(st["norms"][k], st["eta"][f"U{k}"]) for k in (1, 2)}
            opt.zero_grad(set_to_none=True); prefs = schedule_prefs("palora", GRID, step, total)
            q = accumulate(m, groups, prefs, x1, x2, ctx, coef["E"], coef["H"], on and (removal or meas is not None or detail is not None), equal, meas, detail, eta=st["eta"] if balance else None)
            if not all(math.isfinite(v) for v in q.values()):
                raise RuntimeError(f"non-finite loss at update {step}: {q}")
            if meas:
                for k in HEADS:
                    for w_ in "EH":
                        st["ga"].setdefault((w_, k), []).append(meas[f"{w_}/acq/{k}"]); st["gr"].setdefault((w_, k), []).append(meas[f"{w_}/rem/{k}"]); del st["ga"][w_, k][:-50], st["gr"][w_, k][:-50]
            if step % 10 == 0:
                info = {f"loss_weighted/L_{o}": q[o] for o in ("R", "U1", "U2")} | {f"penalty/{k}": q[f"D_{k}"] / q[f"w_{k}"] for k in HEADS if f"D_{k}" in q} | {"schedule/conditional_ramp": rho, "schedule/removal_ramp": ramp, "schedule/lr": opt.param_groups[0]["lr"]}
                info |= {f"coefficient_{n_}/{k}": v for w_, n_ in (("E", "encoder"), ("H", "head")) for k, v in coef[w_].items()} | ({f"removal_over_acquisition_head/{k}": coef["H"].get(k, 0.0) * meas[f"H/rem/{k}"] / meas[f"H/acq/{k}"] for k in HEADS} if meas else {})
                if balance:
                    info |= {f"eta/U{k}": st["eta"][f"U{k}"] for k in (1, 2)} | {f"base_gradient_centroid/{n_}_M{k}": st["norms"][k][-1][j] for k in (1, 2) for j, n_ in enumerate(("LR", "LU", "cos"))}
                if free and step % 50 == 0:
                    info |= family_norms(m, x1, x2, ctx)
                if on and step % 50 == 0:
                    y_ = inside[ctx["im"]]; hz = {k: encode(m, k, (x1[:2 * E.B], x2)[k - 1], C).detach() for k in (1, 2)}; zc = {k: m[f"proj_{k}"](hz[int(k[1])]).detach() for k in HEADS}
                    info |= conflicts(m, groups, x1, x2, ctx, coef["E"]) | watch(ctx["nb"], ctx, zc, E.B, shg) | {f"LOG_ONLY_weight_on_same_shape/M{k}": float((n_ * (y_[:, None] == y_[None])).sum(1).mean()) for k, n_ in ctx["nb"].items()}
                if detail:                                            # removal strength at each active preference
                    rows, more = per_preference(detail, prefs); st["log"] += [dict(kind="preference", step=step, **r) for r in rows]; info |= more
                tr(ep, step, info)
                st["log"].append(dict(kind="step", step=step, epoch=ep, **{k: float(f"{v:.5g}") for k, v in info.items() if not k.startswith("per_preference")}))
            opt.step(); st["step"] += 1
        sch.step(); st["epoch"] = ep + 1
        every = max(1, EP // 20); st["minutes"] = prev_min + (time.time() - t0) / 60
        if (ep + 1) % max(1, EP // 50) == 0 or ep + 1 in evals:
            print(f"epoch {ep + 1} update {st['step']} {tr.progress(st['step'])} losses {({k: round(q[k], 3) for k in ('R', 'U1', 'U2')})} penalties {({k: round(q[f'D_{k}'] / q[f'w_{k}'], 3) for k in HEADS if f'D_{k}' in q})} head coefficients {({k: round(v, 2) for k, v in coef['H'].items()})}", flush=True)
        if ep + 1 in evals:                                            # quick validation
            with MO.keep_rng():
                lv = probe(features, PREFS)
            tr(ep + 1, st["step"], lv); st["log"].append(dict(kind="validation", step=st["step"], epoch=ep + 1, when=evals[ep + 1], **{k: round(v, 2) for k, v in lv.items()})); print(f"  VALIDATION after epoch {ep + 1} ({evals[ep + 1]})\n{probe.show(lv)}", flush=True)
            if one:
                look()
            cn = next((e for e in reversed(st["log"]) if e["kind"] == "step" and "neighbourhood/neighbours_mean/M1" in e), None)
            if cn:
                g_ = lambda k: cn[f"neighbourhood/{k}"]; print(f"    neighbourhoods: overlap between modalities {g_('overlap_modalities'):.2f} (chance {g_('overlap_modalities_chance'):.2f}); weight on the same shape (label, display only) {cn['LOG_ONLY_weight_on_same_shape/M1']:.2f} / {cn['LOG_ONLY_weight_on_same_shape/M2']:.2f}", flush=True)      # noqa: E731
        if (ep + 1) % every == 0 or ep + 1 == EP or one and ep + 1 in evals:
            geo = geometry(st["step"]); tr(ep + 1, st["step"], geo); st["log"].append(dict(kind="geometry", step=st["step"], epoch=ep + 1, **geo)); save(ck / "snapshots" / f"ep{ep + 1:03d}", ep + 1)
            if ep + 1 < EP:                                            # written whole, then renamed
                torch.save(dict(m={k: v.state_dict() for k, v in m.items()}, opt=opt.state_dict(), sch=sch.state_dict(), st=st), ck / "state.tmp"); os.replace(ck / "state.tmp", ck / "state.pt")
    save(ck, EP); tb.close(); (ck / "state.pt").unlink(missing_ok=True); print("DONE", name, f"{st['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
