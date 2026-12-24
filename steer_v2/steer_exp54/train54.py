"""STEER_EXP54: preference-dependent variance decomposition of the ENCODER output, on Trifeature.  Protocol: STEER_EXP54_protocol_*.md
54E = A1 + encoder penalty;   54B = C1 (continuous removal in the four heads) + encoder penalty.   Everything else is steer_exp50 C1 (same functions, imported)
    P_i(lam) = gamma_i [ l_R W(h_i) + l_Ui B(h_i) ] / (V(h_i) + eps)         one scalar per encoder, differentiated once
    h_i = normalised encoder output, two views;  reference = detached r of the other modality at the centroid;  same neighbours and kernel as the heads;  W + B = V, so the gradient vanishes (up to eps) when l_R = l_Ui
    its gradient goes to encoder i only: base and the adapters active at this preference (NOT split between the R and U adapters);  acquisition and head penalties keep the exclusive routing
    gamma_i: one detached number per encoder, from gradients on its base at the vertices R and Ui, never at the centroid
    python3 steer_v2/steer_exp54/train54.py --config 54E        (an interrupted run continues from its last saved state)"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "steer_exp50")]
import train50c as X                                               # noqa: E402

E, T, Q, MO, C, PREFS, GRID, HEADS, OF, NETS, flat = X.E, X.T, X.Q, X.MO, X.C, X.PREFS, X.GRID, X.HEADS, X.OF, X.NETS, X.flat
EP, EP_A, RAMP, EVERY_EP, NCAL, MEAS, RECAL = X.EP, X.EP_A, X.RAMP, X.EVERY_EP, X.NCAL, X.MEAS, X.RECAL
LIVE = (30, 40, 50, 60, 80, 100, 120, 150, 175, 200); VERT = {"R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.)}
LAST, _encode = {}, X.encode


def _record(m, k, x, lam):
    LAST[k] = h = _encode(m, k, x, lam); return h


def terms(m, x1, x2, lam, ctx, need):
    """X.terms, and the encoder outputs it computed (the same graph: no second forward pass)"""
    LAST.clear(); X.encode = _record
    try:
        acq, pen = X.terms(m, x1, x2, lam, ctx, need)
    finally:
        X.encode = _encode
    H = dict(LAST); LAST.clear(); return acq, pen, H


def shares(h, k, ctx):
    """V, W, B of encoder k: same samples, neighbours, bandwidth and kernel for both"""
    n = len(ctx["im"]); return Q.decompose(Q.gram(h[:n], ctx["med"][f"h{k}"], ctx["kernel"]), ctx["nb"][k], ctx["im"])


def encoder_penalty(h, k, lam, ctx):
    V, W, B = shares(h, k, ctx); return (lam[0] * W + lam[k] * B) / (V + Q.EPS)


is_ad = lambda n: any(s in n for s in ("A_r", "B_r", "A_u", "B_u"))      # noqa: E731
base = lambda m, k: [p for n, p in m[f"enc_m{k}"].named_parameters() if not is_ad(n)]      # noqa: E731
family = lambda m, k, f: [p for n, p in m[f"enc_m{k}"].named_parameters() if any(s in n for s in (f"A_{f}", f"B_{f}"))]      # noqa: E731
gr = lambda l_, ps, keep=True: flat(torch.autograd.grad(l_, ps, retain_graph=keep, allow_unused=True, materialize_grads=True))      # noqa: E731
cs = lambda a, b: float(F.cosine_similarity(a, b, 0))      # noqa: E731


def accumulate(m, groups, prefs, x1, x2, ctx, coef, gam, need, meas=None, detail=None):
    """the step of steer_exp50 C (X.accumulate, not equal), plus the encoder penalty. gam: {encoder: gamma x ramp}, empty = none"""
    enc, hd = X.split(m, groups); N, tot, mg = len(prefs), {}, {}
    for ip, lam in enumerate(prefs):
        acq, pen, H = terms(m, x1, x2, lam, ctx, need); w = {o: l_ / N for o, l_ in zip(("R", "U1", "U2"), lam) if o in acq}; act = [k for k in H if gam.get(k) and (lam[0] > 0 or lam[k] > 0)]
        if meas is not None or detail is not None:
            for k, p in pen.items():
                o = OF[k]; ps = list(m[f"proj_{k}"].parameters()); ga, g_ = gr(acq[o], ps), gr(p, ps)
                if meas is not None:
                    mg["acq", k] = mg.get(("acq", k), 0) + w[o] * ga; mg["rem", k] = mg.get(("rem", k), 0) + w[o] * g_
                if detail is not None:
                    c = coef.get(k, 0.0); ea, er = gr(acq[o], enc[o]), gr(p, enc[o]); detail["head", k, ip] = dict(penalty=float(p), head_ratio=c * float(g_.norm() / (ga.norm() + 1e-12)), head_removal_applied=w[o] * c * float(g_.norm()), head_acquisition_applied=w[o] * float(ga.norm()), head_cos=cs(ga, g_),
                                                                                                                         encoder_ratio=c * float(er.norm() / (ea.norm() + 1e-12)), encoder_removal_applied=w[o] * c * float(er.norm()), encoder_cos=cs(ea, er))
        if detail is not None:
            for k in act:                                              # the penalty as applied, against the weighted acquisition gradient of the same preference
                P = gam[k] * encoder_penalty(H[k], k, lam, ctx); own = [(o, j) for j, o in ((0, "R"), (k, f"U{k}")) if lam[j] > 0]; b = base(m, k); ga = sum(lam[j] * gr(acq[o], b) for o, j in own); gp = gr(P, b); V, W, _ = shares(H[k], k, ctx); d = dict(penalty=float(P), within=float(W / V), base_ratio=float(gp.norm() / (ga.norm() + 1e-12)), base_cos=cs(ga, gp))
                for o, j in own:
                    f = "ru"[j > 0]; a_, p_ = lam[j] * gr(acq[o], family(m, k, f)), gr(P, family(m, k, f)); d |= {f"{f}_ratio": float(p_.norm() / (a_.norm() + 1e-12)), f"{f}_cos": cs(a_, p_)}
                detail["enc", k, ip] = d
        for j, o in enumerate(acq):
            l_ = acq[o] + sum(coef[k] * pen[k] for k in pen if OF[k] == o and coef.get(k)); X._add(enc[o] + hd[o], torch.autograd.grad(w[o] * l_, enc[o] + hd[o], retain_graph=j < len(acq) - 1 or bool(act), allow_unused=True)); tot[o] = tot.get(o, 0) + w[o] * acq[o].detach()
        if act:                                                      # one scalar per encoder; the encoders share no parameter
            ps = [p for k in act for p in m[f"enc_m{k}"].parameters()]; ls = {k: gam[k] * encoder_penalty(H[k], k, lam, ctx) for k in act}; X._add(ps, torch.autograd.grad(sum(ls.values()) / N, ps, allow_unused=True))
            for k, v in ls.items():
                tot[f"P_{k}"] = tot.get(f"P_{k}", 0) + v.detach() / N
        for k, p in pen.items():
            tot[f"D_{k}"] = tot.get(f"D_{k}", 0) + p.detach() * w[OF[k]]; tot[f"w_{k}"] = tot.get(f"w_{k}", 0) + w[OF[k]]
    if meas is not None:
        meas.update({f"{nm}/{k}": float(v.norm()) for (nm, k), v in mg.items()})
    return {k: float(v) for k, v in tot.items()}


def endpoints(m, x1, x2, ctx):
    """read-only. On the base of encoder i, no coefficient: norms at the vertex R of grad L_R and grad W/(V+eps), at the vertex Ui of grad L_Ui and grad B/(V+eps); cosines; V, W/V"""
    o = {1: {}, 2: {}}
    for v, lam in VERT.items():
        acq, _, H = terms(m, x1, x2, lam, ctx, True)
        for k in (1, 2):
            if v in ("R", f"U{k}"):
                b = base(m, k); ga, gp = gr(acq[v], b), gr(encoder_penalty(H[k], k, lam, ctx), b); V, W, _ = (float(t) for t in shares(H[k], k, ctx)); s = v[0]; o[k] |= {f"acq_{s}": float(ga.norm()), f"pen_{s}": float(gp.norm()), f"cos_{s}": cs(ga, gp), f"V_{s}": V, f"within_{s}": W / V}
    return o


def gamma(ms, old=None, first=None):
    """a = median |grad L_R| / median |grad W-share| (vertex R),  b = the same for L_Ui and the B-share (vertex Ui).  gamma = min(0.5 sqrt(a b), a, b): ratio 0.5 in the geometric mean of the two ends, never above 1 at either.
    Limits of the head rule: at most x2 per change, at most 10 x the first value"""
    md = lambda k: float(np.median([q[k] for q in ms])); a, b = md("acq_R") / (md("pen_R") + 1e-8), md("acq_U") / (md("pen_U") + 1e-8); c = min(Q.RHO * math.sqrt(a * b), a, b)      # noqa: E731
    return c if old is None else float(min(np.clip(c, old / 2, old * 2), 10 * first))


def residual(m, x1, x2, ctx):
    """read-only: gradient of the combined penalty at the centroid over that of its W part alone (0 = exact cancellation), on the base and on both adapter families"""
    _, _, H = terms(m, x1, x2, C, ctx, True); o = {}
    for k in (1, 2):
        V, W, _ = shares(H[k], k, ctx); P, one = encoder_penalty(H[k], k, C, ctx), C[0] * W / (V + Q.EPS); o |= {f"cancellation_residual_centroid/{n}_M{k}": float(gr(P, ps).norm() / (gr(one, ps).norm() + 1e-30)) for n, ps in (("base", base(m, k)), ("R_adapters", family(m, k, "r")), ("U_adapters", family(m, k, "u")))}; o[f"encoder_total_variance_centroid/M{k}"] = float(V)
    return o


def suppression(lv):
    """points of probe accuracy lost from the centroid to a vertex; the factor to suppress and the factor to keep"""
    g = lambda r, f, p, k: lv[f"validation/{r}_{f}_{k}/{p}"]; o = {}      # noqa: E731
    for r, un in (("h1", "deformation"), ("h2", "texture")):
        for p, off, on in (("R", un, "shape"), ("U" + r[1], "shape", un)):
            o |= {f"suppression/{r}_{p}_{n}_{k}": g(r, f, "C", k) - g(r, f, p, k) for n, f in (("unwanted", off), ("wanted_cost", on)) for k in ("linear", "mlp")}
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", choices=["54E", "54B"], required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--workers", type=int, default=20); ap.add_argument("--branch", default="", help="run folder of A1 (default steer_exp50_lr_A1_s<seed>), or scratch")
    ap.add_argument("--tag", default="", help="TEST ONLY"); ap.add_argument("--test-epochs", type=int, default=0, help="TEST ONLY: compressed schedule"); ap.add_argument("--no-encoder", action="store_true", help="TEST ONLY: without the encoder penalty, 54B must be C1"); a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    from probe_encoders import Imgs
    global EP, EP_A, RAMP, EVERY_EP
    if a.test_epochs:
        EP, EP_A, RAMP, EVERY_EP = a.test_epochs, 1, 1, 1
    EP_R = EP_A + RAMP; dev, t0 = "cuda", time.time(); root = E.PHASES["exp29"].parent; name = f"steer_exp50{a.tag}_{a.config}_s{a.seed}"; ck, out = root / "checkpoints" / name, root / "steer_exp50"; heads, encp = a.config == "54B", not a.no_encoder; src = root / "checkpoints" / (a.branch or f"steer_exp50_lr_A1_s{a.seed}")
    if (ck / "DONE").exists():
        print("already trained", name); return
    ck.mkdir(parents=True, exist_ok=True); m = X.make(a.seed, dev); groups = T.exclusive_groups(m); named = [(n, p) for k in NETS for n, p in m[k].named_parameters()]
    opt = torch.optim.AdamW([{"params": [p for n, p in named if not any(s in n for s in T.LORA_KEYS)], "lr": 3e-4}, {"params": [p for n, p in named if any(s in n for s in T.LORA_KEYS)], "lr": 3e-4}], weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    ds = E.MinedViews(X.DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"), np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]); assert len(ds) == 9600
    gs, gl = torch.Generator(), torch.Generator(); dl = DataLoader(ds, batch_size=E.B, sampler=RandomSampler(ds, num_samples=2400, generator=gs), num_workers=a.workers, pin_memory=True, drop_last=True, generator=gl); L = len(dl); total = EP * L
    load = lambda recs, k: torch.cat([x.half() for x in DataLoader(Imgs(X.DATA, recs, f"M{k}_path"), batch_size=300, num_workers=a.workers)]).to(dev)      # noqa: E731
    val = json.load(open(os.path.join(X.DATA, "metadata.json")))[E.N_TRAIN:E.N_TRAIN + 200]; Xv = {k: load(val, k).float() for k in (1, 2)}; Xt = {k: load(ds.records, k) for k in (1, 2)}; probe = MO.TriProbe(X.DATA, E.N_TRAIN, val, a.workers, dev)      # labels of val: monitoring only
    st = dict(epoch=0, step=0, buf=([], []), s=None, med=None, start=None, coef={}, first={}, ga={}, gr={}, gm={1: [], 2: []}, gam={}, gam1={}, ref={}, log=[], minutes=0.0)
    if (ck / "state.pt").exists():
        d = torch.load(ck / "state.pt", map_location=dev, weights_only=False); st = d["st"]; opt.load_state_dict(d["opt"]); sch.load_state_dict(d["sch"])
        for k in m:
            m[k].load_state_dict(d["m"][k])
        print("continues after epoch", st["epoch"], flush=True)
    elif a.branch != "scratch":
        X.branch(src / "state_ep030.pt", m, opt, sch, st, EP_A * L)
    prev = st["minutes"]; tb = SummaryWriter(str(out / "tb" / name), purge_step=st["step"] or None); tr = MO.Track(tb, str(out / "live" / f"{name}.csv"), st["step"], total, prev, t0); shg = torch.Generator(dev).manual_seed(77)
    evals = {e: "" for e in LIVE} | {EP_R + 1 + NCAL // L: "just after removal starts", EP: "end"}; every = max(1, EP // 20)
    print(name, f"| data ready {time.time() - t0:.0f} s | head removal {heads} | encoder removal {encp} | updates to do {total - st['step']}", flush=True)

    @torch.no_grad()
    def features(I, lam, bs=600):
        o = {k: [] for k in ("h1", "h2") + HEADS}
        for i in range(0, len(I[1]), bs):
            for k in (1, 2):
                h = _encode(m, k, I[k][i:i + bs].float(), lam); o[f"h{k}"].append(h); o[f"r{k}"].append(m[f"proj_r{k}"](h)); o[f"u{k}"].append(m[f"proj_u{k}"](h))
        return {k: torch.cat(v) for k, v in o.items()}

    def warn(q, key, value, bad):
        """compares with the first value of the run"""
        f = st["ref"].setdefault(key, value)
        if bad(value, f):
            q.append(f"WARNING {key}: {value:.3g}, first value {f:.3g}")

    def look(lv=None):
        """sizes, rank, suppression; warnings: output more than x10, effective rank below half, wanted factor at the centroid 10 points down (both against the first value of this run)"""
        q, bad = X.sizes(m, Xv), []; warn(bad, "largest encoder output", max(v for k, v in q.items() if k.startswith("size/") and k.endswith("_final")), lambda v, f: v > 10 * f)
        for p in ("C", "R", "U1", "U2"):
            Z = features(Xv, PREFS[p])
            for k, z in Z.items():
                s = torch.linalg.svdvals(z - z.mean(0)); s = s / s.sum(); q[f"collapse_erank_{p}/{k}"] = float(torch.exp(-(s * torch.log(s + 1e-12)).sum()))
                if k[0] == "h":
                    warn(bad, f"effective rank {k} at {p}", q[f"collapse_erank_{p}/{k}"], lambda v, f: v < f / 2)
        if lv:
            q |= suppression(lv)
            for r, f in (("h1", "shape"), ("h1", "deformation"), ("h2", "shape"), ("h2", "texture")):
                warn(bad, f"{f} in {r} at C, linear", lv[f"validation/{r}_{f}_linear/C"], lambda v, f_: v < f_ - 10)
            print("    lost from C to the vertex, linear/MLP: " + "; ".join(f"{r} at {p}: unwanted {q[f'suppression/{r}_{p}_unwanted_linear']:+.0f}/{q[f'suppression/{r}_{p}_unwanted_mlp']:+.0f}, wanted {q[f'suppression/{r}_{p}_wanted_cost_linear']:+.0f}/{q[f'suppression/{r}_{p}_wanted_cost_mlp']:+.0f}" for r, p in (("h1", "R"), ("h1", "U1"), ("h2", "R"), ("h2", "U2"))), flush=True)
        print("    size before normalisation, C | R | U1 | U2: " + "; ".join(f"h{k} " + " | ".join("%.3g" % q[f"size/{p}_M{k}_final"] for p in ("C", "R", "U1", "U2")) + ", rank " + " | ".join(f"{q[f'collapse_erank_{p}/h{k}']:.0f}" for p in ("C", "R", "U1", "U2")) for k in (1, 2)), *bad, sep="\n    ", flush=True)
        tr(st["epoch"], st["step"], q); st["log"].append(dict(kind="size", step=st["step"], epoch=st["epoch"], **{k: float(f"{v:.5g}") for k, v in q.items()}))

    def validate(e, when):
        with MO.keep_rng():
            lv = probe(features, PREFS); print(f"  VALIDATION after epoch {e} {when}\n{probe.show(lv)}", flush=True); look(lv)
        tr(e, st["step"], lv); st["log"].append(dict(kind="validation", step=st["step"], epoch=e, when=when, **{k: round(v, 2) for k, v in lv.items()}))

    def save(path, ep_):
        path.mkdir(parents=True, exist_ok=True)
        for k, v in m.items():
            torch.save(v.state_dict(), path / f"{k}.pth")
        json.dump(dict(name=name, configuration=a.config, arm="cond", lam=None, loss_weight="lambda", sigma=0.0, seed=a.seed, latent_dim=256, proj_dim=128, head_hidden=None, placement="all", encoder="lora_alexnet", lora_alpha=X.LORA_ALPHA, lora_rank=X.LORA_RANK, lora_lr_mult=1, adapter_init="steer", routing="exclusive; encoder penalty: base and active adapters",
                       schedule="palora", prefs_per_step=len(GRID), active=["R", "U1", "U2"], kernel="combo", rho=Q.RHO, penalties_applied=heads, encoder_penalty=encp, conditioning="continuous", neighbour_fraction=Q.FRAC, penalties_start_update=st["start"], first_coefficients=st["first"], last_coefficients=st["coef"], first_gamma=st["gam1"], last_gamma=st["gam"],
                       updates=st["step"], epochs=ep_, minutes=st["minutes"], command=" ".join(sys.argv)), open(path / "config.json", "w"), indent=1); json.dump(st["log"], open(path / "train_log.json", "w")); (path / "DONE").touch()

    if st["epoch"] == EP_A and a.branch != "scratch":
        print("largest difference to the epoch-30 snapshot of A1:", X.same_as(src / "snapshots" / f"ep{EP_A:03d}", m), flush=True); save(ck / "snapshots" / f"ep{EP_A:03d}", EP_A); validate(EP_A, "(state of A1)")
    for ep in range(st["epoch"], EP):
        gs.manual_seed(a.seed * 100000 + 500 + ep); gl.manual_seed(a.seed * 100000 + 50500 + ep)
        if ep == EP_R and a.branch != "scratch" and (src / "snapshots" / f"ep{EP_R:03d}" / "DONE").exists():
            print("before removal, largest difference to the weights of A1 at the same epoch:", X.same_as(src / "snapshots" / f"ep{EP_R:03d}", m), flush=True)
        if ep >= EP_R and (ep - EP_R) % EVERY_EP == 0:                 # bandwidths, as in C1; also for h1, h2
            Z = features(Xt, C); sub = np.random.default_rng(0).choice(9600, 3000, replace=False); st["med"] = {k: Q.median_sqdist(Z[k][sub]) for k in HEADS + ("h1", "h2")}; st["start"] = st["step"] if st["start"] is None else st["start"]
            tr(ep, st["step"], {f"median_sqdist/{k}": v for k, v in st["med"].items()}); print(f"epoch {ep} median squared distances {({k: round(v, 3) for k, v in st['med'].items()})} | removal on since update {st['start']}", flush=True)
        for it, (v1, v2, i, p, xp1, xp2) in enumerate(dl):
            step = st["step"]; to = lambda v: v.to(dev, non_blocking=True); rho = min(1.0, max(0.0, (ep - EP_A + it / L) / RAMP)); mined = rho > 0      # noqa: E731
            x1 = torch.cat([to(v1[0]), to(v1[1])] + ([to(xp1)] if mined else [])); x2 = torch.cat([to(v2[0]), to(v2[1])]); i, p = to(i), to(p)
            R1, R2 = X.reference(m, x1[:2 * E.B], torch.cat([x2, to(xp2)]) if mined else x2); R2, R2p = R2[:2 * E.B], R2[2 * E.B:]
            for b, R in zip(st["buf"], (R1, R2)):
                b.append(R); del b[:-8]
            if mined and (st["s"] is None or step % E.CAL == 0):
                st["s"] = (E.calibrate(st["buf"][1]), E.calibrate(st["buf"][0]))
            ctx = dict(rho=rho, s=st["s"], R2=R2, R2p=R2p, i=i, p=p, w2=E.kernel(R1, st["s"][1]) if mined else None, kernel="combo", im=torch.cat([i, i]))
            on = st["start"] is not None; since = step - st["start"] if on else -1; coef, gam, ramp = {}, {}, 0.0
            if on:
                ctx |= dict(nb={1: Q.neighbours(R2, ctx["im"]), 2: Q.neighbours(R1, ctx["im"])}, med=st["med"])
                if since >= NCAL and (since - NCAL) % RECAL == 0:      # numbers only
                    n_ = NCAL if since == NCAL else RECAL // MEAS
                    for k in HEADS:
                        st["coef"][k] = Q.coefficient(st["ga"][k][-n_:], st["gr"][k][-n_:], st["coef"].get(k), st["first"].get(k)); st["first"].setdefault(k, st["coef"][k])
                    for k in (1, 2) if encp else ():
                        st["gam"][k] = gamma(st["gm"][k][-n_:], st["gam"].get(k), st["gam1"].get(k)); st["gam1"].setdefault(k, st["gam"][k])
                ramp = min(1.0, max(0.0, (since - NCAL + 1) / (RAMP * L))) if since >= NCAL else 0.0; coef = {k: ramp * v for k, v in st["coef"].items()} if heads else {}; gam = {k: ramp * v for k, v in st["gam"].items()}
            meas = {} if on and (since < NCAL or step % MEAS == 0) else None; detail = {} if on and since >= NCAL and step % 50 == 0 else None; info = {}
            if meas is not None and encp:
                ends = endpoints(m, x1, x2, ctx)
                for k in (1, 2):
                    st["gm"][k].append(ends[k]); del st["gm"][k][:-50]
                info |= {f"encoder_vertex_{q}/M{k}": v for k in (1, 2) for q, v in ends[k].items()} | {f"encoder_removal_over_acquisition_base/M{k}_{s}": gam.get(k, 0.0) * ends[k][f"pen_{s}"] / (ends[k][f"acq_{s}"] + 1e-12) for k in (1, 2) for s in "RU"}
            opt.zero_grad(set_to_none=True); prefs = X.schedule_prefs("palora", GRID, step, total); q = accumulate(m, groups, prefs, x1, x2, ctx, coef, gam, on, meas, detail)
            if not all(math.isfinite(v) for v in q.values()):
                raise RuntimeError(f"non-finite loss at update {step}: {q}")
            if meas:
                for k in HEADS:
                    st["ga"].setdefault(k, []).append(meas[f"acq/{k}"]); st["gr"].setdefault(k, []).append(meas[f"rem/{k}"]); del st["ga"][k][:-50], st["gr"][k][:-50]
            if step % 10 == 0:
                info |= {f"loss_weighted/L_{o}": q[o] for o in ("R", "U1", "U2")} | {f"penalty/{k}": q[f"D_{k}"] / q[f"w_{k}"] for k in HEADS if f"D_{k}" in q} | {f"encoder_penalty/M{k}": q.get(f"P_{k}", 0.0) for k in (1, 2)} | {"schedule/conditional_ramp": rho, "schedule/removal_ramp": ramp, "schedule/lr": opt.param_groups[0]["lr"]}
                info |= {f"coefficient_encoder/{k}": v for k, v in coef.items()} | {f"coefficient_head/{k}": v for k, v in coef.items()} | {f"gamma/M{k}": v for k, v in st["gam"].items()} | ({f"removal_over_acquisition_head/{k}": coef.get(k, 0.0) * meas[f"rem/{k}"] / meas[f"acq/{k}"] for k in HEADS} if meas else {})
                if on and step % 50 == 0:
                    zc = {k: m[f"proj_{k}"](_encode(m, int(k[1]), (x1[:2 * E.B], x2)[int(k[1]) - 1], C).detach()).detach() for k in HEADS}; info |= X.conflicts(m, groups, x1, x2, ctx, coef) | X.watch(ctx["nb"], ctx, zc, E.B, shg) | residual(m, x1, x2, ctx)
                if detail:
                    for (w_, k, ip), d in detail.items():
                        pn = "_".join(f"{v:g}" for v in GRID[ip]); st["log"].append(dict(kind="preference" if w_ == "head" else "encoder_preference", step=step, head=k if w_ == "head" else f"h{k}", preference=pn, weights=[float(v) for v in prefs[ip]], **{n_: float(f"{v:.5g}") for n_, v in d.items()}))
                        info |= {f"per_preference_{w_}_{n_}_{k}/{pn}": d[n_] for n_ in ("head_ratio", "encoder_ratio", "penalty", "base_ratio", "base_cos", "within") if n_ in d}
                tr(ep, step, info); st["log"].append(dict(kind="step", step=step, epoch=ep, **{k: float(f"{v:.5g}") for k, v in info.items() if not k.startswith("per_preference")}))
            opt.step(); st["step"] += 1
        sch.step(); e = st["epoch"] = ep + 1; st["minutes"] = prev + (time.time() - t0) / 60
        if e % max(1, EP // 50) == 0 or e in evals:
            en = st["gm"][1][-1:] and {f"M{k}": {s: round(gam.get(k, 0.0) * st["gm"][k][-1][f"pen_{s}"] / (st["gm"][k][-1][f"acq_{s}"] + 1e-12), 2) for s in "RU"} for k in (1, 2)}
            print(f"epoch {e} update {st['step']} {tr.progress(st['step'])} losses {({k: round(q[k], 3) for k in ('R', 'U1', 'U2')})} head coefficients {({k: round(v, 2) for k, v in coef.items()})} gamma {({k: round(v, 3) for k, v in gam.items()})} encoder removal/acquisition {en}", flush=True)
        if e in evals:
            validate(e, evals[e])
        if e % every == 0 or e == EP or e in evals:
            save(ck / "snapshots" / f"ep{e:03d}", e)
        if e % every == 0 and e < EP:
            torch.save(dict(m={k: v.state_dict() for k, v in m.items()}, opt=opt.state_dict(), sch=sch.state_dict(), st=st), ck / "state.tmp"); os.replace(ck / "state.tmp", ck / "state.pt")
    save(ck, EP); tb.close(); (ck / "state.pt").unlink(missing_ok=True); print("DONE", name, f"{st['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
