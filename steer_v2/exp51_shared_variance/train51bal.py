"""Exp51 balanced kernel extension: gradient-balanced nonlinear disentanglement on all four heads. Start: Exp51EXT B-linear strong. Protocol: EXP51BAL_protocol_*.md
Same start, batches, augmentations, covariance samples, groups, references and bandwidths as train51kernel.py (seeds unchanged), so its control / linear5 / kernel5 runs are matched comparisons.
kernels     g_1, g_1/4, g_1/16: Gaussians with sigma^2 = s m;   gauss = their mean (Exp51KERNEL);   poly2 = (z^T z')^2;   combo = 0.5 poly2 + 0.5 gauss.   All have k(z, z) = 1 on unit-norm heads
removal     W_k / (V_k + eps) for r1, r2 and B_k / (V_k + eps) for u1, u2, with V_k = W_k + B_k:   gaussbal uses gauss, combobal uses combo
balancing   one rule for the four heads: coefficient = RHO * median |g_acquisition| / (median |g_removal| + 1e-8), numbers only (no gradient through it). First value from 20 batches before training (not used for training),
            then every 50 updates from the last 50 updates. Safeguards: a change by at most a factor 2 per recalibration, and never above 10 times the first value of that head
diagnostic  before training, on the start: gradients of every kernel on the HEAD PARAMETERS, compared with the linear penalty and with random groups
    python3 steer_v2/exp51_shared_variance/train51bal.py [--verify | --diagnose]"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp48_conditional")]
import train48 as E                                                # noqa: E402
from train51 import Balanced                                       # noqa: E402
from train51kernel import gram_stats, sqdist                       # noqa: E402
from train51full import HEADS, KIND, SRC, acquisition, penalties   # noqa: E402
from common import load, DATA                                      # noqa: E402

CONF = {"gaussbal": "gauss", "combobal": "combo"}; SCALES, EPS = (1.0, 0.25, 0.0625), 1e-6; RHO, NCAL, EVERY, STEP_MAX, CAP = 0.5, 20, 50, 2.0, 10.0; KERNELS = ("g_1", "g_1/4", "g_1/16", "gauss", "poly2", "combo")


def grams(z, m):
    z = z.double(); D = sqdist(z); K = {n: torch.exp(-D / (2 * s * m)) for n, s in zip(KERNELS, SCALES)}; K["gauss"] = sum(K.values()) / 3; K["poly2"] = (z @ z.T).pow(2); K["combo"] = 0.5 * K["poly2"] + 0.5 * K["gauss"]; return K


def pen(K, g, kind):
    V, W, B = gram_stats(K, g); return dict(V=V, W=W, B=B, pen=(W if kind == "W" else B) / (V + EPS))


def coefficient(ga, gr, old=None, first=None):
    c = RHO * float(np.median(ga)) / (float(np.median(gr)) + 1e-8)
    return c if old is None else float(min(np.clip(c, old / STEP_MAX, old * STEP_MAX), CAP * first))


def verify():
    torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"; ok = True; N = lambda *s: torch.randn(*s, device=dev, dtype=torch.float64); K_, n, d = 15, 1920, 128; g = torch.arange(n, device=dev) % K_; unit = lambda x: F.normalize(x, dim=1)      # noqa: E731
    z = unit(N(n, d) + 1.5 * N(K_, d)[g]); m = float(sqdist(z[:1000]).median())
    for k, K in grams(z, m).items():
        q = pen(K, g, "B"); e = max(abs(float(q["V"] - q["W"] - q["B"])), abs(float(K.diagonal().max() - 1))); ok &= e < 1e-12 and float(q["B"]) >= 0; print(f"{k}: V = W + B and k(z, z) = 1 within {e:.0e}")
    x = N(40, 5).requires_grad_(True)
    for k in ("poly2", "combo"):
        for t in "WB":
            r = torch.autograd.gradcheck(lambda y: pen(grams(unit(y), .8)[k], g[:40] % 4, t)["pen"], (x,), eps=1e-6, atol=1e-6); ok &= bool(r); print(f"gradient of {k} ({t}) against finite differences:", r)
    s = torch.ones(K_, d, device=dev, dtype=torch.float64)
    for c in range(K_):
        s[c, 8 * c:8 * c + 8] = 3.0
    y = N(n, d) * s[g]; y = unit(torch.cat([y[: n // 2], -y[: n // 2]])); gy = torch.cat([g[: n // 2]] * 2); m = float(sqdist(y[:1000]).median()); sh = [gy[torch.randperm(n, device=dev)] for _ in range(20)]; print(f"groups with identical means and different covariances: linear B/V {float(penalties(y, gy, 'B')[0]['linear']):.1e}"); K = grams(y, m)
    for k in KERNELS:
        b, f = float(pen(K[k], gy, "B")["pen"]), [float(pen(K[k], h, "B")["pen"]) for h in sh]; zs = (b - np.mean(f)) / np.std(f); print(f"  {k}: B/V {b:.4f}, random groups {np.mean(f):.4f}, z = {zs:.0f}"); ok &= k not in ("poly2", "combo") or zs > 10
    a = coefficient([2.0] * 9 + [50.0], [0.1] * 10); t = (a, coefficient([2.0], [1e-9], a, a), coefficient([2.0], [1e-9], 9 * a, a), coefficient([2.0], [100.0], a, a)); print("coefficient: first, near-zero removal gradient (x2 limit), cap (x10 of the first), large removal gradient (/2 limit):", [round(v, 3) for v in t]); ok &= np.allclose(t, (10, 20, 100, 5), rtol=1e-3)
    mod = E.make("red128", 42, dev); o = {k: mod[f"proj_{k}"] for k in HEADS}; h = {k: F.normalize(torch.randn(64, 256, device=dev), dim=1) for k in ("1a", "1b", "1p", "2a", "2b")}; R = {k: torch.randn(128, 128, device=dev) for k in ("R1", "R2")} | {"R2p": torch.randn(64, 128, device=dev)}; i = torch.arange(64, device=dev)
    L, _ = acquisition(h, o, R, (.6, .6), (i, i + 100)); P = {k: pen(grams(o[k](h["1a"]), 1.0)["combo"], i % 8, KIND[k])["pen"] for k in HEADS}
    for nm, l_, want in [("L_R", L["R"], {"r1", "r2"}), ("L_U1", L["U1"], {"u1"}), ("L_U2", L["U2"], {"u2"})] + [(f"combo({k})", P[k], {k}) for k in HEADS]:
        got = {k for k in HEADS if any(t is not None and float(t.abs().sum()) > 0 for t in torch.autograd.grad(l_, list(o[k].parameters()), retain_graph=True, allow_unused=True))}; ok &= got == want; print(f"routing {nm} -> {sorted(got)}", "OK" if got == want else "WRONG")
    print("VERIFY", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--start", default="exp51_full_linear5_s42"); ap.add_argument("--ref", default="exp48_red128_condmine_s42"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--snap", type=int, default=300); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=20); ap.add_argument("--per-group", type=int, default=128); ap.add_argument("--workers", type=int, default=22); ap.add_argument("--tag", default=""); ap.add_argument("--verify", action="store_true"); ap.add_argument("--diagnose", action="store_true", help="kernel diagnostic only"); a = ap.parse_args()
    if a.verify:
        verify()
    from torch.utils.tensorboard import SummaryWriter
    from diag48 import groups
    from probe_encoders import Imgs
    dev, t0 = "cuda", time.time(); root = E.PHASES["exp29"].parent; out = root / "exp51_shared_variance"; name = {c: f"exp51_bal{a.tag}_{c}_s{a.seed}" for c in CONF}; ck = lambda n: root / "checkpoints" / n      # noqa: E731
    if all((ck(name[c]) / "DONE").exists() for c in CONF):
        print("already trained"); return
    E.set_seed(a.seed); m, cfg = load(str(ck(a.start)), "final", dev); ref0, _ = load(str(ck(a.ref)), "final", dev); assert cfg["configuration"] == "linear5" and cfg["unique"] == "condmine" and cfg["seed"] == a.seed, "starts from B-linear strong"
    for v in (*m.values(), *ref0.values()):
        v.eval(); v.requires_grad_(False)
    for k in ("enc_m1", "enc_m2"):
        assert all(torch.equal(x, ref0[k].state_dict()[n]) for n, x in m[k].state_dict().items()), "encoders differ from Exp48 F"
    start = {k: {n: t.clone() for n, t in v.state_dict().items()} for k, v in m.items()}; enc = lambda k, x: m[f"enc_m{k}"](x.to(dev, non_blocking=True)); f1, f2 = ref0["proj_r1"], ref0["proj_r2"]      # noqa: E731
    XTRA = str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"); ds = E.MinedViews(DATA, XTRA, np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]); plain = E.T.ExpandedTrain(DATA, XTRA); assert len(ds) == 9600
    val = json.load(open(os.path.join(DATA, "metadata.json")))[E.N_TRAIN:E.N_TRAIN + 200]; pic = lambda rec, k: DataLoader(Imgs(DATA, rec, k), batch_size=250, num_workers=a.workers)      # noqa: E731
    with torch.no_grad():
        R0 = {k: torch.cat([ref0[f"proj_r{k}"](enc(k, x)) for x in pic(ds.records, f"M{k}_path")]).cpu().numpy() for k in (1, 2)}; Hv = {k: torch.cat([enc(k, x) for x in pic(val, f"M{k}_path")]) for k in (1, 2)}; r0v = {k: ref0[f"proj_r{k}"](Hv[k]).cpu().numpy() for k in (1, 2)}; pool, order = {1: [], 2: []}, []
        for p_ in range(2):                                          # cached encoder outputs for the variances: 2 passes x 2 views
            for v1, v2 in DataLoader(plain, batch_size=256, num_workers=a.workers, generator=torch.Generator().manual_seed(a.seed * 1000 + 720 + p_)):
                for x1, x2 in zip(v1, v2):
                    pool[1].append(enc(1, x1)); pool[2].append(enc(2, x2))
            order += [torch.arange(i, min(i + 256, 9600)).repeat(2) for i in range(0, 9600, 256)]
    pool = {k: torch.cat(v) for k, v in pool.items()}; order = torch.cat(order); assert len(order) == len(pool[1]) == 38400; G, Gv, info = {}, {}, {}
    for k in (1, 2):
        M, K, sil = groups(R0[3 - k], 0); G[k] = M[K].labels_; Gv[k] = torch.tensor(M[K].predict(r0v[3 - k]), device=dev).long(); info[f"r{k}, u{k}"] = dict(source=f"r{3 - k} of {a.ref}", K=K, silhouette=sil[K], sizes=np.bincount(G[k]).tolist())
    gp = {k: torch.tensor(G[k])[order].to(dev).long() for k in (1, 2)}; by = [torch.nonzero(gp[1] == c).squeeze(1) for c in torch.unique(gp[1])]; gc = torch.Generator(dev).manual_seed(a.seed * 1000 + 725); gd = torch.Generator(dev).manual_seed(7)
    mon = torch.cat([i[torch.randperm(len(i), generator=gd, device=dev)[:256]] for i in by]); shuf = [torch.randperm(len(mon), generator=gd, device=dev) for _ in range(10)]      # fixed monitoring sample and shuffles
    with torch.no_grad():                                            # fixed bandwidths: median squared distance of each head of the START, random training views
        med = {}
        for k in HEADS:
            D = sqdist(m[f"proj_{k}"](pool[SRC[k]][torch.randperm(38400, generator=gd, device=dev)[:3000]])); med[k] = float(D[torch.triu_indices(3000, 3000, 1).to(dev).unbind()].median())
    print("groups", {k: (v["K"], min(v["sizes"]), max(v["sizes"])) for k, v in info.items()}, "| median squared distances", {k: round(v, 3) for k, v in med.items()}, f"{time.time() - t0:.0f} s", flush=True)
    dl = DataLoader(ds, batch_sampler=Balanced(G[1], a.steps, E.B, a.seed * 1000 + 710), num_workers=a.workers, pin_memory=True, generator=torch.Generator().manual_seed(a.seed * 1000 + 711))
    O = {c: {k: copy.deepcopy(m[f"proj_{k}"]).requires_grad_(True) for k in HEADS} for c in CONF}; opt = {c: torch.optim.AdamW([p for k in HEADS for p in O[c][k].parameters()], lr=a.lr, weight_decay=1e-4) for c in CONF}; tb = {c: SummaryWriter(str(out / "tb" / name[c])) for c in CONF}
    hist, vals = {c: [] for c in CONF}, {c: [] for c in CONF}; s, buf = tuple(cfg["bandwidth"]), ([], []); Z0 = {}
    for c in CONF:
        tb[c].add_text("config", json.dumps(vars(a) | dict(configuration=c, kernel=CONF[c], rho=RHO, scales=SCALES, median_squared_distance=med, eps=EPS, groups=info)))

    @torch.no_grad()
    def diag(c, step):
        q = {}; Z = {k: O[c][k](Hv[SRC[k]]) for k in HEADS}; Z0.setdefault("z", Z)
        for k in HEADS:
            z = Z[k]; p, V = penalties(O[c][k](pool[SRC[k]]), gp[SRC[k]], KIND[k]); w = torch.linalg.eigvalsh(V).clamp(min=0).flip(0); pr = w / w.sum(); y, gy = O[c][k](pool[SRC[k]][mon]), gp[SRC[k]][mon]; KM = grams(y, med[k]); sl = [penalties(y, gy[i], KIND[k])[0]["linear"] for i in shuf]; f = lambda v: torch.stack(v)      # noqa: E731
            for n in KERNELS:
                t, sh = pen(KM[n], gy, KIND[k]), f([pen(KM[n], gy[i], KIND[k])["pen"] for i in shuf]); assert abs(float(t["V"] - t["W"] - t["B"])) < 1e-9, "V_k != W_k + B_k"; q |= {f"kernel_{n}_penalty/{k}": t["pen"], f"kernel_{n}_shuffled/{k}": sh.mean(), f"kernel_{n}_z/{k}": (t["pen"] - sh.mean()) / sh.std()}
                if n == CONF[c]:
                    q |= {f"kernel_within/{k}": t["W"], f"kernel_between/{k}": t["B"], f"kernel_total/{k}": t["V"], f"kernel_penalty/{k}": t["pen"], f"kernel_penalty_shuffled/{k}": sh.mean()}
            q |= {
                  f"linear_within/{k}": p["W"], f"linear_between/{k}": p["B"], f"linear_total/{k}": p["V"], f"linear_penalty/{k}": p["linear"], f"linear_penalty_monitor_sample/{k}": penalties(y, gy, KIND[k])[0]["linear"], f"linear_penalty_shuffled/{k}": f(sl).mean(), f"eig_erank/{k}": torch.exp(-(pr * torch.log(pr + 1e-30)).sum()), f"eig_min/{k}": w[-1], f"eig_max/{k}": w[0], f"eig_directions_below_1e-4/{k}": (w < 1e-4).float().sum(),
                  f"collapse_mean_cos/{k}": F.cosine_similarity(z, z.mean(0)[None]).mean(), f"collapse_dead_dimensions/{k}": (z.std(0) < 1e-4).float().sum(), f"drift_1_minus_cos/{k}": 1 - F.cosine_similarity(z, Z0["z"][k]).mean()}
        S = Z["r1"] @ Z["r2"].T; same = Gv[1][:, None] == Gv[1][None]; dg = S.diagonal()[:, None]; q |= {"val/L_R": E.infonce_cross(Z["r1"], Z["r2"]), "retrieval_matched/R1": ((S > dg).sum(1) < 1).float().mean(), "retrieval_matched/R10": ((S > dg).sum(1) < 10).float().mean(), "retrieval_same_group/P1": same[torch.arange(len(S)), S.argmax(1)].float().mean()}
        dr = max(float((v.state_dict()[n].float() - t.float()).abs().max()) for k, v in m.items() for n, t in start[k].items()); assert dr == 0, "a frozen part changed"; q["frozen_max_parameter_change"] = dr; q = {k: float(v) for k, v in q.items()}
        for k, v in q.items():
            tb[c].add_scalar(k, v, step)
        vals[c].append(dict(step=step, **q))

    def save(c, path, n):
        path.mkdir(parents=True, exist_ok=True)
        for k, v in m.items():
            torch.save((O[c][k[5:]] if k.startswith("proj_") and k[5:] in HEADS else v).state_dict(), path / f"{k}.pth")
        json.dump({k: v for k, v in cfg.items() if k not in ("val", "exp51full", "groups")} | dict(name=path.name, start=a.start, exp51bal=vars(a), configuration=c, removal=CONF[c], rho=RHO, coefficients=clog[c], calibration=dict(batches=NCAL, every=EVERY, max_change=STEP_MAX, cap=CAP), eps=EPS, kernel_scales=SCALES, median_squared_distance=med, stage="gradient-balanced kernel removal, four heads", steps_done=n, groups=info, val=vals[c], minutes=(time.time() - t0) / 60, command=" ".join(sys.argv)), open(path / "config.json", "w"), indent=1)

    fl = lambda g_: torch.cat([t_.flatten() for t_ in g_]).double()      # noqa: E731
    def batch(d_, state):
        """encoder outputs, references and bandwidths of the negatives for one contrastive batch"""
        v1, v2, bi, pi, xp1, xp2 = d_; h = {"1a": enc(1, v1[0]), "1b": enc(1, v1[1]), "2a": enc(2, v2[0]), "2b": enc(2, v2[1]), "1p": enc(1, xp1)}; return h, dict(R1=torch.cat([f1(h["1a"]), f1(h["1b"])]), R2=torch.cat([f2(h["2a"]), f2(h["2b"])]), R2p=f2(enc(2, xp2))), (bi.to(dev), pi.to(dev))
    # before training: kernel diagnostic and first coefficients, on NCAL separate batches of the start (own seeds: the training batches stay those of Exp51KERNEL)
    gk = torch.Generator(dev).manual_seed(a.seed * 1000 + 735); dc = DataLoader(ds, batch_sampler=Balanced(G[1], NCAL, E.B, a.seed * 1000 + 730), num_workers=min(a.workers, 10), generator=torch.Generator().manual_seed(a.seed * 1000 + 731)); names = ("linear", *KERNELS); GA, GR, GS, PV = {k: [] for k in HEADS}, {}, {}, {}
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    for d_ in dc:
        with torch.no_grad():
            h, ref, mined = batch(d_, None); ix = torch.cat([i[torch.randint(len(i), (a.per_group,), device=dev, generator=gk)] for i in by]); sh = torch.randperm(len(ix), generator=gk, device=dev)
        o = O["gaussbal"]; L, _ = acquisition(h, o, ref, s, mined)
        for k in HEADS:
            ps = list(o[k].parameters()); GA[k].append(fl(torch.autograd.grad(L["R" if k[0] == "r" else k.upper()], ps, retain_graph=True))); z = o[k](pool[SRC[k]][ix]); g = gp[SRC[k]][ix]; KM = grams(z, med[k])
            for n in names:
                P, Ps = (penalties(z, g_, KIND[k])[0]["linear"] if n == "linear" else pen(KM[n], g_, KIND[k])["pen"] for g_ in (g, g[sh])); GR.setdefault((k, n), []).append(fl(torch.autograd.grad(P, ps, retain_graph=True))); GS.setdefault((k, n), []).append(fl(torch.autograd.grad(Ps, ps, retain_graph=True))); PV.setdefault((k, n), []).append((float(P), float(Ps)))
    torch.set_rng_state(rng[0]); torch.cuda.set_rng_state(rng[1]); D = {}; cs = lambda x, y: float(F.cosine_similarity(x, y, 0))      # noqa: E731
    for k in HEADS:
        lin = torch.stack(GR[k, "linear"]).mean(0); acq = float(np.median([float(x.norm()) for x in GA[k]]))
        for n in names:
            X_ = torch.stack(GR[k, n]); mu = X_.mean(0); c_ = cs(mu, lin); pv = np.array(PV[k, n]); half = cs(X_[::2].mean(0), X_[1::2].mean(0)); orth = mu - (mu @ lin) / (lin @ lin) * lin; O2 = [x.mean(0) - (x.mean(0) @ lin) / (lin @ lin) * lin for x in (X_[::2], X_[1::2])]
            D[f"{k}|{n}"] = dict(gradient_norm=float(mu.norm()), gradient_norm_per_batch=float(X_.norm(dim=1).median()), cos_linear=c_, orthogonal_norm=float(orth.norm()), orthogonal_share=float(orth.norm() / mu.norm()), orthogonal_reproducibility=cs(*O2), reproducibility=half, gradient_norm_random_groups=float(torch.stack(GS[k, n]).norm(dim=1).median()), penalty=float(pv[:, 0].mean()), penalty_random_groups=float(pv[:, 1].mean()), z=float((pv[:, 0].mean() - pv[:, 1].mean()) / pv[:, 1].std()), acquisition_norm=acq, implied_coefficient=coefficient([float(x.norm()) for x in GA[k]], [float(x.norm()) for x in GR[k, n]]))
    out.mkdir(parents=True, exist_ok=True); json.dump(dict(start=a.start, batches=NCAL, median_squared_distance=med, result=D), open(out / f"EXP51BAL_kernel_diagnostic{a.tag}.json", "w"), indent=1); print("head kernel | gradient norm | cos linear | orthogonal share (reproducibility) | random-group gradient | penalty (random groups) | coefficient")
    for q, v in D.items():
        print(f"  {q:10s} | {v['gradient_norm']:.2e} | {v['cos_linear']:.3f} | {v['orthogonal_share']:.2f} ({v['orthogonal_reproducibility']:.2f}) | {v['gradient_norm_random_groups']:.1e} | {v['penalty']:.4f} ({v['penalty_random_groups']:.4f}) | {v['implied_coefficient']:.1f}", flush=True)
    if a.diagnose:
        return
    first = {c: {k: D[f"{k}|{CONF[c]}"]["implied_coefficient"] for k in HEADS} for c in CONF}; coef = copy.deepcopy(first); clog = {c: [dict(step=0, **first[c])] for c in CONF}; run = {(c, k): ([], []) for c in CONF for k in HEADS}
    for c in CONF:
        diag(c, 0)
    for step, (v1, v2, bi, pi, xp1, xp2) in enumerate(dl):
        with torch.no_grad():
            h = {"1a": enc(1, v1[0]), "1b": enc(1, v1[1]), "2a": enc(2, v2[0]), "2b": enc(2, v2[1]), "1p": enc(1, xp1)}; ref = dict(R1=torch.cat([f1(h["1a"]), f1(h["1b"])]), R2=torch.cat([f2(h["2a"]), f2(h["2b"])]), R2p=f2(enc(2, xp2)))
            for b_, R in zip(buf, (ref["R1"], ref["R2"])):
                b_.append(R); del b_[:-8]
            if len(buf[0]) == 8 and step % E.CAL == 0:
                s = (E.calibrate(buf[1]), E.calibrate(buf[0]))
            ix = torch.cat([i[torch.randint(len(i), (a.per_group,), device=dev, generator=gc)] for i in by]); hc = {k: pool[k][ix] for k in (1, 2)}; gi = {k: gp[k][ix] for k in (1, 2)}
        mined = (bi.to(dev), pi.to(dev)); step += 1; log = step % 10 == 0 or step <= 20
        for c, kind in CONF.items():
            o = O[c]; L, mq = acquisition(h, o, ref, s, mined); q = {f"loss/L_{k}": v for k, v in L.items()}
            if step > 1 and (step - 1) % EVERY == 0:                 # same rule for the four heads, from the last EVERY updates
                for k in HEADS:
                    coef[c][k] = coefficient(*run[c, k], coef[c][k], first[c][k]); run[c, k][0].clear(); run[c, k][1].clear()
                clog[c].append(dict(step=step - 1, **coef[c]))
            for k in HEADS:
                ps = list(o[k].parameters()); z = o[k](hc[SRC[k]]); g = gi[SRC[k]]; KM = grams(z, med[k]); t = pen(KM[kind], g, KIND[k]); w = coef[c][k]
                gA = torch.autograd.grad(L["R" if k[0] == "r" else k.upper()], ps, retain_graph=True); gR = torch.autograd.grad(t["pen"], ps, retain_graph=True)
                for p, x, y in zip(ps, gA, gR):
                    p.grad = x + w * y.to(x.dtype)
                x, y = fl(gA), fl(gR); run[c, k][0].append(float(x.norm())); run[c, k][1].append(float(y.norm()))
                if log:
                    lin = fl(torch.autograd.grad(penalties(z, g, KIND[k])[0]["linear"], ps)); q |= {f"grad_acquisition/{k}": x.norm(), f"grad_removal_weighted/{k}": w * y.norm(), f"ratio_removal_over_acquisition/{k}": w * y.norm() / x.norm(), f"coefficient/{k}": w, f"grad_cos_acquisition_removal/{k}": F.cosine_similarity(x, y, 0), f"grad_cos_linear_kernel/{k}": F.cosine_similarity(lin, y, 0), f"loss_removal_weighted/{k}": w * t["pen"], f"train_kernel_within/{k}": t["W"], f"train_kernel_between/{k}": t["B"], f"train_kernel_total/{k}": t["V"], f"train_kernel_penalty/{k}": t["pen"]}
            opt[c].param_groups[0]["lr"] = a.lr * min(1.0, step / max(1, a.warmup)); opt[c].step()
            if log:
                q = {k: float(v) for k, v in q.items()} | {"mining/sim_u1_partner": float(mq["sim_mined"])}
                if not all(math.isfinite(v) for v in q.values()):
                    raise RuntimeError(f"non-finite value in {c} at step {step}: {q}")
                for k, v in q.items():
                    tb[c].add_scalar(k, v, step)
                hist[c].append(dict(step=step, **{k: float(f"{v:.5g}") for k, v in q.items()}))
            if step % 50 == 0 or step in (a.snap, a.steps):
                diag(c, step)
            if step == a.snap:
                save(c, ck(f"{name[c]}_at{step}"), step)
        if step % 100 == 0 or step == a.steps:
            print(f"step {step} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            for c in CONF:
                h_, v_ = hist[c][-1], vals[c][-1]; print(f"  {c:8s} L_R {h_['loss/L_R']:.3f} L_U1 {h_['loss/L_U1']:.3f} L_U2 {h_['loss/L_U2']:.3f} | coefficient " + " ".join(f"{k} {coef[c][k]:.1f}" for k in HEADS) + " | kernel (shuffled) " + " ".join(f"{k} {v_[f'kernel_penalty/{k}']:.4f} ({v_[f'kernel_penalty_shuffled/{k}']:.4f})" for k in HEADS), flush=True)
    for c in CONF:
        save(c, ck(name[c]), a.steps); json.dump(hist[c], open(ck(name[c]) / "train_log.json", "w")); tb[c].close(); (ck(name[c]) / "DONE").touch()
    print("DONE", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
