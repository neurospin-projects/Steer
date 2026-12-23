"""Exp51 extension: variance-based removal on all four heads, linear or whitened. Start: Exp48 F. Protocol: EXP51EXT_protocol_*.md
Encoders frozen; r1, r2, u1, u2 trained. The four configurations are trained in ONE process on the same batches and the same encoder outputs, each with its own heads and optimiser.
acquisition (unchanged)  r1, r2: InfoNCE(r1, r2);  u1: conditional unified objective of F with mined partners;  u2: conditional SimCLR.
                         The weights of the negatives use r1, r2 of the STARTING checkpoint (frozen copies)
groups (fixed, no labels) from the starting checkpoint: r1 and u1 use groups of r2;  r2 and u2 use groups of r1
removal  linear    r: tr(S_W) / tr(S_V)                 u: tr(S_B) / tr(S_V)
         whitened  r: tr[(S_V + eps I)^-1 S_W] / d      u: tr[(S_V + eps I)^-1 S_B] / d          (gradients through both terms, Cholesky solve in float64)
         covariances on 128 rows per group (1,920 for 15 groups) drawn from cached encoder outputs of 4 augmented views of the 9,600 training pairs
    python3 steer_v2/exp51_shared_variance/train51full.py [--verify]
"""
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
from common import load, DATA                                      # noqa: E402

CONF = {"control": (None, 0.0), "linear": ("linear", 1.0), "linear5": ("linear", 5.0), "white": ("white", 1.0)}
HEADS, KIND, SRC = ("r1", "r2", "u1", "u2"), {"r1": "W", "r2": "W", "u1": "B", "u2": "B"}, {"r1": 1, "u1": 1, "r2": 2, "u2": 2}; EPS = 1e-6


def covariances(z, g):
    """within-group, between-group and total covariance (S_V = S_W + S_B), float64"""
    z = z.double(); u, ix, n = torch.unique(g, return_inverse=True, return_counts=True); mu = torch.zeros(len(u), z.shape[1], device=z.device, dtype=z.dtype).index_add(0, ix, z) / n[:, None]
    a, b = z - mu[ix], (mu[ix] - z.mean(0)); return a.T @ a / len(z), b.T @ b / len(z)


def penalties(z, g, kind, eps=EPS):
    W, B = covariances(z, g); V = W + B; N = W if kind == "W" else B; d = V.shape[0]
    white = torch.cholesky_solve(N, torch.linalg.cholesky(V + eps * torch.eye(d, device=V.device, dtype=V.dtype))).diagonal().sum() / d
    return dict(linear=N.trace() / (V.trace() + 1e-12), white=white, W=W.trace(), B=B.trace(), V=V.trace()), V


def acquisition(h, o, ref, s, mined):
    """h: encoder outputs of the batch; o: heads. The same objectives as Exp48 F at full conditional weight."""
    r1, r2, u1a, u1b, u2a, u2b = o["r1"](h["1a"]), o["r2"](h["2a"]), o["u1"](h["1a"]), o["u1"](h["1b"]), o["u2"](h["2a"]), o["u2"](h["2b"])
    LU1, q = E.cond_unified(u1a, u1b, o["u1"](h["1p"]), ref["R2"], ref["R2p"], *mined, s[0], 1.0, 1.0)
    return {"R": E.infonce_cross(r1, r2), "U1": LU1, "U2": E.cond_simclr(u2a, u2b, E.kernel(ref["R1"], s[1]))}, q


def verify():
    torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"; ok = True; n, K, d = 1920, 15, 128; g = torch.arange(n, device=dev) % K
    z = torch.randn(n, d, device=dev, dtype=torch.float64) * .09; z[:, :14] += .3 * torch.randn(K, 14, device=dev, dtype=torch.float64)[g]; W, B = covariances(z, g); c = z - z.mean(0); e = float((W + B - c.T @ c / n).abs().max()); ok &= e < 1e-12; print("S_W + S_B = S_V:", e)
    x = z[:200, :6].clone().requires_grad_(True); gg = g[:200]
    for k in "WB":
        r = torch.autograd.gradcheck(lambda t: penalties(t, gg, k)[0]["white"], (x,), eps=1e-6, atol=1e-5); ok &= bool(r); print(f"gradient of the whitened penalty ({k}) against finite differences:", r)
    print("rescaling one private coordinate (std 0.09) of a shared head / one group-dependent coordinate of a unique head; its own contribution, relative to scale 1")
    print("scale | variance / eps | linear W | whitened W | linear B | whitened B")
    def part(k, col, f):                                             # contribution of that coordinate = penalty with it minus penalty without its unwanted part
        y = z.clone(); y[:, col] *= f; W, B = covariances(y, g); V = W + B; N = W if k == "W" else B; return float(N[col, col] / V.trace()), float(N[col, col] / (V[col, col] + EPS)), float(V[col, col])
    for f in (1, .3, .1, .03, .01, .003, .001):
        a, b = part("W", 50, f), part("B", 3, f); a1, b1 = part("W", 50, 1), part("B", 3, 1); print(f"{f:5} | {a[2] / EPS:9.2g} | {a[0] / a1[0]:.4f} | {a[1] / a1[1]:.4f} | {b[0] / b1[0]:.4f} | {b[1] / b1[1]:.4f}")
        if f == .1:
            ok &= a[0] / a1[0] < .02 and a[1] / a1[1] > .97
    y = z.clone(); y[:, 50] *= .1; p, q = penalties(z, g, "W")[0], penalties(y, g, "W")[0]; e = abs(float(q["white"] / p["white"]) - 1); ok &= e < .001; print(f"full whitened penalty after shrinking that coordinate 10 times: relative change {e:.1e}")
    A = torch.randn(d, d, device=dev, dtype=torch.float64); p, q = (penalties(t, g, "B", 1e-14)[0]["white"] for t in (z, z @ A)); ok &= abs(float(p - q)) < 1e-6; print("invariance to an invertible mixing (eps -> 0):", abs(float(p - q)))
    w, b = penalties(z, g, "W", 1e-14)[0]["white"], penalties(z, g, "B", 1e-14)[0]["white"]; print(f"bounds for 15 groups in 128 dimensions: whitened W = {float(w):.3f} >= {(d - K + 1) / d:.3f}; whitened B = {float(b):.3f} <= {(K - 1) / d:.3f}"); ok &= float(w) >= (d - K + 1) / d - 1e-9 and float(b) <= (K - 1) / d + 1e-9
    pure = z.clone(); pure[:, 14:] *= 1e-4; pure[:, :14] = .3 * torch.randn(K, 14, device=dev, dtype=torch.float64)[g] + 1e-4 * torch.randn(n, 14, device=dev, dtype=torch.float64); print(f"a perfect shared head (14 shape directions, everything else below eps): whitened W = {float(penalties(pure, g, 'W')[0]['white']):.3f}")
    m = E.make("red128", 42, dev); o = {k: m[f"proj_{k}"] for k in HEADS}; h = {k: F.normalize(torch.randn(64, 256, device=dev), dim=1) for k in ("1a", "1b", "1p", "2a", "2b")}; R = {k: torch.randn(128, 128, device=dev) for k in ("R1", "R2")} | {"R2p": torch.randn(64, 128, device=dev)}; i = torch.arange(64, device=dev)
    L, _ = acquisition(h, o, R, (.6, .6), (i, i + 100)); P = {k: penalties(o[k](h["1a"]), i % 8, KIND[k])[0]["white"] for k in HEADS}
    for nm, l_, want in [("L_R", L["R"], {"r1", "r2"}), ("L_U1", L["U1"], {"u1"}), ("L_U2", L["U2"], {"u2"})] + [(f"D({k})", P[k], {k}) for k in HEADS]:
        got = {k for k in HEADS if any(t is not None and float(t.abs().sum()) > 0 for t in torch.autograd.grad(l_, list(o[k].parameters()), retain_graph=True, allow_unused=True))}; ok &= got == want; print(f"routing {nm} -> {sorted(got)}", "OK" if got == want else "WRONG")
    print("VERIFY", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--start", default="exp48_red128_condmine_s42"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--snap", default="300"); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--per-group", type=int, default=128); ap.add_argument("--workers", type=int, default=22); ap.add_argument("--tag", default=""); ap.add_argument("--verify", action="store_true"); a = ap.parse_args()
    if a.verify:
        verify()
    from torch.utils.tensorboard import SummaryWriter
    from diag48 import groups
    from probe_encoders import Imgs
    dev, t0 = "cuda", time.time(); root = E.PHASES["exp29"].parent; out = root / "exp51_shared_variance"; name = {c: f"exp51_full{a.tag}_{c}_s{a.seed}" for c in CONF}; ck = lambda c: root / "checkpoints" / name[c]      # noqa: E731
    if all((ck(c) / "DONE").exists() for c in CONF):
        print("already trained"); return
    E.set_seed(a.seed); m, cfg = load(str(root / "checkpoints" / a.start), "final", dev); assert cfg["arch"] == "red128" and cfg["unique"] == "condmine" and cfg["seed"] == a.seed, "starts from Exp48 F"
    for v in m.values():
        v.eval(); v.requires_grad_(False)
    start = {k: {n: t.clone() for n, t in v.state_dict().items()} for k, v in m.items()}; enc = lambda k, x: m[f"enc_m{k}"](x.to(dev, non_blocking=True))      # noqa: E731    m keeps the STARTING heads = the fixed references
    XTRA = str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"); ds = E.MinedViews(DATA, XTRA, np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]); plain = E.T.ExpandedTrain(DATA, XTRA); assert len(ds) == 9600
    val = json.load(open(os.path.join(DATA, "metadata.json")))[E.N_TRAIN:E.N_TRAIN + 200]; pic = lambda rec, k: DataLoader(Imgs(DATA, rec, k), batch_size=250, num_workers=a.workers)      # noqa: E731
    with torch.no_grad():
        R0 = {k: torch.cat([m[f"proj_r{k}"](enc(k, x)) for x in pic(ds.records, f"M{k}_path")]).cpu().numpy() for k in (1, 2)}; Hv = {k: torch.cat([enc(k, x) for x in pic(val, f"M{k}_path")]) for k in (1, 2)}; r0v = {k: m[f"proj_r{k}"](Hv[k]).cpu().numpy() for k in (1, 2)}
        pool, order = {1: [], 2: []}, []                              # cached encoder outputs for the covariances: 2 passes x 2 views
        for p_ in range(2):
            for v1, v2 in DataLoader(plain, batch_size=256, num_workers=a.workers, generator=torch.Generator().manual_seed(a.seed * 1000 + 520 + p_)):
                for x1, x2 in zip(v1, v2):
                    pool[1].append(enc(1, x1)); pool[2].append(enc(2, x2))
            n_ = len(plain); order += [torch.arange(i, min(i + 256, n_)).repeat(2) for i in range(0, n_, 256)]
    pool = {k: torch.cat(v) for k, v in pool.items()}; order = torch.cat(order); assert len(order) == len(pool[1]) == 38400
    G, Gv, info_g = {}, {}, {}
    for k in (1, 2):
        M, K, sil = groups(R0[3 - k], 0); G[k] = M[K].labels_; Gv[k] = torch.tensor(M[K].predict(r0v[3 - k]), device=dev).long(); info_g[f"r{k}, u{k}"] = dict(source=f"r{3 - k}", K=K, silhouette=sil[K], sizes=np.bincount(G[k]).tolist())
    gp = {k: torch.tensor(G[k])[order].to(dev).long() for k in (1, 2)}; by = [torch.nonzero(gp[1] == c).squeeze(1) for c in torch.unique(gp[1])]; gc = torch.Generator(dev).manual_seed(a.seed * 1000 + 525)
    print("groups", {k: (v["source"], v["K"], min(v["sizes"]), max(v["sizes"])) for k, v in info_g.items()}, "covariance rows", a.per_group * len(by), f"{time.time() - t0:.0f} s", flush=True)
    dl = DataLoader(ds, batch_sampler=Balanced(G[1], a.steps, E.B, a.seed * 1000 + 510), num_workers=a.workers, pin_memory=True, generator=torch.Generator().manual_seed(a.seed * 1000 + 511))
    O = {c: {k: copy.deepcopy(m[f"proj_{k}"]).requires_grad_(True) for k in HEADS} for c in CONF}; opt = {c: torch.optim.AdamW([p for k in HEADS for p in O[c][k].parameters()], lr=a.lr, weight_decay=1e-4) for c in CONF}
    tb = {c: SummaryWriter(str(out / "tb" / name[c])) for c in CONF}; hist, vals = {c: [] for c in CONF}, {c: [] for c in CONF}; s, buf = tuple(cfg["bandwidth"]), ([], []); snaps = {int(x) for x in a.snap.split(",") if x and int(x) < a.steps}; Z0 = {}
    for c in CONF:
        tb[c].add_text("config", json.dumps(vars(a) | dict(configuration=c, removal=CONF[c][0], weight=CONF[c][1], eps=EPS, groups=info_g)))

    @torch.no_grad()
    def diag(c, step):
        q = {}; Z = {k: O[c][k](Hv[SRC[k]]) for k in HEADS}
        if not Z0:
            Z0.update(Z)
        for k in HEADS:
            z = Z[k]; big = torch.cat([O[c][k](x) for x in pool[SRC[k]].split(9600)]); p, V = penalties(big, gp[SRC[k]], KIND[k]); ev = torch.linalg.eigvalsh(V).clamp(min=0).flip(0); pr = ev / ev.sum()
            q |= {f"pool_variance_within/{k}": p["W"], f"pool_variance_between/{k}": p["B"], f"pool_variance_total/{k}": p["V"], f"pool_penalty_linear/{k}": p["linear"], f"pool_penalty_white/{k}": p["white"], f"eig_erank/{k}": torch.exp(-(pr * torch.log(pr + 1e-30)).sum()), f"eig_max/{k}": ev[0], f"eig_median/{k}": ev[len(ev) // 2], f"eig_min/{k}": ev[-1],
                  f"escape_directions_below_eps/{k}": (ev < EPS).float().sum(), f"escape_directions_below_100eps/{k}": (ev < 100 * EPS).float().sum(), f"escape_weight_kept_by_regularisation/{k}": (ev / (ev + EPS)).mean()}      # 1 = eps plays no role
            for e_ in (1e-4, 1e-5, 1e-7, 1e-8):
                q[f"escape_white_at_eps_{e_:.0e}/{k}"] = penalties(big, gp[SRC[k]], KIND[k], e_)[0]["white"]
            q |= {f"rep_mean_cos/{k}": F.cosine_similarity(z, z.mean(0)[None]).mean(), f"drift_1_minus_cos/{k}": 1 - F.cosine_similarity(z, Z0[k]).mean()}; tb[c].add_histogram(f"eig_log10_spectrum/{k}", torch.log10(ev.clamp(min=1e-12)), step)
        S = Z["r1"] @ Z["r2"].T; same = Gv[1][:, None] == Gv[1][None]; dg = S.diagonal()[:, None]
        q |= {"val/L_R": E.infonce_cross(Z["r1"], Z["r2"]), "retrieval_matched/R1": ((S > dg).sum(1) < 1).float().mean(), "retrieval_matched/R10": ((S > dg).sum(1) < 10).float().mean(), "retrieval_same_group/P1": same[torch.arange(len(S)), S.argmax(1)].float().mean(), "retrieval_matched/R1_among_same_group": (((S > dg) & same).sum(1) < 1).float().mean()}
        dr = max(float((v.state_dict()[n].float() - t.float()).abs().max()) for k, v in m.items() for n, t in start[k].items()); assert dr == 0, "a frozen part changed"; q["frozen_max_parameter_change"] = dr
        q = {k: float(v) for k, v in q.items()}
        for k, v in q.items():
            tb[c].add_scalar(k, v, step)
        vals[c].append(dict(step=step, **q))

    def save(c, path, n):
        path.mkdir(parents=True, exist_ok=True)
        for k, v in m.items():
            torch.save((O[c][k[5:]] if k[5:] in HEADS and k.startswith("proj_") else v).state_dict(), path / f"{k}.pth")
        json.dump(cfg | dict(name=path.name, exp51full=vars(a), configuration=c, removal=CONF[c][0], removal_weight=CONF[c][1], eps=EPS, stage="variance removal, four heads", steps_done=n, groups=info_g, val=vals[c], minutes=(time.time() - t0) / 60, command=" ".join(sys.argv)), open(path / "config.json", "w"), indent=1)

    for c in CONF:
        diag(c, 0)
    for step, (v1, v2, bi, pi, xp1, xp2) in enumerate(dl):
        with torch.no_grad():
            h = {"1a": enc(1, v1[0]), "1b": enc(1, v1[1]), "2a": enc(2, v2[0]), "2b": enc(2, v2[1]), "1p": enc(1, xp1)}; f1, f2 = m["proj_r1"], m["proj_r2"]; ref = dict(R1=torch.cat([f1(h["1a"]), f1(h["1b"])]), R2=torch.cat([f2(h["2a"]), f2(h["2b"])]), R2p=f2(enc(2, xp2)))
            for b_, R in zip(buf, (ref["R1"], ref["R2"])):
                b_.append(R); del b_[:-8]
            if len(buf[0]) == 8 and step % E.CAL == 0:
                s = (E.calibrate(buf[1]), E.calibrate(buf[0]))
            ix = torch.cat([i[torch.randint(len(i), (a.per_group,), device=dev, generator=gc)] for i in by]); hc = {k: pool[k][ix] for k in (1, 2)}; gi = {k: gp[k][ix] for k in (1, 2)}
        mined = (bi.to(dev), pi.to(dev)); step += 1; log = step % 10 == 0 or step <= 20
        for c, (kind, w) in CONF.items():
            o = O[c]; L, mq = acquisition(h, o, ref, s, mined); P = {k: penalties(o[k](hc[SRC[k]]), gi[SRC[k]], KIND[k])[0] for k in HEADS}; q = {f"loss/L_{k}": v for k, v in L.items()}
            for k in HEADS:
                ps = list(o[k].parameters()); gA = torch.autograd.grad(L["R" if k[0] == "r" else k.upper()], ps, retain_graph=True); gR = torch.autograd.grad(P[k][kind or "linear"], ps, retain_graph=True)      # control: measured only
                for p, x, y in zip(ps, gA, gR):
                    p.grad = x + w * y.to(x.dtype) if kind else x.clone()
                if log:
                    x, y = (torch.cat([t.flatten() for t in g]).double() for g in (gA, gR)); q |= {f"grad_acquisition/{k}": x.norm(), f"grad_removal_weighted/{k}": (w or 1.0) * y.norm(), f"grad_cos_acquisition_removal/{k}": F.cosine_similarity(x, y, 0), f"penalty_linear/{k}": P[k]["linear"], f"penalty_white/{k}": P[k]["white"], f"variance_within/{k}": P[k]["W"], f"variance_between/{k}": P[k]["B"], f"variance_total/{k}": P[k]["V"]}
            opt[c].param_groups[0]["lr"] = a.lr * min(1.0, step / max(1, a.warmup)); opt[c].step()
            if log:
                q = {k: float(v) for k, v in q.items()} | {"mining/sim_u1_partner": float(mq["sim_mined"]), "train/lr": opt[c].param_groups[0]["lr"]}
                if not all(math.isfinite(v) for v in q.values()):
                    raise RuntimeError(f"non-finite value in {c} at step {step}: {q}")
                for k, v in q.items():
                    tb[c].add_scalar(k, v, step)
                hist[c].append(dict(step=step, **{k: float(f"{v:.5g}") for k, v in q.items()}))
            if step % 50 == 0 or step in snaps or step == a.steps:
                diag(c, step)
            if step in snaps:
                save(c, root / "checkpoints" / f"{name[c]}_at{step}", step)
        if step % 100 == 0 or step == a.steps:
            print(f"step {step} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            for c in CONF:
                h_, v_ = hist[c][-1], vals[c][-1]; print(f"  {c:8s} L_R {h_['loss/L_R']:.3f} L_U1 {h_['loss/L_U1']:.3f} L_U2 {h_['loss/L_U2']:.3f} | linear " + " ".join(f"{k} {v_[f'pool_penalty_linear/{k}']:.3f}" for k in HEADS) + " | whitened " + " ".join(f"{k} {v_[f'pool_penalty_white/{k}']:.3f}" for k in HEADS) + " | below eps " + " ".join(f"{v_[f'escape_directions_below_eps/{k}']:.0f}" for k in HEADS), flush=True)
    for c in CONF:
        save(c, ck(c), a.steps); json.dump(hist[c], open(ck(c) / "train_log.json", "w")); tb[c].close(); (ck(c) / "DONE").touch()
    print("DONE", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
