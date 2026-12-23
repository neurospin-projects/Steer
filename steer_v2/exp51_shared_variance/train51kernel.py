"""Exp51 kernel extension (B-nonlinear): kernel variance decomposition on all four heads. Start: Exp51EXT B-linear strong. Protocol: EXP51KERNEL_protocol_*.md
Encoders frozen; r1, r2, u1, u2 trained. The three configurations are trained in ONE process on the same batches and encoder outputs, each with its own heads and optimiser.
kernel      k(x, y) = mean over s in {1, 1/4, 1/16} of exp(-|x - y|^2 / (2 s m)),  m = median squared distance of that head at the start (fixed): a characteristic kernel with k(x, x) = 1
variance    V_k = 1 - mean K;   W_k = 1 - sum_c pi_c mean K_cc;   B_k = sum_c pi_c mean K_cc - mean K = 1/2 sum_cd pi_c pi_d MMD^2(c, d);   V_k = W_k + B_k exactly (all pairs, diagonal included)
removal     kernel5  r: 5 W_k / (V_k + eps),  u: 5 B_k / (V_k + eps)       linear5  r: 5 tr S_W / tr S_V,  u: 5 tr S_B / tr S_V       control  none
fixed       groups and conditional-negative references from Exp48 F, as in Exp51EXT; acquisition objectives and mining unchanged
    python3 steer_v2/exp51_shared_variance/train51kernel.py [--verify]"""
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
from train51full import HEADS, KIND, SRC, acquisition, penalties   # noqa: E402
from common import load, DATA                                      # noqa: E402

CONF = {"control": None, "linear5": "linear", "kernel5": "kernel"}; W_ = 5.0; SCALES, EPS = (1.0, 0.25, 0.0625), 1e-6


def gram_stats(K, g):
    """V, W, B of one kernel matrix with k(x, x) = 1"""
    u, ix, n = torch.unique(g, return_inverse=True, return_counts=True); A = F.one_hot(ix, len(u)).to(K.dtype); within = ((A.T @ K @ A).diagonal() / n).sum() / len(g); return 1 - K.mean(), 1 - within, within - K.mean()


def sqdist(z):
    z = z.double(); n = (z * z).sum(1); return (n[:, None] + n[None] - 2 * z @ z.T).clamp(min=0)


def kernel_stats(z, g, m, kind, per_scale=False):
    D = sqdist(z); q = [gram_stats(torch.exp(-D / (2 * s * m)), g) for s in SCALES]; V, W, B = (sum(t[i] for t in q) / len(q) for i in range(3)); out = dict(V=V, W=W, B=B, pen=(W if kind == "W" else B) / (V + EPS))
    if per_scale:
        out["scales"] = [(t[1] if kind == "W" else t[2]) / (t[0] + EPS) for t in q]
    return out


def verify():
    torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"; ok = True; N = lambda *s: torch.randn(*s, device=dev, dtype=torch.float64); K_, n, d = 15, 1920, 128; g = torch.arange(n, device=dev) % K_      # noqa: E731
    z = F.normalize(N(n, d) + 1.5 * N(K_, d)[g], dim=1); m = float(sqdist(z[:1000]).median()); D = sqdist(z); K = sum(torch.exp(-D / (2 * s * m)) for s in SCALES) / 3; q = kernel_stats(z, g, m, "B"); e = abs(float(q["V"] - q["W"] - q["B"])); ok &= e < 1e-12; print(f"V_k = W_k + B_k: {e:.1e}")
    M = torch.stack([torch.stack([K[g == a][:, g == b].mean() for b in range(K_)]) for a in range(K_)]); mm = M.diagonal()[:, None] + M.diagonal()[None] - 2 * M; e = abs(float(q["B"] - mm.sum() / (2 * K_ ** 2))); ok &= e < 1e-12; print(f"B_k = weighted sum of squared MMDs between groups: {e:.1e}")
    x = N(40, 5).requires_grad_(True)
    for k in "WB":
        r = torch.autograd.gradcheck(lambda t: kernel_stats(t, g[:40] % 4, 3.0, k)["pen"], (x,), eps=1e-6, atol=1e-6); ok &= bool(r); print(f"gradient of the normalised penalty ({k}) against finite differences:", r)
    # unique head: identical group means, different covariances (each group is spread along its own directions)
    s = torch.ones(K_, d, device=dev, dtype=torch.float64)
    for c in range(K_):
        s[c, 8 * c:8 * c + 8] = 3.0
    y = N(n, d) * s[g]; y = torch.cat([y[: n // 2], -y[: n // 2]]); gy = torch.cat([g[: n // 2]] * 2); y = F.normalize(y, dim=1); m = float(sqdist(y[:1000]).median()); pm = lambda f: [float(f(gy[torch.randperm(n, device=dev)])) for _ in range(20)]      # noqa: E731
    lin, lsh = float(penalties(y, gy, "B")[0]["linear"]), pm(lambda h: penalties(y, h, "B")[0]["linear"]); ker, ksh = float(kernel_stats(y, gy, m, "B")["pen"]), pm(lambda h: kernel_stats(y, h, m, "B")["pen"]); zs = (ker - np.mean(ksh)) / np.std(ksh); ok &= zs > 5 and lin < np.mean(lsh); print(f"groups with equal means and different covariances: linear B/V {lin:.4f} (shuffled {np.mean(lsh):.4f}); kernel B/V {ker:.4f} (shuffled {np.mean(ksh):.4f} +- {np.std(ksh):.5f}, z = {zs:.0f})")
    t = y.clone().requires_grad_(True); a, b = torch.autograd.grad(kernel_stats(t, gy, m, "B")["pen"], t)[0], torch.autograd.grad(penalties(t, gy, "B")[0]["linear"], t)[0]; print(f"  gradient norm on z: kernel {float(a.norm()):.1e}, linear {float(b.norm()):.1e}"); ok &= float(a.norm()) > 10 * float(b.norm())
    for i, sc in enumerate(SCALES):
        v = [float(kernel_stats(y, h, m, "B", True)["scales"][i]) for h in [gy] + [gy[torch.randperm(n, device=dev)] for _ in range(20)]]; print(f"  scale {sc}: B/V {v[0]:.4f}, z against shuffled {(v[0] - np.mean(v[1:])) / np.std(v[1:]):.0f}")
    # shared head: private signal of decreasing size next to 14 group directions
    c = F.normalize(N(K_, 14), dim=1)[g]; print("shared head, private standard deviation per direction | linear W/V | kernel W/V")
    for sd in (.03, .01, .003, .001):
        w = F.normalize(torch.cat([c, sd * N(n, d - 14)], 1), dim=1); mw = float(sqdist(w[:1000]).median()); print(f"  {sd:5} | {float(penalties(w, g, 'W')[0]['linear']):.5f} | {float(kernel_stats(w, g, mw, 'W')['pen']):.5f}")
    mod = E.make("red128", 42, dev); o = {k: mod[f"proj_{k}"] for k in HEADS}; h = {k: F.normalize(torch.randn(64, 256, device=dev), dim=1) for k in ("1a", "1b", "1p", "2a", "2b")}; R = {k: torch.randn(128, 128, device=dev) for k in ("R1", "R2")} | {"R2p": torch.randn(64, 128, device=dev)}; i = torch.arange(64, device=dev)
    L, _ = acquisition(h, o, R, (.6, .6), (i, i + 100)); P = {k: kernel_stats(o[k](h["1a"]), i % 8, 1.0, KIND[k])["pen"] for k in HEADS}
    for nm, l_, want in [("L_R", L["R"], {"r1", "r2"}), ("L_U1", L["U1"], {"u1"}), ("L_U2", L["U2"], {"u2"})] + [(f"kernel({k})", P[k], {k}) for k in HEADS]:
        got = {k for k in HEADS if any(t is not None and float(t.abs().sum()) > 0 for t in torch.autograd.grad(l_, list(o[k].parameters()), retain_graph=True, allow_unused=True))}; ok &= got == want; print(f"routing {nm} -> {sorted(got)}", "OK" if got == want else "WRONG")
    print("VERIFY", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--start", default="exp51_full_linear5_s42"); ap.add_argument("--ref", default="exp48_red128_condmine_s42"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--snap", type=int, default=300); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=20); ap.add_argument("--per-group", type=int, default=128); ap.add_argument("--workers", type=int, default=22); ap.add_argument("--tag", default=""); ap.add_argument("--verify", action="store_true"); a = ap.parse_args()
    if a.verify:
        verify()
    from torch.utils.tensorboard import SummaryWriter
    from diag48 import groups
    from probe_encoders import Imgs
    dev, t0 = "cuda", time.time(); root = E.PHASES["exp29"].parent; out = root / "exp51_shared_variance"; name = {c: f"exp51_kern{a.tag}_{c}_s{a.seed}" for c in CONF}; ck = lambda n: root / "checkpoints" / n      # noqa: E731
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
        tb[c].add_text("config", json.dumps(vars(a) | dict(configuration=c, weight=W_, scales=SCALES, median_squared_distance=med, eps=EPS, groups=info)))

    @torch.no_grad()
    def diag(c, step):
        q = {}; Z = {k: O[c][k](Hv[SRC[k]]) for k in HEADS}; Z0.setdefault("z", Z)
        for k in HEADS:
            z = Z[k]; p, V = penalties(O[c][k](pool[SRC[k]]), gp[SRC[k]], KIND[k]); w = torch.linalg.eigvalsh(V).clamp(min=0).flip(0); pr = w / w.sum(); y, gy = O[c][k](pool[SRC[k]][mon]), gp[SRC[k]][mon]; t = kernel_stats(y, gy, med[k], KIND[k], True); assert abs(float(t["V"] - t["W"] - t["B"])) < 1e-9, "V_k != W_k + B_k"
            sh = [kernel_stats(y, gy[i], med[k], KIND[k], True) for i in shuf]; sl = [penalties(y, gy[i], KIND[k])[0]["linear"] for i in shuf]; f = lambda v: torch.stack(v)      # noqa: E731
            q |= {f"kernel_within/{k}": t["W"], f"kernel_between/{k}": t["B"], f"kernel_total/{k}": t["V"], f"kernel_penalty/{k}": t["pen"], f"kernel_penalty_shuffled/{k}": f([x["pen"] for x in sh]).mean(), f"kernel_z_against_shuffled/{k}": (t["pen"] - f([x["pen"] for x in sh]).mean()) / f([x["pen"] for x in sh]).std(),
                  f"linear_within/{k}": p["W"], f"linear_between/{k}": p["B"], f"linear_total/{k}": p["V"], f"linear_penalty/{k}": p["linear"], f"linear_penalty_monitor_sample/{k}": penalties(y, gy, KIND[k])[0]["linear"], f"linear_penalty_shuffled/{k}": f(sl).mean(), f"eig_erank/{k}": torch.exp(-(pr * torch.log(pr + 1e-30)).sum()), f"eig_min/{k}": w[-1], f"eig_max/{k}": w[0], f"eig_directions_below_1e-4/{k}": (w < 1e-4).float().sum(),
                  f"collapse_mean_cos/{k}": F.cosine_similarity(z, z.mean(0)[None]).mean(), f"collapse_dead_dimensions/{k}": (z.std(0) < 1e-4).float().sum(), f"drift_1_minus_cos/{k}": 1 - F.cosine_similarity(z, Z0["z"][k]).mean()}
            for i, sc in enumerate(SCALES):
                e = f([x["scales"][i] for x in sh]); q |= {f"kernel_penalty_scale_{sc}/{k}": t["scales"][i], f"kernel_z_scale_{sc}/{k}": (t["scales"][i] - e.mean()) / e.std()}
        S = Z["r1"] @ Z["r2"].T; same = Gv[1][:, None] == Gv[1][None]; dg = S.diagonal()[:, None]; q |= {"val/L_R": E.infonce_cross(Z["r1"], Z["r2"]), "retrieval_matched/R1": ((S > dg).sum(1) < 1).float().mean(), "retrieval_matched/R10": ((S > dg).sum(1) < 10).float().mean(), "retrieval_same_group/P1": same[torch.arange(len(S)), S.argmax(1)].float().mean()}
        dr = max(float((v.state_dict()[n].float() - t.float()).abs().max()) for k, v in m.items() for n, t in start[k].items()); assert dr == 0, "a frozen part changed"; q["frozen_max_parameter_change"] = dr; q = {k: float(v) for k, v in q.items()}
        for k, v in q.items():
            tb[c].add_scalar(k, v, step)
        vals[c].append(dict(step=step, **q))

    def save(c, path, n):
        path.mkdir(parents=True, exist_ok=True)
        for k, v in m.items():
            torch.save((O[c][k[5:]] if k.startswith("proj_") and k[5:] in HEADS else v).state_dict(), path / f"{k}.pth")
        json.dump({k: v for k, v in cfg.items() if k not in ("val", "exp51full", "groups")} | dict(name=path.name, start=a.start, exp51kernel=vars(a), configuration=c, removal=CONF[c], removal_weight=W_ if CONF[c] else 0, eps=EPS, kernel_scales=SCALES, median_squared_distance=med, stage="kernel variance removal, four heads", steps_done=n, groups=info, val=vals[c], minutes=(time.time() - t0) / 60, command=" ".join(sys.argv)), open(path / "config.json", "w"), indent=1)

    for c in CONF:
        diag(c, 0)
    v_ = vals["control"][0]; print("start: kernel penalty (shuffled groups), z per scale | " + " | ".join(f"{k} {v_[f'kernel_penalty/{k}']:.4f} ({v_[f'kernel_penalty_shuffled/{k}']:.4f}) z " + "/".join(f"{v_[f'kernel_z_scale_{sc}/{k}']:.0f}" for sc in SCALES) for k in HEADS), flush=True)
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
            for k in HEADS:
                ps = list(o[k].parameters()); z = o[k](hc[SRC[k]]); g = gi[SRC[k]]; P = {}
                if log or kind == "linear":
                    P["linear"] = penalties(z, g, KIND[k])[0]["linear"]
                if log or kind == "kernel":
                    t = kernel_stats(z, g, med[k], KIND[k]); P["kernel"] = t["pen"]
                gA = torch.autograd.grad(L["R" if k[0] == "r" else k.upper()], ps, retain_graph=True); gR = {n: torch.autograd.grad(v, ps, retain_graph=True) for n, v in P.items()}
                for i, (p, x) in enumerate(zip(ps, gA)):
                    p.grad = x + W_ * gR[kind][i].to(x.dtype) if kind else x.clone()
                if log:                                              # both penalties are measured in every configuration; only `kind` is applied
                    fl = lambda g_: torch.cat([t_.flatten() for t_ in g_]).double(); x = fl(gA); q |= {f"grad_acquisition/{k}": x.norm(), f"train_kernel_within/{k}": t["W"], f"train_kernel_between/{k}": t["B"], f"train_kernel_total/{k}": t["V"]}      # noqa: E731
                    for n in P:
                        y = fl(gR[n]); q |= {f"grad_{n}_weighted/{k}": W_ * y.norm(), f"grad_cos_acquisition_{n}/{k}": F.cosine_similarity(x, y, 0), f"train_{n}_penalty/{k}": P[n]}
                    q[f"grad_cos_linear_kernel/{k}"] = F.cosine_similarity(fl(gR["linear"]), fl(gR["kernel"]), 0)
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
                h_, v_ = hist[c][-1], vals[c][-1]; print(f"  {c:8s} L_R {h_['loss/L_R']:.3f} L_U1 {h_['loss/L_U1']:.3f} L_U2 {h_['loss/L_U2']:.3f} | linear " + " ".join(f"{k} {v_[f'linear_penalty/{k}']:.4f}" for k in HEADS) + " | kernel (shuffled) " + " ".join(f"{k} {v_[f'kernel_penalty/{k}']:.4f} ({v_[f'kernel_penalty_shuffled/{k}']:.4f})" for k in HEADS), flush=True)
    for c in CONF:
        save(c, ck(name[c]), a.steps); json.dump(hist[c], open(ck(name[c]) / "train_log.json", "w")); tb[c].close(); (ck(name[c]) / "DONE").touch()
    print("DONE", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
