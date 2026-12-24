"""Exp51 compactness extension: can within-group compactness organise the unique heads so that PCA removes shape from them? Start: Exp51BAL B. Protocol: EXP51CPT_protocol_*.md
Encoders, r1 and r2 frozen; u1 and u2 trained. Everything of Exp51BAL B is kept: contrastive objectives, Gaussian + polynomial between-group penalty, its last coefficients, first values (cap), bandwidths, groups.
  control   (A) continue Exp51BAL B
  compact   (B) the same + D_compact(u_i) = E_pairs ||u_a - u_b||^2 / (2 V + eps)      1 for random pairs, 0 if both members of every pair coincide
Pairs: the per-cluster partners of Exp47B (hand-crafted descriptors; deformation for u1, texture for u2). For each image, the M = 5 most similar partners that lie in ANOTHER recovered shape group; one is drawn at each update. No labels.
V = total variance of the same anchors and partners. Coefficient of D_compact: the rule of Exp51BAL (0.5 x median acquisition gradient / median compactness gradient, 20 batches, then every 50 updates, x2 limit, cap x10).
A and B use identical batches, views and samples.      python3 steer_v2/exp51_shared_variance/train51cpt.py [--verify]"""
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

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from train51bal import grams, pen, coefficient, E, Balanced, acquisition, penalties, load, DATA, RHO, NCAL, EVERY, SCALES, EPS      # noqa: E402

CONF = ("control", "compact"); UH = ("u1", "u2"); M_ = 5; ASSET = os.path.join(HERE, "..", "exp47b_bottleneck", "assets", "balanced9600_s42.npz")


def compact(za, zb):
    za, zb = za.double(), zb.double(); z = torch.cat([za, zb]); V = (z - z.mean(0)).pow(2).sum(1).mean(); D = (za - zb).pow(2).sum(1).mean(); return D / (2 * V + EPS), D, V


def choose(p, s, clusters, g, M=M_):
    """the M most similar partners per image among the other clusters, never in the anchor's recovered shape group"""
    n = np.arange(len(p)); p = p.astype(int); s = s.astype(np.float32).copy(); s[n, clusters] = -np.inf; s[g[p] == g[:, None]] = -np.inf; o = np.argsort(-s, 1, kind="stable")[:, :M]; assert np.isfinite(np.take_along_axis(s, o, 1)).all(), "an image has too few partners"
    return np.take_along_axis(p, o, 1), np.take_along_axis(s, o, 1)


def verify():
    torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"; bad = []; N = lambda *s: torch.randn(*s, device=dev, dtype=torch.float64); unit = lambda x: F.normalize(x, dim=1)      # noqa: E731

    def check(name, ok, info=""):
        print("OK   " if ok else "WRONG", name, info, flush=True); bad.extend([] if ok else [name])
    x = unit(N(20000, 32) + .5); d = float(compact(x[:10000], x[10000:])[0]); check("random pairs give 1", abs(d - 1) < 0.02, f"{d:.4f}")
    check("identical members give 0", float(compact(x[:500], x[:500])[0]) == 0)
    n, K, S = 6000, 10, 15; f, sh = torch.arange(n, device=dev) % K, torch.randint(0, S, (n,), device=dev); cf, cs = N(K, 32), N(S, 32); y = cf[f] + cs[sh] + .3 * N(n, 32); b = torch.stack([torch.nonzero(f == k).squeeze(1)[torch.randperm((f == k).sum(), device=dev)] for k in range(K)], 1)      # partner with the same factor, any shape
    q = torch.empty(n, dtype=torch.long, device=dev); w = torch.stack([torch.nonzero(f == k).squeeze(1) for k in range(K)], 1); q[w.flatten()] = b.flatten(); W = sum(((y[f == k] - y[f == k].mean(0)) ** 2).sum() for k in range(K)) / n; V = ((y - y.mean(0)) ** 2).sum(1).mean()
    e = float(compact(y, y[q])[0]); check("true pairs estimate within-group / total variance", abs(e - float(W / V)) < 0.03, f"{e:.4f}, exact {float(W / V):.4f}")
    i = torch.rand(n, device=dev) < .25; r = q.clone(); r[i] = torch.randint(0, n, (int(i.sum()),), device=dev); e2, t = float(compact(y, y[r])[0]), .75 * e + .25; check("25 % random partners: 0.75 x value + 0.25", abs(e2 - t) < 0.03, f"{e2:.4f}, expected {t:.4f}")
    a, c = N(12, 5).requires_grad_(True), N(12, 5).requires_grad_(True); check("gradient equals finite differences", torch.autograd.gradcheck(lambda u, v: compact(unit(u), unit(v))[0], (a, c), eps=1e-6, atol=1e-6))
    u = y.clone().requires_grad_(True); G = torch.autograd.grad(compact(u, u[q])[0], u)[0]; z = y - 200 * n / 1000 * G; vs = lambda t_, l_, k_: float(sum((l_ == j).double().mean() * ((t_[l_ == j].mean(0) - t_.mean(0)) ** 2).sum() for j in range(k_)) / ((t_ - t_.mean(0)) ** 2).sum(1).mean())      # noqa: E731
    check("a descent step raises the variance share of the factor and lowers that of shape", vs(z, f, K) > vs(y, f, K) and vs(z, sh, S) < vs(y, sh, S), f"factor {vs(y, f, K):.3f} -> {vs(z, f, K):.3f}, shape {vs(y, sh, S):.3f} -> {vs(z, sh, S):.3f}")
    A = np.load(ASSET); g = A["clusters"]
    for k in (1, 2):
        p, s = choose(A[f"p{k}"], A[f"s{k}"], g, g); check(f"partners u{k}: {M_} per image, another group, no self", p.shape == (9600, M_) and (g[p] != g[:, None]).all() and (p != np.arange(9600)[:, None]).all() and (np.diff(s, axis=1) <= 0).all(), f"mean similarity {s.mean():.3f}")
    print("VERIFY", "PASS" if not bad else "FAIL"); sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--start", default="exp51_bal_combobal_s42"); ap.add_argument("--ref", default="exp48_red128_condmine_s42"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--per-group", type=int, default=128); ap.add_argument("--workers", type=int, default=22); ap.add_argument("--tag", default=""); ap.add_argument("--verify", action="store_true"); a = ap.parse_args()
    if a.verify:
        verify()
    from torch.utils.tensorboard import SummaryWriter
    from diag48 import groups
    from probe_encoders import Imgs
    dev, t0 = "cuda", time.time(); root = E.PHASES["exp29"].parent; out = root / "exp51_shared_variance"; ck = lambda n: root / "checkpoints" / n; name = {c: f"exp51_cpt{a.tag}_{c}_s{a.seed}" for c in CONF}      # noqa: E731
    if all((ck(name[c]) / "DONE").exists() for c in CONF):
        print("already trained"); return
    E.set_seed(a.seed); m, cfg = load(str(ck(a.start)), "final", dev); ref0, _ = load(str(ck(a.ref)), "final", dev); assert cfg["configuration"] == "combobal" and cfg["steps_done"] == 1000 and cfg["seed"] == a.seed, "starts from Exp51BAL B"
    for v in (*m.values(), *ref0.values()):
        v.eval(); v.requires_grad_(False)
    for k in ("enc_m1", "enc_m2"):
        assert all(torch.equal(x, ref0[k].state_dict()[n]) for n, x in m[k].state_dict().items()), "encoders differ from Exp48 F"
    start = {k: {n: t.clone() for n, t in v.state_dict().items()} for k, v in m.items()}; enc = lambda k, x: m[f"enc_m{k}"](x.to(dev, non_blocking=True)); f1, f2 = ref0["proj_r1"], ref0["proj_r2"]      # noqa: E731
    XTRA = str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"); ds = E.MinedViews(DATA, XTRA, np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]); plain = E.T.ExpandedTrain(DATA, XTRA); assert len(ds) == 9600
    pic = lambda k: DataLoader(Imgs(DATA, ds.records, f"M{k}_path"), batch_size=250, num_workers=a.workers)      # noqa: E731
    with torch.no_grad():
        Hc = {k: torch.cat([enc(k, x) for x in pic(k)]) for k in (1, 2)}; R0 = {k: ref0[f"proj_r{k}"](Hc[k]).cpu().numpy() for k in (1, 2)}; pool, order = {1: [], 2: []}, []
        for p_ in range(2):                                          # cached encoder outputs: 2 passes x 2 views, the views of Exp51BAL
            for v1, v2 in DataLoader(plain, batch_size=256, num_workers=a.workers, generator=torch.Generator().manual_seed(a.seed * 1000 + 720 + p_)):
                for x1, x2 in zip(v1, v2):
                    pool[1].append(enc(1, x1)); pool[2].append(enc(2, x2))
            order += [torch.arange(i, min(i + 256, 9600)).repeat(2) for i in range(0, 9600, 256)]
    pool = {k: torch.cat(v) for k, v in pool.items()}; order = torch.cat(order); assert len(order) == len(pool[1]) == 38400; pos = torch.argsort(order, stable=True).view(9600, 4).to(dev); order = order.to(dev); assert (order[pos] == torch.arange(9600, device=dev)[:, None]).all()
    G, info, P, A = {}, {}, {}, np.load(ASSET); lab = {q: np.array([r[q] for r in ds.records]) for q in ("R", "U1", "U2")}      # lab: scores of groups and partners, LOGGED ONLY
    for k in (1, 2):
        M, K, sil = groups(R0[3 - k], 0); G[k] = M[K].labels_; p, sm = choose(A[f"p{k}"], A[f"s{k}"], A["clusters"], G[k]); P[k] = torch.tensor(p, device=dev); L_ = np.arange(9600)[:, None]
        info[f"u{k}"] = dict(source=f"r{3 - k} of {a.ref}", K=K, silhouette=sil[K], partners=M_, similarity=float(sm.mean()), similarity_quantiles=[float(x) for x in np.quantile(sm, (.05, .25, .5, .75, .95))], distinct_partners=int(len(np.unique(p))), LOGGED_precision=float((lab[f"U{k}"][p] == lab[f"U{k}"][L_]).mean()), LOGGED_shape_differs=float((lab["R"][p] != lab["R"][L_]).mean()), LOGGED_precision_by_rank=[float(x) for x in (lab[f"U{k}"][p] == lab[f"U{k}"][L_]).mean(0)], LOGGED_precision_by_class=[float((lab[f"U{k}"][p] == lab[f"U{k}"][L_])[lab[f"U{k}"] == c].mean()) for c in np.unique(lab[f"U{k}"])])
        print(f"u{k}: groups K = {K} | partners: similarity {info[f'u{k}']['similarity']:.3f}, distinct {info[f'u{k}']['distinct_partners']}, precision {info[f'u{k}']['LOGGED_precision']:.3f}, shape differs {info[f'u{k}']['LOGGED_shape_differs']:.3f} (labels: logged only) | {time.time() - t0:.0f} s", flush=True)
    gp = {k: torch.tensor(G[k], device=dev).long()[order] for k in (1, 2)}; by = [torch.nonzero(gp[1] == c).squeeze(1) for c in torch.unique(gp[1])]
    med = cfg["median_squared_distance"]; s = tuple(cfg["bandwidth"]); buf = ([], []); O = {c: {k: copy.deepcopy(m[f"proj_{k}"]).requires_grad_(True) for k in UH} for c in CONF}; fz = {k: m[f"proj_{k}"] for k in ("r1", "r2")}
    opt = {c: torch.optim.AdamW([p for k in UH for p in O[c][k].parameters()], lr=a.lr, weight_decay=1e-4) for c in CONF}; tb = {c: SummaryWriter(str(out / "tb" / name[c])) for c in CONF}; hist, vals = {c: [] for c in CONF}, {c: [] for c in CONF}
    fl = lambda g_: torch.cat([t_.flatten() for t_ in g_]).double(); cs = lambda x, y: F.cosine_similarity(x, y, 0)      # noqa: E731

    def sample(gen):
        """anchors balanced over the shape groups (positions in the pool), and a random view of one partner of each anchor, for u1 and for u2"""
        ix = torch.cat([i[torch.randint(len(i), (a.per_group,), device=dev, generator=gen)] for i in by]); im = order[ix]
        return ix, {k: pos[P[k][im, torch.randint(M_, (len(ix),), device=dev, generator=gen)], torch.randint(4, (len(ix),), device=dev, generator=gen)] for k in (1, 2)}

    def contrast(d_):
        v1, v2, bi, pi, xp1, xp2 = d_; h = {"1a": enc(1, v1[0]), "1b": enc(1, v1[1]), "2a": enc(2, v2[0]), "2b": enc(2, v2[1]), "1p": enc(1, xp1)}
        return h, dict(R1=torch.cat([f1(h["1a"]), f1(h["1b"])]), R2=torch.cat([f2(h["2a"]), f2(h["2b"])]), R2p=f2(enc(2, xp2))), (bi.to(dev), pi.to(dev))
    mix_, mpt = sample(torch.Generator(dev).manual_seed(8)); shuffle = torch.randperm(len(mix_), generator=torch.Generator(dev).manual_seed(9), device=dev)      # fixed monitoring sample

    @torch.no_grad()
    def diag(c, step):
        q = {}
        for k in UH:
            i = int(k[1]); f = O[c][k]; z, y = f(pool[i][mix_]), f(pool[i][mpt[i]]); g = gp[i][mix_]; D, _, V = compact(z, y); C_ = torch.cov(f(Hc[i]).double().T, correction=0); w = torch.linalg.eigvalsh(C_).clamp(min=0).flip(0); cu = torch.cumsum(w, 0) / w.sum(); pr = w / w.sum(); kp = pen(grams(z, med[k])["combo"], g, "B")["pen"]
            q |= {f"compact/{k}": D, f"compact_random_partners/{k}": compact(z, y[shuffle])[0], f"variance/{k}": V, f"kernel_penalty/{k}": kp, f"kernel_penalty_shuffled/{k}": pen(grams(z, med[k])["combo"], g[shuffle], "B")["pen"], f"linear_penalty/{k}": penalties(z, g, "B")[0]["linear"], f"erank/{k}": torch.exp(-(pr * torch.log(pr + 1e-30)).sum()), f"k_90/{k}": 1 + (cu < .9).sum(), f"k_99.5/{k}": 1 + (cu < .995).sum(), f"directions_below_1e-4/{k}": (w < 1e-4).sum(), f"mean_cos/{k}": F.cosine_similarity(z, z.mean(0)[None]).mean()}
        dr = max(float((v.state_dict()[n].float() - t.float()).abs().max()) for k, v in m.items() for n, t in start[k].items()); assert dr == 0, "a frozen part changed"; q = {k: float(v) for k, v in q.items()} | {"frozen_max_parameter_change": dr}
        for k, v in q.items():
            tb[c].add_scalar(k, v, step)
        vals[c].append(dict(step=step, **q))
    # first compactness coefficients: 20 separate batches of the start, own seeds
    gk = torch.Generator(dev).manual_seed(a.seed * 1000 + 835); GA, GC, GR, CS = ({k: [] for k in UH} for _ in range(4)); rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    for d_ in DataLoader(ds, batch_sampler=Balanced(G[1], NCAL, E.B, a.seed * 1000 + 830), num_workers=min(a.workers, 10), generator=torch.Generator().manual_seed(a.seed * 1000 + 831)):
        with torch.no_grad():
            h, ref, mined = contrast(d_); ix, pt = sample(gk)
        o = O["control"]; L, _ = acquisition(h, o | fz, ref, s, mined)
        for k in UH:
            i = int(k[1]); ps = list(o[k].parameters()); z = o[k](pool[i][ix]); x, y, r = (fl(torch.autograd.grad(t, ps, retain_graph=True)) for t in (L[k.upper()], compact(z, o[k](pool[i][pt[i]]))[0], pen(grams(z, med[k])["combo"], gp[i][ix], "B")["pen"])); GA[k].append(float(x.norm())); GC[k].append(float(y.norm())); GR[k].append(float(r.norm())); CS[k].append((float(cs(x, y)), float(cs(r, y)), float(cs(x, r))))
    torch.set_rng_state(rng[0]); torch.cuda.set_rng_state(rng[1]); cl = cfg["coefficients"]; fR = {k: cl[0][k] for k in UH}; cR = {c: {k: cl[-1][k] for k in UH} for c in CONF}; fC = {k: coefficient(GA[k], GC[k]) for k in UH}; cC = dict(fC)
    print("removal coefficients continued from the start:", {k: round(v, 1) for k, v in cR["control"].items()}, "| first compactness coefficients:", {k: round(v, 3) for k, v in fC.items()}, "| cosines at the start (acquisition-compactness, removal-compactness, acquisition-removal):", {k: [round(float(v), 2) for v in np.mean(CS[k], 0)] for k in UH}, f"| {time.time() - t0:.0f} s", flush=True)
    clog = {c: [dict(step=0, removal=dict(cR[c]), **({"compactness": dict(fC)} if c == "compact" else {}))] for c in CONF}; run = {(c, k, t): [] for c in CONF for k in UH for t in "ARC"}; gc = torch.Generator(dev).manual_seed(a.seed * 1000 + 825)
    dl = DataLoader(ds, batch_sampler=Balanced(G[1], a.steps, E.B, a.seed * 1000 + 810), num_workers=a.workers, pin_memory=True, generator=torch.Generator().manual_seed(a.seed * 1000 + 811))
    for c in CONF:
        diag(c, 0)
    for step, d_ in enumerate(dl):
        with torch.no_grad():
            h, ref, mined = contrast(d_)
            for b_, R in zip(buf, (ref["R1"], ref["R2"])):
                b_.append(R); del b_[:-8]
            if len(buf[0]) == 8 and step % E.CAL == 0:
                s = (E.calibrate(buf[1]), E.calibrate(buf[0]))
            ix, pt = sample(gc)
        step += 1; log = step % 10 == 0 or step <= 20
        for c in CONF:
            o = O[c]; L, mq = acquisition(h, o | fz, ref, s, mined); q = {f"loss/L_{k}": v for k, v in L.items()}
            if step > 1 and (step - 1) % EVERY == 0:
                for k in UH:
                    cR[c][k] = coefficient(run[c, k, "A"], run[c, k, "R"], cR[c][k], fR[k])
                    if c == "compact":
                        cC[k] = coefficient(run[c, k, "A"], run[c, k, "C"], cC[k], fC[k])
                    [run[c, k, t].clear() for t in "ARC"]
                clog[c].append(dict(step=step - 1, removal=dict(cR[c]), **({"compactness": dict(cC)} if c == "compact" else {})))
            for k in UH:
                i = int(k[1]); ps = list(o[k].parameters()); z = o[k](pool[i][ix]); t = pen(grams(z, med[k])["combo"], gp[i][ix], "B"); gA = torch.autograd.grad(L[k.upper()], ps, retain_graph=True); gR = torch.autograd.grad(t["pen"], ps, retain_graph=True); use = c == "compact"
                if use or log:                                       # in A the compactness is only monitored
                    D, _, V = compact(z, o[k](pool[i][pt[i]])); gC = torch.autograd.grad(D, ps); y = fl(gC)
                for j, p in enumerate(ps):
                    p.grad = gA[j] + cR[c][k] * gR[j].to(gA[j].dtype) + (cC[k] * gC[j].to(gA[j].dtype) if use else 0)
                x, r = fl(gA), fl(gR); run[c, k, "A"].append(float(x.norm())); run[c, k, "R"].append(float(r.norm()))
                if use:
                    run[c, k, "C"].append(float(y.norm()))
                if log:
                    q |= {f"grad_acquisition/{k}": x.norm(), f"ratio_removal/{k}": cR[c][k] * r.norm() / x.norm(), f"ratio_compactness/{k}": (cC[k] if use else 0.0) * y.norm() / x.norm(), f"cos_acquisition_compactness/{k}": cs(x, y), f"cos_removal_compactness/{k}": cs(r, y), f"cos_acquisition_removal/{k}": cs(x, r), f"coefficient_removal/{k}": cR[c][k], f"coefficient_compactness/{k}": cC[k] if use else 0.0, f"train_compact/{k}": D, f"train_kernel_penalty/{k}": t["pen"], f"train_variance/{k}": V}
            opt[c].param_groups[0]["lr"] = a.lr * min(1.0, step / max(1, a.warmup)); opt[c].step()
            if log:
                q = {k: float(v) for k, v in q.items()} | {"mining/sim_u1_partner": float(mq["sim_mined"])}
                if not all(math.isfinite(v) for v in q.values()):
                    raise RuntimeError(f"non-finite value in {c} at step {step}: {q}")
                for k, v in q.items():
                    tb[c].add_scalar(k, v, step)
                hist[c].append(dict(step=step, **{k: float(f"{v:.5g}") for k, v in q.items()}))
            if step % 50 == 0 or step == a.steps:
                diag(c, step)
        if step % 100 == 0 or step == a.steps:
            print(f"step {step} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            for c in CONF:
                h_, v_ = hist[c][-1], vals[c][-1]; print(f"  {c:8s} L_U1 {h_['loss/L_U1']:.3f} L_U2 {h_['loss/L_U2']:.3f} | " + " | ".join(f"{k}: compactness {v_[f'compact/{k}']:.3f} (random {v_[f'compact_random_partners/{k}']:.2f}), kernel {v_[f'kernel_penalty/{k}']:.4f}, k99.5 {v_[f'k_99.5/{k}']:.0f}, erank {v_[f'erank/{k}']:.0f}, cos(acq, comp) {h_[f'cos_acquisition_compactness/{k}']:+.2f}" for k in UH), flush=True)
    for c in CONF:
        p = ck(name[c]); p.mkdir(parents=True, exist_ok=True)
        for k, v in m.items():
            torch.save((O[c][k[5:]] if k[5:] in UH and k.startswith("proj_") else v).state_dict(), p / f"{k}.pth")
        json.dump({k: v for k, v in cfg.items() if k not in ("val", "groups", "coefficients")} | dict(name=p.name, start=a.start, exp51cpt=vars(a), configuration=c, removal="combo, coefficients continued from Exp51BAL B", rho=RHO, coefficients=clog[c], first=dict(removal=fR, compactness=fC), start_cosines={k: np.mean(CS[k], 0).tolist() for k in UH}, kernel_scales=SCALES, median_squared_distance=med, mining=info, bandwidth=list(s), stage="compactness on the unique heads", steps_done=a.steps, val=vals[c], minutes=(time.time() - t0) / 60, command=" ".join(sys.argv)), open(p / "config.json", "w"), indent=1); json.dump(hist[c], open(p / "train_log.json", "w")); tb[c].close(); (p / "DONE").touch()
    print("DONE", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
