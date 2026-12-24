"""Exp54 analysis, step 3 (GPU, gradients read only, nothing is trained). On augmented training batches exactly as in training (final weights of one run):
share        within / between share of h given the detached r of the other modality, as in the penalty; the same with the TRUE shape as condition; with shuffled references; mean and spread over batches
dose         shape part of h (class means) multiplied by a: what the penalty sees
need         loss of L_Ui / L_R when shape, the unique factor, or a random subspace is erased from h (LEACE, labels: analysis only), heads unchanged
gradient     penalty and acquisition on the base over the 15 final preferences: what is left after summing, cosine between the R end and the Ui end
    python3 mechanism.py --run steer_exp50_54E_s42 --z <scratch> --out <dir>"""
import argparse, json, os, sys, time                               # noqa: E401
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "steer_exp50"), os.path.join(HERE, "..", "..", "steer_exp50_lr")]
import train54 as T4                                               # noqa: E402
import eval50 as V                                                 # noqa: E402

X, E, Q, W = T4.X, T4.E, T4.Q, V.W; dev = "cuda"; N_B = 24
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--z", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); torch.set_num_threads(4); t0 = time.time()
m, cfg = W.load(os.path.join(str(W.PHASES["exp29"].parent / "jeanzay" / "checkpoints"), a.run), "final", dev); gam = {int(k): v for k, v in cfg["last_gamma"].items()}; C = X.C; PT = {"C": C, "R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.)}
ds = E.MinedViews(X.DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"), np.load(os.path.join(HERE, "..", "..", "exp22_mined_positives", "assets", "mining9600_s42.npz"))["full"])
g = torch.Generator().manual_seed(4); dl = torch.utils.data.DataLoader(ds, batch_size=E.B, shuffle=True, num_workers=16, drop_last=True, generator=g); lab = {f: np.unique([r[f] for r in ds.records], return_inverse=True)[1] for f in ("R", "U1", "U2")}
BT = []
for j, (v1, v2, i, p, xp1, xp2) in enumerate(dl):
    if j == N_B:
        break
    BT.append((torch.cat([v1[0], v1[1], xp1]).to(dev), torch.cat([v2[0], v2[1]]).to(dev), xp2.to(dev), i.to(dev), p.to(dev)))
print("batches", round(time.time() - t0), "s", flush=True); n = E.B
with torch.no_grad():
    REF = [X.reference(m, x1[:2 * n], torch.cat([x2, xp2])) for x1, x2, xp2, i, p in BT]; s_ = (E.calibrate([r[1] for r in REF[:8]]), E.calibrate([r[0] for r in REF[:8]]))
    z = np.load(os.path.join(a.z, f"{a.run}_C.npz")); med = {f"h{k}": Q.median_sqdist(torch.as_tensor(z[f"train/h{k}"], device=dev)) for k in (1, 2)} | {f"{q}{k}": Q.median_sqdist(torch.as_tensor(z[f"train/{q}{k}"], device=dev)) for q in "ru" for k in (1, 2)}
CT = []
for (x1, x2, xp2, i, p), (R1, R2) in zip(BT, REF):
    im = torch.cat([i, i]); CT.append(dict(rho=1.0, s=s_, R2=R2[:2 * n], R2p=R2[2 * n:], i=i, p=p, w2=E.kernel(R1, s_[1]), kernel="combo", im=im, nb={1: Q.neighbours(R2[:2 * n], im), 2: Q.neighbours(R1, im)}, med=med))
lb = {f: torch.as_tensor(v, device=dev) for f, v in lab.items()}; o = dict(run=a.run, share={}, dose={}, need={}, gradient={})


def true_nb(y, im):
    q = ((y[:, None] == y[None]) & (im[:, None] != im[None])).double(); keep = q.sum(1) > 0; return q / q.sum(1, keepdim=True).clamp(min=1), keep


def leace(H, y):
    """matrix M: h -> h - (h - mu) M erases every linear trace of y (Belrose et al.), and the rank"""
    H = H.double(); mu = H.mean(0); D = H - mu; S = D.T @ D / len(H); e, U = torch.linalg.eigh(S); k = e > e[-1] * 1e-9; Wh, Uw = U[:, k] / e[k].sqrt(), U[:, k] * e[k].sqrt(); c = y.unique(); M_ = torch.stack([D[y == u].mean(0) * float((y == u).double().mean().sqrt()) for u in c]); B = torch.linalg.svd(Wh.T @ M_.T, full_matrices=False)[0][:, :len(c) - 1]; return mu, Wh, B, Uw


def erase(h, mu, Wh, B, Uw):
    return F.normalize((h.double() - (h.double() - mu) @ Wh @ B @ B.T @ Uw.T), dim=1).float()


def ulosses(k, h, c):
    if k == 1:
        u = m["proj_u1"](h); return float(E.cond_unified(u[:n], u[n:2 * n], u[2 * n:], c["R2"], c["R2p"], c["i"], c["p"], c["s"][0], 1., 1.)[0]), float(E.cond_simclr(u[:n], u[n:2 * n]))
    u = m["proj_u2"](h[:2 * n]); return float(E.cond_simclr(u[:n], u[n:], c["w2"])), float(E.cond_simclr(u[:n], u[n:]))


ms = lambda v: [float(np.mean(v)), float(np.std(v))]               # noqa: E731
with torch.no_grad():
    for pt, lam in PT.items():
        for k in (1, 2):
            H = [X.encode(m, k, b[k - 1], lam) for b in BT]; ys = [lb["R"][torch.cat([c["i"], c["i"], c["p"]] if k == 1 else [c["i"], c["i"]])] for c in CT]; yu = [lb[f"U{k}"][torch.cat([c["i"], c["i"], c["p"]] if k == 1 else [c["i"], c["i"]])] for c in CT]; gen = torch.Generator(dev).manual_seed(0); row = {q: [] for q in ("V", "between_ref", "between_true_shape", "between_true_unique", "between_shuffled", "ref_on_true_shape")}
            for h, c, y, y2 in zip(H, CT, ys, yu):
                K = Q.gram(h[:2 * n], med[f"h{k}"], "combo"); Vv, Ww, Bb = Q.decompose(K, c["nb"][k], c["im"]); row["V"].append(float(Vv)); row["between_ref"].append(float(Bb / Vv)); row["between_shuffled"].append(np.mean([float((lambda t: t[2] / t[0])(Q.decompose(K, Q.shuffled(c["nb"][k], n, gen), c["im"]))) for _ in range(5)]))
                for nm, y_ in (("between_true_shape", y), ("between_true_unique", y2)):
                    pp, keep = true_nb(y_[:2 * n], c["im"]); row[nm].append(float(1 - (1 - (pp * K).sum(1)[keep].mean()) / Vv))
                row["ref_on_true_shape"].append(float((c["nb"][k] * (y[:2 * n, None] == y[None, :2 * n])).sum(1).mean()))
            o["share"][f"{pt}|h{k}"] = {q: ms(v) for q, v in row.items()}
            A, Y, YU = torch.cat(H), torch.cat(ys), torch.cat(yu); mu = A.mean(0); M_ = torch.stack([A[Y == c].mean(0) for c in range(int(Y.max()) + 1)]) - mu
            o["dose"][f"{pt}|h{k}"] = {str(f_): ms([float((lambda t: t[2] / t[0])(Q.decompose(Q.gram(F.normalize(h[:2 * n] + (f_ - 1) * M_[y[:2 * n]], dim=1), med[f"h{k}"], "combo"), c["nb"][k], c["im"]))) for h, c, y in zip(H, CT, ys)]) for f_ in (0., .25, .5, 1., 2., 3., 4.)}
            if pt in ("C", f"U{k}"):
                er = {"shape": leace(A, Y), "unique": leace(A, YU)}; rnd = torch.Generator(dev).manual_seed(1); mu_, Wh, B, Uw = er["shape"]; er["random_same_rank"] = (mu_, Wh, torch.linalg.qr(torch.randn(B.shape, generator=rnd, device=dev, dtype=torch.double))[0], Uw); L = {"none": [ulosses(k, h, c) for h, c in zip(H, CT)]}
                for nm, q in er.items():
                    L[nm] = [ulosses(k, erase(h, *q), c) for h, c in zip(H, CT)]
                o["need"][f"{pt}|L_U{k}"] = {nm: dict(trained_loss=ms([v[0] for v in q]), plain_loss=ms([v[1] for v in q])) for nm, q in L.items()} | {"variance_erased": {nm: float(((A.double() - q[0]) @ q[1] @ q[2] @ q[2].T @ q[3].T).pow(2).sum() / (A.double() - A.double().mean(0)).pow(2).sum()) for nm, q in er.items()}}
print("share, dose, need", round(time.time() - t0), "s", flush=True); PF = [tuple(map(float, p)) for p in X.schedule_prefs("palora", X.GRID, 3599, 3600)]; GR = {}
for (x1, x2, xp2, i, p), c in list(zip(BT, CT))[:6]:
    for k in (1, 2):
        gp, ga = [], []
        for lam in PF:
            if not (lam[0] > 0 or lam[k] > 0):
                continue
            acq, _, H = T4.terms(m, x1, x2, lam, c, True); b = T4.base(m, k); P = gam[k] * T4.encoder_penalty(H[k], k, lam, c); gp.append(T4.gr(P, b) / len(PF)); ga.append(sum(lam[j] * T4.gr(acq[o_], b) for o_, j in (("R", 0), (f"U{k}", k)) if lam[j] > 0) / len(PF))
            if lam == (1., 0., 0.): eR = gp[-1]
            if lam[k] == 1.: eU = gp[-1]
        S = lambda v: float(sum(v).norm() / sum(q.norm() for q in v))      # noqa: E731
        for q, v in dict(kept_penalty=S(gp), kept_acquisition=S(ga), cos_R_end_U_end=T4.cs(eR, eU), penalty_over_acquisition_base=float(sum(gp).norm() / sum(ga).norm()), cos_sum_penalty_acquisition=T4.cs(sum(gp), sum(ga))).items():
            GR.setdefault(f"M{k}|{q}", []).append(v)
        del gp, ga, eR, eU
o["gradient"] = {k: ms(v) for k, v in GR.items()}; o["median_sqdist"] = med
json.dump(o, open(os.path.join(a.out, f"mechanism_{a.run}.json"), "w"), indent=1); print("done", round(time.time() - t0), "s", flush=True)
