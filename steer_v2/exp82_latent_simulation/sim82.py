"""Exp82: the implemented estimator of 54E on latent variables with known variance shares. No network.   python3 sim82.py [--reps 200]  -> icml_outputs/exp82/sim82.json
Z1 = a A1 S + b B1 U1 (+ interaction),  Z2 = c A2 S + d B2 U2 + noise;  orthogonal columns;  share = a^2 / (a^2 + b^2);  a^2 + b^2 = 1
estimator: neighbours() and the kernel of steer_exp50, imported;  B / V = [mean_i sum_j p_ij K_ij - mean_{i != j} K_ij] / [mean_i K_ii - mean_{i != j} K_ij]"""
import argparse, json, os, sys, time      # noqa: E401

import torch
import torch.nn.functional as F

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "steer_exp50"))
import conditional as Q      # noqa: E402
from removal import SCALES      # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=200); ap.add_argument("--mc", type=int, default=200000); a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_default_dtype(torch.double)
SH = (0., .1, .25, .5, .75, .9, 1.); KN = ("linear", "gauss", "poly2", "combo"); BASE = dict(share=.5, c=1., d=0., noise=0., rsu=0., ruu=0., f="linear", inter=0., l2=False, n=128, frac=1 / 16, dim=2, ref="z2")
nz = lambda x: F.normalize(x, dim=-1)      # noqa: E731


def draw(q, g, *sh):
    k = q["dim"]; e = lambda: torch.randn(*sh, k, generator=g, device=dev); S, E1, E2 = e(), e(), e(); r, t = q["rsu"], q["ruu"]; U1 = r * S + (1 - r * r) ** .5 * E1; U2 = t * E1 + (1 - t * t) ** .5 * E2; return S, U1, U2      # noqa: E702      corr(S,U1) = r;  corr(U1's own part, U2) = t


def z1(q, S, U):
    f = {"linear": lambda x: x, "tanh": lambda x: torch.tanh(2 * x), "square": lambda x: (x * x - 1) / 2 ** .5, "sine": lambda x: torch.sin(3 * x)}[q["f"]]; k = q["dim"] ** .5; A, B = q["share"] ** .5, (1 - q["share"]) ** .5; z = torch.cat([A * f(S), B * f(U), q["inter"] * f(S) * f(U)], -1) / k; return nz(z) if q["l2"] else z      # noqa: E702


def z2(q, S, U, g):
    z = torch.cat([q["c"] * S, q["d"] * U], -1); return z + q["noise"] * torch.randn(z.shape, generator=g, device=dev)


def gram(x, y, med, kn):
    p = (x * y).sum(-1); d = ((x - y) ** 2).sum(-1); G = sum(torch.exp(-d / (2 * s * med)) for s in SCALES) / len(SCALES); return {"linear": p, "gauss": G, "poly2": p ** 2, "combo": .5 * p ** 2 + .5 * G}[kn]


def truth(q, med, g):
    """V, W given S, and variance explained by U1 alone, by conditional pairs"""
    N = a.mc; S, U, _ = draw(q, g, N); r = q["rsu"]; k = q["dim"]; e = lambda: torch.randn(N, k, generator=g, device=dev); S2, U2, _ = draw(q, g, N); Us = r * S + (1 - r * r) ** .5 * e(); Su = r * U + (1 - r * r) ** .5 * e(); Z, Zi, Zs, Zu = z1(q, S, U), z1(q, S2, U2), z1(q, S, Us), z1(q, Su, U); o = {}      # noqa: E702
    for kn in KN:
        d = gram(Z, Z, med, kn).mean(); V, W, Wu = (float(d - gram(Z, y, med, kn).mean()) for y in (Zi, Zs, Zu)); o[kn] = dict(V=V, W=W, share=1 - W / V, unique=1 - Wu / V)      # share: explained by S;  unique: explained by U1
    return o


def soft(c, n, frac):      # neighbours() for one repetition
    return Q.neighbours(c, torch.arange(n, device=dev), frac)


def raw_neighbours(c, n, frac):
    """the same rule without the L2 normalisation of the reference (an oracle S must keep its length)"""
    one = torch.nn.functional.normalize; torch.nn.functional.normalize = lambda x, dim=1: x
    try: return Q.neighbours(c, torch.arange(n, device=dev), frac)      # noqa: E701
    finally: torch.nn.functional.normalize = one


def run(q, seed=0):
    q = BASE | q; g = torch.Generator(dev).manual_seed(seed); S, U, _ = draw(q, g, 3000); Z = z1(q, S, U); D = torch.cdist(Z, Z) ** 2; i = torch.triu_indices(3000, 3000, 1, device=dev); med = float(D[i[0], i[1]].median()); T = truth(q, med, g); n = q["n"]; R = {kn: [] for kn in KN}
    for _ in range(a.reps):
        S, U, U2 = draw(q, g, n); Z = z1(q, S, U); c = z2(q, S, U2, g)
        if q["ref"] == "copies":      # ideal: every neighbour has exactly the same S
            m = max(1, round(q["frac"] * n)); e = torch.randn(n, m, q["dim"], generator=g, device=dev); Y = z1(q, S[:, None].expand(-1, m, -1), q["rsu"] * S[:, None] + (1 - q["rsu"] ** 2) ** .5 * e)
        else: p = raw_neighbours({"S": S, "z2": c}[q["ref"]], n, q["frac"]) if q["ref"] == "S" or q.get("raw") else soft(c, n, q["frac"])      # noqa: E701
        off = ~torch.eye(n, dtype=torch.bool, device=dev)
        for kn in KN:
            K = gram(Z[:, None], Z[None], med, kn); dg = K.diagonal().mean(); V = dg - K[off].mean(); W = dg - (gram(Z[:, None], Y, med, kn).mean() if q["ref"] == "copies" else (p * K).sum(1).mean()); R[kn].append(torch.stack([V, W]))
    o = {}
    for kn in KN:
        r = torch.stack(R[kn]); b = 1 - r[:, 1] / r[:, 0]; o[kn] = dict(T[kn], est_share=float(b.mean()), sd=float(b.std()), se=float(b.std() / len(b) ** .5), abs_err=float((b - T[kn]["share"]).abs().mean()), est_V=float(r[:, 0].mean()), est_W=float(r[:, 1].mean()))
    return dict(cfg=q, res=o)


def gauss_share(q):      # linear kernel, Gaussian case, reference z2 = c S + d U2 + noise: share of Var(Z1) explained by z2 (no smoothing, no L2 of the reference)
    q = BASE | q; A, B = q["share"], 1 - q["share"]; v = q["c"] ** 2 + q["noise"] ** 2; vs = q["c"] ** 2 / v; x = q["ruu"] ** 2 * q["d"] ** 2 / (q["d"] ** 2 + q["noise"] ** 2) if q["d"] else 0.; return A * vs + B * x      # rsu = 0


if __name__ == "__main__":
    t0 = time.time(); X = {}
    def go(nm, *qs): X[nm] = [run(q, 100 + j) for j, q in enumerate(qs)]; print(f"{time.time() - t0:.0f} s", nm, [(round(r["res"]["linear"]["share"], 2), round(r["res"]["linear"]["est_share"], 2), round(r["res"]["combo"]["share"], 2), round(r["res"]["combo"]["est_share"], 2)) for r in X[nm]], flush=True)      # noqa: E302,E702
    go("1 ideal copies", *[dict(share=s, ref="copies") for s in SH]); go("1 ideal copies, L2", *[dict(share=s, ref="copies", l2=True) for s in SH]); go("2 neighbours in S", *[dict(share=s, ref="S") for s in SH]); go("2 neighbours in z2", *[dict(share=s) for s in SH]); go("2 neighbours in z2, L2", *[dict(share=s, l2=True) for s in SH])
    NO = (0, .25, .5, 1., 2., 4.); go("3 reference noise", *[dict(noise=v, raw=True) for v in NO]); go("4 private variation of the reference", *[dict(d=v, raw=True) for v in NO]); RR = (0, .2, .4, .6, .8, .95)
    go("5 corr S U1", *[dict(rsu=v, ref="S") for v in RR]); go("6 corr U1 U2", *[dict(ruu=v, d=1., raw=True) for v in RR]); go("6 corr U1 U2, no shared part", *[dict(ruu=v, d=1., raw=True, share=0.) for v in RR])
    for f in ("tanh", "square", "sine"): go(f"7 {f}", *[dict(share=s, f=f, ref="S") for s in SH])      # noqa: E701
    go("8 interaction", *[dict(inter=v, ref="copies") for v in (0, .5, 1., 2., 4.)]); go("8 interaction only", dict(inter=1., share=0., ref="copies")); go("10 fraction", *[dict(frac=v, ref="S") for v in (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2)]); go("10 n, fixed fraction", *[dict(n=v, ref="S") for v in (32, 64, 128, 256, 512, 1024)]); go("10 n, 8 neighbours", *[dict(n=v, frac=8 / v, ref="S") for v in (32, 64, 128, 256, 512, 1024)]); go("10 dimension", *[dict(dim=v, ref="S") for v in (1, 2, 4, 8, 16)])
    for r in X["3 reference noise"] + X["4 private variation of the reference"] + X["6 corr U1 U2"] + X["6 corr U1 U2, no shared part"]: r["linear_share_given_reference"] = gauss_share(r["cfg"])      # noqa: E701
    O = os.path.join(H, "..", "..", "icml_outputs", "exp82"); os.makedirs(O, exist_ok=True); json.dump(X, open(os.path.join(O, "sim82.json"), "w"), indent=1); print("saved", f"{time.time() - t0:.0f} s")
