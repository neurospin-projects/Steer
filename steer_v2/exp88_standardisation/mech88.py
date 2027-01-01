"""Exp88, mechanism of one trained model (protocol: "Mechanistic analysis" and "Encoder or normalisation"). No network is trained; linear probes only.
    DS=.. STD=pref|fixed|none python3 std88.py run mech88.py --source tri|mm|av --model 54E@42 --out FILE.pkl [--fast]
geometry, CKA   A raw output, B standardised, C after the L2 norm (functions of Exp80)
shares          V, W, B on two-view test batches at 16 preferences, for the output as trained and for the same weights with the other treatment (standardised <-> not)
gradients       on the base weights: acquisition and penalty at the vertices, cancellation at the centroid, cosine of the penalty gradient with and without standardisation
conditions      PrefStd only. A matching, B centroid statistics, C centroid encoder, D none, E statistics of the rotated preference (r, a, b) -> (a, b, r); probes refitted and one probe fitted at A, centroid"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import std88 as Z

ap_ = argparse.ArgumentParser(); ap_.add_argument("--source", required=True); ap_.add_argument("--model", required=True); ap_.add_argument("--out", required=True); ap_.add_argument("--fast", action="store_true"); a_ = ap_.parse_args(); HERE = os.path.dirname(os.path.abspath(__file__)); f80 = os.path.join(HERE, "..", "exp80_scale_shortcut", "scale80.py"); src = open(f80).read(); cut_ = "# ------------------------------------------------------------------ concentration"; assert src.count(cut_) == 1 and src.count('MODELS = ("A1", "54E")') == 1
cfg, sd = a_.model.split("@"); sys.argv = ["scale80.py", "--source", a_.source, "--seed", sd] + ["--fast"] * a_.fast; g80 = dict(__name__="scale80_functions", __file__=f80); exec(compile(src.split(cut_)[0].replace('MODELS = ("A1", "54E")', f"MODELS = ({cfg!r},)"), f80, "exec"), g80)      # data, labels, geometry and probes of Exp80
L, O, Q, PF, CEN, P, N, Y, clean_x, geometry, cka, fit, pick, score, CS, nz, raw, say, NB = (g80[k] for k in "L O Q PF CEN P N Y clean_x geometry cka fit pick score CS nz raw say NB".split()); dev = "cuda"; S = O.S
plain, enc, m = L.load(a_.model); STD = Z.KIND != "none"; pairs = lambda k, ps: [(p[0], p[k]) for p in ps]; RV, UV = (1., 0., 0.), {1: (0., 1., 0.), 2: (0., 0., 1.)}; o = dict(source=a_.source, model=a_.model, std=Z.KIND, prefs=PF, plain=plain)      # noqa: E731
if STD: ST = {k: Z.stored(m[f"enc_m{k}"], pairs(k, PF)) for k in (1, 2)}      # noqa: E701
g_ = lambda k, x, ps: m[f"enc_m{k}"].std_raw(x, pairs(k, ps)) if STD else raw(enc, k, x, ps) if len(ps) == P else torch.cat([raw(enc, k, x, ps * P)[:1]]) if a_.source == "tri" else raw(enc, k, x, ps)      # noqa: E731      raw output, with gradient


@torch.no_grad()
def outputs():
    """{(split, modality): raw output (preferences, rows, width)}"""
    return {(s, k): torch.cat([g_(k, clean_x(s, k, np.arange(i, min(N[s], i + 256))), PF) for i in range(0, N[s], 256)], 1) for s in N for k in (1, 2)}


G = outputs(); say("outputs"); o["geometry_A"] = geometry(G); o["cka_A"] = cka([G])
if STD:
    B = {q: Z.z_(v, *ST[q[1]]) for q, v in G.items()}; o["geometry_BC"] = geometry(B); o["cka_C"] = cka([B]); x = clean_x("test", 1, np.arange(64)); e = float((enc(1, x, PF) - nz(B["test", 1][:, :64])).abs().max()); o["check_output"] = e; say("stored statistics give the model output, largest difference", e); del B
say("geometry")

# ------------------------------------------------------------------ variance shares and gradients, two views per image
BT = L.cut("test", 0)[:4 if a_.fast else NB]; pr = lambda q, h: m[f"proj_{q}"](h)      # noqa: E731
prep = lambda g, std: nz(Z.z_(g, *Z.moments(g)) if std else g)      # noqa: E731      batch statistics at each row's own preference
native = lambda k, x, ps: nz(Z.z_(g_(k, x, ps), *Z.stored(m[f"enc_m{k}"], pairs(k, ps)))) if STD else nz(g_(k, x, ps))      # noqa: E731
sh, gd = {v: [] for v in ("none", "std")}, []
for t, i in enumerate(BT):
    x = L.data.pair("test", i, L.D.seed_of(74, 0, t)); n = len(i); im = torch.arange(n, device=dev).repeat(2)
    with torch.no_grad():
        hc = {k: native(k, x[k], [O.C])[0] for k in (1, 2)}; R = {k: pr(f"r{k}", hc[k]) for k in (1, 2)}; nb = {k: Q.neighbours(R[3 - k], im) for k in (1, 2)}; s = (L.E.calibrate([R[2]]), L.E.calibrate([R[1]])); wt = {k: L.E.kernel(R[3 - k], s[k - 1]) for k in (1, 2)}; gs = {k: g_(k, x[k], PF) for k in (1, 2)}; ctx = {}
        for v in sh:
            ctx[v] = dict(im=im, nb=nb, med={f"h{k}": Q.median_sqdist(prep(gs[k][CEN:], v == "std")[0]) for k in (1, 2)}); sh[v].append(torch.stack([torch.stack(O.shares(prep(gs[k], v == "std"), k, ctx[v])) for k in (1, 2)]).cpu().numpy())
    if t >= (2 if a_.fast else 8): continue      # noqa: E701
    r = {}; nat = "std" if STD else "none"
    for k in (1, 2):
        b = S.base(m, k); gr = lambda l_: S.flat(torch.autograd.grad(l_, b, retain_graph=True, allow_unused=True, materialize_grads=True))      # noqa: E731
        for nm, lam in (("R", RV), ("U", UV[k]), ("C", O.C)):
            g = g_(k, x[k], [lam]); out = {v: prep(g, v == "std") for v in sh}; h = out[nat]
            if nm != "U": other = pr(f"r{3 - k}", prep(g_(3 - k, x[3 - k], [lam]), STD)[0]).detach(); z = pr(f"r{k}", h[0]); r[k, nm, "L_R"] = float(gr(O.l_r(z[None, :n], other[None, :n])[0]).norm())      # noqa: E701,E702      half of the gradient of L_R: the part through encoder k
            if nm != "R": r[k, nm, "L_U"] = float(gr(O.l_u(pr(f"u{k}", h[0])[None], wt[k])[0]).norm())      # noqa: E701
            gp, gw = {}, {}
            for v in sh: V, W, B_ = O.shares(out[v], k, ctx[v]); gp[v] = gr(((lam[0] * W + lam[k] * B_) / (V + Q.EPS))[0]); gw[v] = gr((lam[0] * W / (V + Q.EPS))[0]) if nm == "C" else None; r[k, nm, "penalty", v] = float(gp[v].norm()); r[k, nm, "residual", v] = float(gp[v].norm() / (gw[v].norm() + 1e-30)) if nm == "C" else None      # noqa: E701,E702
            r[k, nm, "cos"] = S.cs(gp["none"], gp["std"]) if nm != "C" else None
    gd.append(r)
o["shares"] = {v: np.stack(q) for v, q in sh.items()}; o["gradients"] = gd; say("shares and gradients", len(BT), "batches")      # shares: (batch, modality, V W B, preference)
if STD:
    with torch.no_grad():      # shortcut check: held-out losses at the centroid with batch statistics and with stored ones
        q = {}
        for tr in (False, True):
            Z.TRAIN = tr; Z.DATA.clear(); q[tr] = []
            for t, i in enumerate(BT): x = L.data.pair("test", i, L.D.seed_of(74, 0, t)); R = {k: pr(f"r{k}", enc(k, x[k], [O.C])[0]) for k in (1, 2)}; s = (L.E.calibrate([R[2]]), L.E.calibrate([R[1]])); q[tr].append(L.losses(enc, m, x, [O.C], s)[0, :, 0].cpu().numpy())      # noqa: E701,E702
        Z.TRAIN = False; o["centroid_loss_stored"], o["centroid_loss_batch"] = np.stack(q[False]), np.stack(q[True]); say("losses at the centroid, stored and batch statistics", o["centroid_loss_stored"].mean(0).round(3), o["centroid_loss_batch"].mean(0).round(3))

# ------------------------------------------------------------------ encoder or normalisation
if Z.KIND == "pref" and not plain:
    rot = [next(j for j, q in enumerate(PF) if all(abs(u - v) < 1e-6 for u, v in zip(q, (p[1], p[2], p[0])))) for p in PF]; COND = {"A": (range(P), range(P)), "B": (range(P), [CEN] * P), "C": ([CEN] * P, range(P)), "D": (range(P), None), "E": (range(P), rot)}; te = [s for s in N if s.startswith("test")]; W0, res, mv = {}, {}, {}; IDX = (0, 4, 14, CEN) if a_.fast else range(P)

    def output(c, p, s, k): i, j = COND[c]; g = G[s, k][i[p]]; return nz(g if j is None else Z.z_(g, ST[k][0][j[p]], ST[k][1][j[p]]))      # noqa: E702

    @torch.no_grad()
    def formats(c, p, s): h = {k: output(c, p, s, k) for k in (1, 2)}; return {"four heads": torch.cat([pr(f"{q}{k}", h[k]) for q in "ru" for k in (1, 2)], 1), "h1h2": torch.cat([h[1], h[2]], 1)}      # noqa: E702
    for c in COND:
        for p in sorted(IDX, key=lambda p: p != CEN):
            X = {s: formats(c, p, s) for s in N}
            for fm in ("four heads", "h1h2"):
                for t in Y["train"]:
                    if c == "C" and p == CEN or c in "BE" and p == CEN: res[c, p, fm, t] = res["A", CEN, fm, t]; continue      # noqa: E701,E702
                    w = fit(X["train"][fm], Y["train"][t]); j, v = pick(w, X["valid"][fm], Y["valid"][t])
                    if (c, p) == ("A", CEN): W0[fm, t] = w[j][None]      # noqa: E701
                    res[c, p, fm, t] = dict(C=CS[j], valid=v[j], refit={s: score(w[j][None], X[s][fm], Y[s][t])[0] for s in te}, common={s: score(W0[fm, t], X[s][fm], Y[s][t])[0] for s in te})
        for k in (1, 2):
            u = output("A", CEN, "test", k).double(); u = u - u.mean(0); mv[c, k] = []
            for p in range(P): v = output(c, p, "test", k).double(); v = v - v.mean(0); mv[c, k].append(float((u.T @ v).norm() ** 2 / ((u.T @ u).norm() * (v.T @ v).norm())))      # noqa: E701,E702
        say("condition", c, {fm + " " + t: [round(float(np.mean([res[c, p, fm, t][q]["test"].mean() for p in IDX])), 1) for q in ("refit", "common")] for fm in ("four heads", "h1h2") for t in Y["train"]})
    o["conditions"], o["movement"] = res, mv
os.makedirs(os.path.dirname(a_.out), exist_ok=True); pickle.dump(o, open(a_.out + ".tmp", "wb")); os.replace(a_.out + ".tmp", a_.out); say("DONE", a_.out)
