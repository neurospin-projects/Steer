"""STEER_EXP50 acquisition diagnostic on finished checkpoints and snapshots (no training). Protocol: STEER_EXP50_ACQ_protocol_*.md
probes    shape and the wanted factor in h1, h2, u1, u2 (ridge and one-hidden-layer probe on the 2,400 original pairs; held-out 3,000 and test 200), at C and at the vertex of the head
gradients on the shared base of each encoder (no adapters), training batches with augmentations, acquisition terms only, conditional negatives at the strength of that epoch:
          unweighted at the centroid, |L_R|, |L_Ui|, eta_i = median |L_R| / median |L_Ui|, cosine;   received = sum over the 15 preferences of that update of lambda_o / 15 x gradient, norm per objective and cosine
    python3 steer_v2/steer_exp50/acq50.py --items <name>=<checkpoint dir>=<epoch> ... --out <dir>"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import eval50 as V                                                 # noqa: E402
import train50c as X                                               # noqa: E402
import monitor50 as MO                                             # noqa: E402

W, E = V.W, X.E; dev = "cuda"; FAC = {"h1": "U1", "u1": "U1", "h2": "U2", "u2": "U2"}; OBJ = ("R", "U1", "U2"); cond_encode = X.encode; KEYS = ("A_r", "B_r", "A_u", "B_u"); L = 18


def base(m, k):
    return [p for n, p in m[f"enc_m{k}"].named_parameters() if not any(s in n for s in KEYS)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--items", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--batches", type=int, default=12); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(4)
    todo = [q for q in (s.split("=") for s in a.items) if not os.path.exists(os.path.join(a.out, f"{q[0]}_ep{int(q[2]):03d}.json"))]
    if not todo:
        return
    ds = E.MinedViews(X.DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"), np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", "mining9600_s42.npz"))["full"])
    torch.manual_seed(11); np.random.seed(11); g = torch.Generator().manual_seed(11); data = [[t.to(dev) for t in (torch.cat([*v1, xp1]), torch.cat([*v2, xp2]), i, p)] for v1, v2, i, p, xp1, xp2 in DataLoader(ds, batch_size=E.B, sampler=RandomSampler(ds, num_samples=E.B * a.batches, generator=g), num_workers=a.workers, generator=g)]
    recs = json.load(open(os.path.join(W.DATA, "metadata.json"))); n, t = W.N_TRAIN, W.N_TEST; rows = recs[:n] + recs[n + t:n + 2 * t] + json.load(open(os.path.join(W.DATA, "metadata_heldout.json"))); part = {"test": slice(n, n + t), "heldout": slice(n + t, None)}
    I = {k: torch.cat([x.half() for x in DataLoader(W.Imgs(W.DATA, rows, f"M{k}_path"), batch_size=250, num_workers=a.workers)]).to(dev) for k in (1, 2)}; Y = {f: torch.tensor(np.unique([r[f] for r in rows], return_inverse=True)[1], device=dev) for f in OBJ}
    for name, d, ep in todo:
        t0, ep = time.time(), int(ep); m, cfg = W.load(d, "final", dev); fixed = cfg["arm"] == "off"; X.encode = (lambda m_, k, x, lam: m_[f"enc_m{k}"](x)) if fixed else cond_encode; res = dict(name=name, epoch=ep, probes={}, gradients={})
        with torch.no_grad():
            for p in ("C",) if fixed else ("C", "U1", "U2"):
                Z = {f"h{k}": torch.cat([X.encode(m, k, I[k][i:i + 600].float(), V.PTS[p]) for i in range(0, len(I[k]), 600)]) for k in (1, 2)}; Z |= {f"u{k}": m[f"proj_u{k}"](Z[f"h{k}"]) for k in (1, 2)}
                for r, own in FAC.items():
                    if p not in ("C", own):
                        continue
                    tr, te = MO.standard(Z[r][None, :n].float(), Z[r][None, n:].float())
                    for f in ("R", own):
                        y = Y[f]; c = int(y.max()) + 1
                        for kind, h in (("linear", MO.ridge(tr, F.one_hot(y[:n], c).float()[None] - 1 / c, te).argmax(2)[0]), ("mlp", MO.mlp(tr, y[:n], te, c)[0])):
                            ok = (h == y[n:]).float(); res["probes"][f"{p}/{r}/{f}/{kind}"] = dict(test=100 * float(ok[:t].mean()), heldout=100 * float(ok[t:].mean()))
        rho = min(1.0, max(0.0, (ep - X.EP_A) / X.RAMP)); B = E.B; B1 = {k: base(m, k) for k in (1, 2)}; REFS = [X.reference(m, x1[:2 * B], x2) if not fixed else (m["proj_r1"](m["enc_m1"](x1[:2 * B])).detach(), m["proj_r2"](m["enc_m2"](x2)).detach()) for x1, x2, _, _ in data]
        s = (E.calibrate([r[1][:2 * B] for r in REFS[:8]]), E.calibrate([r[0] for r in REFS[:8]])); prefs = [V.PTS["C"]] if fixed else X.schedule_prefs("palora", X.GRID, min(ep * L, 200 * L - 1), 200 * L); rec, got, los = {}, {}, {}
        flat = lambda l_, ps: torch.cat([(torch.zeros_like(p) if q is None else q).flatten() for p, q in zip(ps, torch.autograd.grad(l_, ps, retain_graph=True, allow_unused=True))])      # noqa: E731
        for (x1, x2, i, p), (R1, R2) in zip(data, REFS):
            ctx = dict(rho=rho, s=s, R2=R2[:2 * B], R2p=R2[2 * B:], i=i, p=p, w2=E.kernel(R1, s[1]) if rho else None, im=torch.cat([i, i])); xa = x1 if rho else x1[:2 * B]
            acq = X.terms(m, xa, x2[:2 * B], V.PTS["C"], ctx, False)[0]
            for o, v in acq.items():
                los.setdefault(o, []).append(float(v))
            for k in (1, 2):
                gr, gu = flat(acq["R"], B1[k]), flat(acq[f"U{k}"], B1[k]); rec.setdefault(k, []).append((float(gr.norm()), float(gu.norm()), float(F.cosine_similarity(gr, gu, 0))))
            tot = {}
            for lam in prefs:
                acq = X.terms(m, xa, x2[:2 * B], lam, ctx, False)[0]
                for j, o in enumerate(OBJ):
                    for k in ((1, 2) if o == "R" else (int(o[1]),)) if o in acq else ():
                        w_ = 1.0 if fixed else lam[j] / len(prefs); tot[o, k] = tot.get((o, k), 0) + w_ * flat(acq[o], B1[k])
            for k in (1, 2):
                a_, b_ = tot["R", k], tot[f"U{k}", k]; got.setdefault(k, []).append((float(a_.norm()), float(b_.norm()), float(F.cosine_similarity(a_, b_, 0))))
        med = lambda q: [float(np.median(v)) for v in zip(*q)]      # noqa: E731
        for k in (1, 2):
            r, u, c = med(rec[k]); R_, U_, C_ = med(got[k]); res["gradients"][f"M{k}"] = dict(LR=r, LU=u, eta=r / u, cos=c, received_LR=R_, received_LU=U_, received_ratio_U_over_R=U_ / R_, received_cos=C_)
        res["losses_at_centroid"] = {o: float(np.mean(v)) for o, v in los.items()}; res["rho"] = rho; json.dump(res, open(os.path.join(a.out, f"{name}_ep{ep:03d}.json"), "w"), indent=1); G = res["gradients"]; P = lambda q: "/".join(f"{res['probes'][q + '/' + k]['heldout']:.0f}" for k in ("linear", "mlp"))      # noqa: E731
        print(f"{name} ep {ep} rho {rho:.1f} | texture C: h2 {P('C/h2/U2')} u2 {P('C/u2/U2')} | deformation C: h1 {P('C/h1/U1')} u1 {P('C/u1/U1')} | losses {({o: round(v, 2) for o, v in res['losses_at_centroid'].items()})} | " + " | ".join(f"M{k}: |LR| {G[f'M{k}']['LR']:.2f} |LU| {G[f'M{k}']['LU']:.2f} eta {G[f'M{k}']['eta']:.2f} cos {G[f'M{k}']['cos']:+.2f} received U/R {G[f'M{k}']['received_ratio_U_over_R']:.2f} cos {G[f'M{k}']['received_cos']:+.2f}" for k in (1, 2)) + f" | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
