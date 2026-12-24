"""steer_exp50_lr: measurements on the saved snapshots of one run (no training). Labels are used for evaluation only.
scale      per layer, preference (C, R, U1, U2) and encoder: activation norm and maximum on 500 held-out images, base / scaled adapter / combined weight norms, adapter-to-base ratio, output norm before normalisation; the largest adapter ratio over the 15 preferences of that epoch
geometry   effective rank, mean pairwise cosine, dead dimensions
losses     standard contrastive losses, similarities and shape-shortcut measures on fixed augmented training pairs
gradients  per objective over the 15 preferences: |sum| / sum of | | (1 = no cancellation), lowest pairwise cosine, cosine of L_R with L_Ui, on base, R and U adapters (up to epoch 30, where the losses are the standard ones)
probes     logistic and MLP, protocol of eval50 (2,400 training pairs, chosen on 200 validation pairs), held-out 3,000 and test 200
    python3 steer_v2/steer_exp50_lr/measure50f.py --run steer_exp50_lr_A10_s42 --epochs 0 1 5 10 20 30"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed

import train50f as Y
import eval50 as V

X, E, W = Y.X, Y.E, V.W; dev = "cuda"; FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}


@torch.no_grad()
def layers(enc, x, w):
    """(name, output) of the six weight layers; the last one is the output before normalisation"""
    out = []; plain = not hasattr(enc.classifier, "A_r")
    for j, q in enumerate(enc.features):
        x = q.forward_mix(x, *w) if hasattr(q, "forward_mix") else q(x)
        if hasattr(q, "forward_mix") or isinstance(q, torch.nn.Conv2d):
            out.append((f"conv{j}", x.flatten(1).clone()))            # the next ReLU works in place
    x = torch.flatten(enc.avgpool(x), 1); x = enc.classifier(x) if plain else enc.classifier.forward_mix(x, *w); return out + [("final", x)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--epochs", nargs="+", type=int, required=True); ap.add_argument("--n-jobs", type=int, default=22); ap.add_argument("--workers", type=int, default=16); a = ap.parse_args(); torch.set_num_threads(4)
    root = E.PHASES["exp29"].parent; ck, out = root / "checkpoints" / a.run / "snapshots", root / "steer_exp50_lr" / "measure"; out.mkdir(parents=True, exist_ok=True); todo = [e for e in a.epochs if not (out / f"{a.run}_ep{e:03d}.json").exists()]
    if not todo:
        return
    t0 = time.time(); cfg = json.load(open(ck / f"ep{todo[0]:03d}" / "config.json")); plain, seed = cfg["arm"] == "off", cfg["seed"]; Y.use_plain(plain); pts = {p: Y.PREFS[p] for p in (("C",) if plain else ("C", "R", "U1", "U2"))}
    recs = json.load(open(os.path.join(W.DATA, "metadata.json"))); n, v = W.N_TRAIN, W.N_TEST; rows = {"train": recs[:n], "val": recs[n:n + v], "test": recs[n + v:n + 2 * v], "heldout": json.load(open(os.path.join(W.DATA, "metadata_heldout.json")))}
    lab = {f: {s: np.array([r[f] for r in q]) for s, q in rows.items()} for f in ("R", "U1", "U2")}; flat = [r for q in rows.values() for r in q]; I = {k: torch.cat([x.half() for x in torch.utils.data.DataLoader(W.Imgs(W.DATA, flat, f"M{k}_path"), batch_size=250, num_workers=a.workers)]) for k in (1, 2)}; cut = np.cumsum([0] + [len(q) for q in rows.values()]); part = {s: slice(cut[i], cut[i + 1]) for i, s in enumerate(rows)}
    ds = E.MinedViews(X.DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"), np.load(os.path.join(Y.HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{seed}.npz"))["full"]); fb = Y.fixed_batches(ds); print(f"data ready {time.time() - t0:.0f} s", flush=True)
    with Parallel(n_jobs=a.n_jobs, backend="loky") as pool:
        for ep in todo:
            t1 = time.time(); m = W.load(str(ck / f"ep{ep:03d}"), "final", dev)[0]; res = dict(run=a.run, configuration=cfg["configuration"], seed=seed, epoch=ep, scale={}, geometry={}, losses={}, gradients={}, probes={}); jobs = []; prefs = [Y.C] if plain else X.schedule_prefs("palora", X.GRID, min(ep * Y.L, Y.EP * Y.L - 1), Y.EP * Y.L); fin = True
            with torch.no_grad():
                for p, lam in pts.items():
                    for k in (1, 2):
                        x = I[k][part["heldout"]][:500].to(dev).float(); q = {ly: dict(activation_norm=float(z.norm(dim=1).median()), activation_max=float(z.abs().max()), finite=bool(torch.isfinite(z).all())) for ly, z in layers(m[f"enc_m{k}"], x, (lam[0], lam[k]))}
                        for (mm, ly), (b, d) in Y.effective(m, lam).items():
                            if mm == f"M{k}":
                                dl = sum(d.values()) if d else torch.zeros_like(b); q[ly] |= dict(base_weight=float(b.norm()), adapter_weight=float(dl.norm()), adapter_over_base=float(dl.norm() / b.norm()), combined_weight=float((b + dl).norm()), **{f"adapter_{f}": float(z.norm()) for f, z in d.items()})
                        res["scale"][f"{p}/M{k}"] = q; fin &= all(z["finite"] for z in q.values())
                    Z = {}
                    for k in (1, 2):
                        h = torch.cat([X.encode(m, k, I[k][i:i + 500].to(dev).float(), lam) for i in range(0, len(I[k]), 500)]); Z |= {f"h{k}": h, f"r{k}": m[f"proj_r{k}"](h), f"u{k}": m[f"proj_u{k}"](h)}
                    for r, z in Z.items():
                        H = z[part["heldout"]].double(); s = torch.linalg.svdvals(H - H.mean(0)); s = s / s.sum(); nn_ = F.normalize(H, dim=1); res["geometry"][f"{p}/{r}"] = dict(effective_rank=float(torch.exp(-(s * torch.log(s + 1e-12)).sum())), mean_pairwise_cosine=float((nn_.sum(0).pow(2).sum() - len(H)) / (len(H) * (len(H) - 1))), dead=int((H.std(0) < 1e-4).sum()))
                        for f in ("R", FAC[r]):
                            y = torch.as_tensor(np.unique(lab[f]["heldout"], return_inverse=True)[1], device=dev); mu = torch.stack([H[y == c].mean(0) for c in y.unique()]); w = torch.bincount(y).double()[:, None]; res["geometry"][f"{p}/{r}"][f"variance_share_{f}"] = float((w * (mu - H.mean(0)) ** 2).sum() / ((H - H.mean(0)) ** 2).sum())
                        if fin:
                            z_ = {s: z[q].float().cpu().numpy() for s, q in part.items()}; jobs += [((p, r, f, kd), z_) for f in ("R", FAC[r]) for kd in ("linear", "mlp")]
                    res["losses"][p] = Y.fixed_stats(m, fb, lam, dev)
                if not plain:
                    res["scale"]["largest_adapter_over_base_in_the_15_preferences"] = {f"{mm}/{ly}": max(float(sum(Y.effective(m, lam)[mm, ly][1].values()).norm() / Y.effective(m, lam)[mm, ly][0].norm()) for lam in prefs) for mm, ly in Y.effective(m)}
            if ep <= Y.EP_A:                                          # gradients
                P = Y.parts(m); a1, b1, a2, b2, _ = (t.to(dev) for t in fb[0]); n_ = len(a1); G = {}
                for lam in prefs:
                    acq = X.terms(m, torch.cat([a1, b1]), torch.cat([a2, b2]), lam, dict(n=n_, rho=0.0, s=None), False)[0]
                    for o, l_ in acq.items():
                        for k in ((1, 2) if o == "R" else (int(o[1]),)):
                            for f in ("base",) if plain else ("base", "R", "U"):
                                ps = [q for (mm, _, f_), v_ in P.items() if mm == f"M{k}" and f_ == f for q in v_]; g = torch.cat([z.flatten() for z in torch.autograd.grad(l_, ps, retain_graph=True, allow_unused=True, materialize_grads=True)]); G.setdefault((o, k, f), []).append(lam[("R", "U1", "U2").index(o)] / len(prefs) * g)
                S = {}
                for (o, k, f), gs in G.items():
                    gs = torch.stack([g for g in gs if g.norm() > 0]) if any(g.norm() > 0 for g in gs) else torch.zeros(1, len(gs[0]), device=dev); S[o, k, f] = gs.sum(0); c = F.normalize(gs, dim=1) @ F.normalize(gs, dim=1).T; res["gradients"][f"M{k}/{f}/L_{o}"] = dict(received=float(S[o, k, f].norm()), kept_after_summing=float(S[o, k, f].norm() / (gs.norm(dim=1).sum() + 1e-30)), lowest_cosine_between_preferences=float(c.min()))
                for k in (1, 2):
                    for f in ("base",) if plain else ("base", "R", "U"):
                        res["gradients"][f"M{k}/{f}/cosine_LR_LU"] = float(F.cosine_similarity(S["R", k, f], S[f"U{k}", k, f], 0))
                del G, S
            res["finite"] = fin
            for (p, r, f, kd), q in zip([j[0] for j in jobs], pool(delayed(V.fit_job)(j[0][3], j[1]["train"], j[1]["val"], {"x": {t: j[1][t] for t in ("test", "heldout")}}, lab[j[0][2]]) for j in jobs)):
                res["probes"][f"{p}|{r}|{f}|{kd}"] = {t: 100 * z for t, z in q["x"].items()}
            res["seconds"] = time.time() - t1; fp = out / f"{a.run}_ep{ep:03d}.json"; json.dump(res, open(str(fp) + ".tmp", "w")); os.replace(str(fp) + ".tmp", fp)
            g = lambda q: "/".join(f"{res['probes'][q + '|' + k]['heldout']:.0f}" for k in ("linear", "mlp"))      # noqa: E731
            print(f"{a.run} epoch {ep}: size of h2 before normalisation {({p: float('%.2g' % res['scale'][p + '/M2']['final']['activation_norm']) for p in pts})} | L_U2 {({p: round(res['losses'][p]['L_U2'], 2) for p in pts})} (shape only {res['losses']['C']['floor/L_U2']:.2f})" + (f" | texture h2 C {g('C|h2|U2')} | deformation h1 C {g('C|h1|U1')} | shape u1 {g('C|u1|R')} u2 {g('C|u2|R')}" if jobs else "") + f" | {res['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
