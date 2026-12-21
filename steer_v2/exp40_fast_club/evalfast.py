"""Experiments 40 and 41: evaluation of ONE Trifeature checkpoint (Exp40 CLUB arms, Exp41 cross-modal residual arms, references).
Fixed-dimensional representations only (no adaptive read-out). Labels only in probes / diagnostics.

points     15-point side-4 grid + centroid (--full) or R / U1 / U2 / C
reps       h1, h2, r1, r2, fusedR = normalize((r1 + r2) / 2), u1, u2, concat = [h1, h2] (fixed encoder concatenation),
           fused = [fusedR, u1, u2] (fixed fused head representation); Exp41 runs also P1 = P_21(h2), P2 = P_12(h1),
           e1 = h1 - P1, e2 = h2 - P2 (alpha = 1, as at inference) and u_k = g_Uk(e_k) (u_k_bypass = g_Uk(h_k) audit)
probes     full-supervision linear probe of shape (R), deformation (U1), texture (U2) for every rep at every point (held-out
           3000 and test 200); at R / U1 / U2 / C also 1-shot and 25-shot (3 draws) for fusedR, concat, fused, h1, h2, u1, u2, and
           a one-hidden-layer MLP probe (nonlinear accessibility) for h1, h2, u1, u2 (+ e1, e2)
controls   (R / U1 / U2 / C) cross-modal post-hoc ridge residual e_k^post = h_k - Ridge(h_other -> h_k) (frozen-encoder control),
           shuffled-pair version, ORACLE residual e_k^oracle = h_k - E_train[h_k | shape label] (labelled; diagnostic only)
separation (R / U1 / U2 / C) linear CKA(u_k, r_k), ridge R^2 u_k -> r_k and r_k -> u_k, RBF-HSIC(u_k, r_k) with a 20-permutation
           null, effective rank / dead dimensions / norms of every head
leakage    (R / U1 / U2 / C; residuals = trained e_k for Exp41 runs, e_k^post otherwise) counterfactual partners on held-out:
           M1 residual with M2 swapped for a same-shape, different-texture image (and M2 residual with M1 swapped for a same-shape,
           different-deformation image): relative change of e_k, change of the residual's own-factor probe predictions, and
           accuracy of predicting the SWAPPED-IN image's texture (deformation) from the new residual
    python3 steer_v2/exp40_fast_club/evalfast.py --run exp40_cond_A_s42 --which final --full --out <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp38_residual_pathway")]
import eval38 as E38                                              # noqa: E402  (paths, data, probe, ridge_fit, erank)
from common import load, trunk, head, mix, DATA, lam_key           # noqa: E402
from probe_encoders import Imgs, probe, N_TRAIN, N_TEST            # noqa: E402
from lib.paths import PHASES                                       # noqa: E402

FOUR, GRID, FACT = E38.FOUR, E38.GRID, ("R", "U1", "U2")


@torch.no_grad()
def features(m, X, lam, dev, xres, bs=500):
    (a, b), (c, d) = mix(lam)
    out = {}
    for s_, (x1, x2) in X.items():
        acc = {}
        for i in range(0, len(x1), bs):
            h1 = head(m["enc_m1"], trunk(m["enc_m1"], x1[i:i + bs].to(dev)), a, b)
            h2 = head(m["enc_m2"], trunk(m["enc_m2"], x2[i:i + bs].to(dev)), c, d)
            r1, r2 = m["proj_r1"](h1), m["proj_r2"](h2)
            D = dict(h1=h1, h2=h2, r1=r1, r2=r2, fusedR=F.normalize((r1 + r2) / 2, dim=-1), concat=torch.cat([h1, h2], 1))
            if xres:
                p1, p2 = m["pred_21"](h2), m["pred_12"](h1)
                D.update(P1=p1, P2=p2, e1=h1 - p1, e2=h2 - p2, u1=m["proj_u1"](h1 - p1), u2=m["proj_u2"](h2 - p2),
                         u1_bypass=m["proj_u1"](h1), u2_bypass=m["proj_u2"](h2))
            else:
                D.update(u1=m["proj_u1"](h1), u2=m["proj_u2"](h2))
            D["fused"] = torch.cat([D["fusedR"], D["u1"], D["u2"]], 1)
            for k, v in D.items():
                acc.setdefault(k, []).append(v.cpu())
        out[s_] = {k: torch.cat(v).numpy() for k, v in acc.items()}
    return out


def lin_cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def hsic_rbf(X, Y, n=1000, perms=20, seed=0):
    rng = np.random.default_rng(seed); idx = rng.choice(len(X), min(n, len(X)), replace=False); X, Y = X[idx], Y[idx]

    def K(Z):
        d = ((Z[:, None] - Z[None]) ** 2).sum(-1); return np.exp(-d / np.median(d[d > 0]))
    Kx, Ky = K(X), K(Y); m_ = len(X); H = np.eye(m_) - 1 / m_
    Kxc = H @ Kx @ H
    stat = lambda Kyy: float((Kxc * (H @ Kyy @ H)).sum() / (m_ - 1) ** 2)           # noqa: E731
    s = stat(Ky); null = [stat(Ky[np.ix_(p, p)]) for p in (rng.permutation(m_) for _ in range(perms))]
    return dict(hsic=s, null_mean=float(np.mean(null)), null_max=float(np.max(null)), ratio=s / max(float(np.mean(null)), 1e-12))


def mlp_probe(Ztr, ytr, Zte, yte):
    sc = StandardScaler().fit(Ztr)
    clf = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, validation_fraction=0.1, max_iter=200, random_state=0).fit(sc.transform(Ztr), ytr)
    return float(clf.score(sc.transform(Zte), yte))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--which", default="final"); ap.add_argument("--out", required=True)
    ap.add_argument("--full", action="store_true"); ap.add_argument("--device", default="cuda"); ap.add_argument("--n-jobs", type=int, default=14)
    ap.add_argument("--small", action="store_true"); ap.add_argument("--no-extra", action="store_true", help="probes only (snapshots)")
    a = ap.parse_args(); t0 = time.time(); dev = a.device
    ck = os.path.join(str(PHASES["exp29"].parent / "checkpoints"), a.run)
    m, cfg = load(ck, a.which, a.device)
    pre = {"final": "", "best": "best_", "cwes": "cwes_"}.get(a.which, f"{a.which}_")
    xres = os.path.exists(os.path.join(ck, f"{pre}pred_21.pth"))
    if xres:
        for k in ("pred_21", "pred_12"):
            m[k] = torch.nn.Linear(cfg.get("latent_dim", 512), cfg.get("latent_dim", 512)).to(dev)
            m[k].load_state_dict(torch.load(os.path.join(ck, f"{pre}{k}.pth"), map_location=dev))
    for v in m.values():
        v.eval()
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    if a.small:
        split = {k: v[:300] for k, v in split.items()}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in FACT} for s, rr in split.items()}
    X = {s: tuple(torch.cat(list(torch.utils.data.DataLoader(Imgs(DATA, rr, key), batch_size=250, num_workers=8))) for key in ("M1_path", "M2_path"))
         for s, rr in split.items()}
    pts = {lam_key(l): l for l in (GRID + [FOUR["C"]] if a.full else FOUR.values())}
    named = [lam_key(l) for l in FOUR.values()]
    res = dict(run=a.run, which=a.which, seed=cfg.get("seed"), arm=cfg.get("arm"), xres=xres, command=cfg.get("command"),
               points={}, shots={}, mlp={}, controls={}, separation={}, geometry={}, leakage={})
    reps = ["h1", "h2", "r1", "r2", "fusedR", "u1", "u2", "concat", "fused"] + (["P1", "P2", "e1", "e2", "u1_bypass", "u2_bypass"] if xres else [])
    for name, lam in pts.items():
        Fe = features(m, X, lam, dev, xres)
        res["points"][name] = dict(lam=list(lam), acc=E38.probes(Fe, lab, reps, a.n_jobs))
        if name not in named or a.no_extra:
            print(f"  {a.run} {a.which} {name} ({(time.time() - t0) / 60:.1f} min)", flush=True); continue
        # few-shot
        sh = {}
        for rep in ("fusedR", "concat", "fused", "h1", "h2", "u1", "u2"):
            for f in FACT:
                for k in (1, 25):
                    v = [probe(Fe["train"][rep], lab["train"][f], Fe["val"][rep], lab["val"][f], {"heldout": (Fe["heldout"][rep], lab["heldout"][f]),
                               "test": (Fe["test"][rep], lab["test"][f])}, k, draw=dr, n_cls=int(max(lab[s][f].max() for s in lab)) + 1) for dr in range(3)]
                    sh[f"{rep}|{f}|{k}"] = {s: float(np.mean([x[s] for x in v])) for s in ("heldout", "test")}
        res["shots"][name] = sh
        res["mlp"][name] = {f"{rep}|{f}": mlp_probe(Fe["train"][rep], lab["train"][f], Fe["heldout"][rep], lab["heldout"][f])
                            for rep in ["h1", "h2", "u1", "u2"] + (["e1", "e2"] if xres else []) for f in FACT}
        # controls: cross-modal post-hoc / shuffled / oracle residuals
        extra = {s_: {} for s_ in Fe}
        post = {}
        for k, h, o in ((1, "h1", "h2"), (2, "h2", "h1")):
            Pp = E38.ridge_fit(Fe["train"][o], Fe["train"][h], Fe["val"][o], Fe["val"][h])
            perm = np.random.default_rng(0).permutation(len(Fe["train"][o]))
            Ps = E38.ridge_fit(Fe["train"][o][perm], Fe["train"][h], Fe["val"][o], Fe["val"][h])
            mu = {c: Fe["train"][h][lab["train"]["R"] == c].mean(0) for c in np.unique(lab["train"]["R"])}
            post[k] = Pp
            for s_ in Fe:
                extra[s_][f"e{k}_post"] = Fe[s_][h] - Pp.predict(Fe[s_][o])
                extra[s_][f"e{k}_shuf"] = Fe[s_][h] - Ps.predict(Fe[s_][o])
                extra[s_][f"e{k}_oracle"] = Fe[s_][h] - np.stack([mu[c] for c in lab[s_]["R"]])
            res.setdefault("posthoc_r2", {})[name] = res.get("posthoc_r2", {}).get(name, {}) | {f"m{k}": E38.r2(Fe["heldout"][h], Pp.predict(Fe["heldout"][o]))}
        for s_ in Fe:
            Fe[s_].update(extra[s_])
        res["controls"][name] = E38.probes(Fe, lab, [f"e{k}_{t}" for k in (1, 2) for t in ("post", "shuf", "oracle")], a.n_jobs)
        # separation and geometry
        sep, geo = {}, {}
        for k in (1, 2):
            U, R = Fe["heldout"][f"u{k}"], Fe["heldout"][f"r{k}"]
            sep[f"m{k}"] = dict(cka=lin_cka(U, R), r2_u_to_r=E38.r2(R, Ridge(1.0).fit(Fe["train"][f"u{k}"], Fe["train"][f"r{k}"]).predict(U)),
                                r2_r_to_u=E38.r2(U, Ridge(1.0).fit(Fe["train"][f"r{k}"], Fe["train"][f"u{k}"]).predict(R)), hsic=hsic_rbf(U, R))
        for rep in [x for x in reps if x not in ("concat", "fused")]:
            Z = Fe["heldout"][rep]
            geo[rep] = dict(erank=E38.erank(Z), dead=int((Z.std(0) < 1e-4).sum()), norm=float(np.linalg.norm(Z, axis=1).mean()))
        res["separation"][name], res["geometry"][name] = sep, geo
        # counterfactual leakage (held-out)
        lk = {}
        rng = np.random.default_rng(1)
        L = lab["heldout"]
        for k, own, other, swapmod in ((1, "U1", "U2", 1), (2, "U2", "U1", 0)):
            idx = np.arange(len(L["R"]))
            part = np.array([rng.choice(np.where((L["R"] == L["R"][i]) & (L[other] != L[other][i]))[0]) if np.any((L["R"] == L["R"][i]) & (L[other] != L[other][i])) else i for i in idx])
            Xs = {"heldout": (X["heldout"][0], X["heldout"][1][part]) if swapmod == 1 else (X["heldout"][0][part], X["heldout"][1])}
            Fs = features(m, Xs, lam, dev, xres)["heldout"]
            if xres:
                e_o, e_s, e_tr = Fe["heldout"][f"e{k}"], Fs[f"e{k}"], Fe["train"][f"e{k}"]
            else:
                o = "h2" if k == 1 else "h1"
                e_o, e_tr = Fe["heldout"][f"e{k}_post"], Fe["train"][f"e{k}_post"]
                e_s = Fs[f"h{k}"] - post[k].predict(Fs[o])
            sc = StandardScaler().fit(e_tr)
            co = LogisticRegression(max_iter=1000, C=0.1).fit(sc.transform(e_tr), lab["train"][own])
            cx = LogisticRegression(max_iter=1000, C=0.1).fit(sc.transform(e_tr), lab["train"][other])
            lk[f"m{k}"] = dict(residual="trained e" if xres else "post-hoc e", rel_change=float((np.linalg.norm(e_s - e_o, axis=1) / np.linalg.norm(e_o, axis=1)).mean()),
                               own_pred_change=float((co.predict(sc.transform(e_s)) != co.predict(sc.transform(e_o))).mean()),
                               other_acc_swapped_in=float((cx.predict(sc.transform(e_s)) == L[other][part]).mean()),
                               other_acc_original=float((cx.predict(sc.transform(e_o)) == L[other]).mean()))
        res["leakage"][name] = lk
        print(f"  {a.run} {a.which} {name} + extras ({(time.time() - t0) / 60:.1f} min)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{a.run}__{a.which}.json"); res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(fp, "w")); print("->", fp, flush=True)


if __name__ == "__main__":
    main()
