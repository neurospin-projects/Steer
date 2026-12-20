"""Experiment 38, sections 6 and 14-17, for ONE Trifeature checkpoint (an Exp38 run at any saved stage, or a reference).

Representations at preference lambda (inference alpha = 1 for residual models; references have no predictor):
  h1, h2 (encoder), r1, r2 (shared heads), fused R^ = norm((r1 + r2)/2), P1(r1), P2(r2) (trained predictors),
  e_k = h_k - P_k(r_k), u_k = proj_uk(e_k)   (residual models)   |   u_k = proj_uk(h_k)   (references)
Accessibility: probe_encoders.probe (StandardScaler + logistic regression, C on validation, full labels; train = the 2,400
labelled training images) of shape (R), deformation (U1) and texture (U2) from every representation, on held-out 3000 AND
the 200-image test set.  Points: the 15-point grid + centroid (--full) or R / U1 / U2 / C (--light, training stages).
Controls at R / U1 / U2 / C (section 6, 15, 16):
  bypass       u_k(alpha = 0) = proj_uk(h_k)            pred_only  P_k(r_k) alone (already in the main set)
  posthoc      e*_k = h_k - P*_k(r_k), P* = ridge fitted on frozen TRAIN features (alpha on validation): the converged
               linear predictor (predictor-convergence audit: held-out R^2 of P vs P*)
  shuffled     e^sh_k with P^sh fitted on randomly re-paired (r, h)
  randproj     e^rp_k = h_k - G r_k, G a fixed Gaussian 256 -> 512 map scaled to the mean norm of the trained P_k(r_k)
  Rheavy_ref   e_k(lambda) = h_k(lambda) - P_k(r_k(0.5, 0.25, 0.25)) at U1 / U2 / C: a fixed R-heavy shared reference
  (references, no trained predictor: posthoc / shuffled / randproj are still computed)
Collapse / geometry at R / U1 / U2 / C: effective rank, dead dimensions (sd < 1e-4), mean norms of h, P(r), e, ||e|| / ||h||.
Gradients (--grad, final stage): routed L_R / L_U1 / L_U2 gradient norms per parameter group (each LoRA layer W / R adapter /
U adapter, heads) at R / U1 / U2 / C / heavy points with the trained pathway, base / adapter / head shares, cos(L_Uk, L_R) on
the shared base groups, and cos(aggregate over the 15-point grid, centroid gradient).
    python3 steer_v2/exp38_residual_pathway/eval38.py --run exp38_cond_progressive_s42 --which final --full --grad --out <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp28_steer_v2_reference"), os.path.join(HERE, "..", "exp32_adapter_strength_and_interference"),
                os.path.join(HERE, "..", "exp36_critic_annealing")]
import simplex_diagnostics as SD                               # noqa: E402  (exp08 / exp07 paths, data, probe protocol)
from common import load, trunk, head, mix, PREFS, DATA, lam_key  # noqa: E402
from probe_encoders import Imgs, probe, N_TRAIN, N_TEST        # noqa: E402
from lib.paths import PHASES                                   # noqa: E402

GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)]
FOUR = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0), "C": (1 / 3, 1 / 3, 1 / 3)}
RHEAVY = (0.5, 0.25, 0.25)
FACTORS = {"R": 0, "U1": 1, "U2": 2}


def erank(X):
    s = np.linalg.svd(X - X.mean(0), compute_uv=False); p = s / max(s.sum(), 1e-12)
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


@torch.no_grad()
def features(m, X, lam, device, preds, bs=500):
    (a, b), (c, d) = mix(lam)
    out = {}
    for s_, (x1, x2) in X.items():
        acc = {}
        for i in range(0, len(x1), bs):
            h1 = head(m["enc_m1"], trunk(m["enc_m1"], x1[i:i + bs].to(device)), a, b)
            h2 = head(m["enc_m2"], trunk(m["enc_m2"], x2[i:i + bs].to(device)), c, d)
            r1, r2 = m["proj_r1"](h1), m["proj_r2"](h2)
            d_ = {"h1": h1, "h2": h2, "r1": r1, "r2": r2, "fusedR": F.normalize((r1 + r2) / 2, dim=-1)}
            if preds:
                p1, p2 = preds[0](r1), preds[1](r2)
                d_.update(P1=p1, P2=p2, e1=h1 - p1, e2=h2 - p2, u1=m["proj_u1"](h1 - p1), u2=m["proj_u2"](h2 - p2),
                          u1_bypass=m["proj_u1"](h1), u2_bypass=m["proj_u2"](h2))
            else:
                d_.update(u1=m["proj_u1"](h1), u2=m["proj_u2"](h2))
            for k, v in d_.items():
                acc.setdefault(k, []).append(v.cpu())
        out[s_] = {k: torch.cat(v).numpy() for k, v in acc.items()}
    return out


def probes(Fe, lab, reps, n_jobs):
    jobs, meta = [], []
    for rep in reps:
        for f in FACTORS:
            jobs.append(delayed(probe)(Fe["train"][rep], lab["train"][f], Fe["val"][rep], lab["val"][f],
                                       {"heldout": (Fe["heldout"][rep], lab["heldout"][f]), "test": (Fe["test"][rep], lab["test"][f])}, 0,
                                       n_cls=int(max(int(lab[s_][f].max()) for s_ in lab)) + 1))
            meta.append((rep, f))
    out = Parallel(n_jobs=n_jobs, prefer="threads")(jobs)
    return {f"{rep}|{f}": {k: v for k, v in o.items() if k in ("C", "val", "heldout", "test")} for (rep, f), o in zip(meta, out)}


def ridge_fit(Xtr, Ytr, Xva, Yva):
    best = None
    for al in (1e-3, 1e-2, 0.1, 1.0, 10.0):
        mdl = Ridge(alpha=al).fit(Xtr, Ytr); r2 = 1 - ((Yva - mdl.predict(Xva)) ** 2).sum() / ((Yva - Yva.mean(0)) ** 2).sum()
        if best is None or r2 > best[0]:
            best = (r2, mdl)
    return best[1]


def r2(Y, P):
    return float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--which", default="final"); ap.add_argument("--out", required=True)
    ap.add_argument("--full", action="store_true"); ap.add_argument("--grad", action="store_true"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-jobs", type=int, default=14); ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    ck = os.path.join(str(PHASES["exp29"].parent / "checkpoints"), a.run)
    m, cfg = load(ck, a.which, a.device)
    pre = {"final": "", "best": "best_", "cwes": "cwes_"}.get(a.which, f"{a.which}_")
    preds = None
    if os.path.exists(os.path.join(ck, f"{pre}pred_1.pth")):
        preds = []
        for k in (1, 2):
            P = torch.nn.Linear(cfg.get("proj_dim", 256), cfg.get("latent_dim", 512)).to(a.device)
            P.load_state_dict(torch.load(os.path.join(ck, f"{pre}pred_{k}.pth"), map_location=a.device)); P.eval(); preds.append(P)
    for v in m.values():
        v.eval()
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    if a.small:
        split = {k: v[:300] for k, v in split.items()}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in FACTORS} for s, rr in split.items()}
    X = {s: tuple(torch.cat(list(torch.utils.data.DataLoader(Imgs(DATA, rr, key), batch_size=250, num_workers=8))) for key in ("M1_path", "M2_path"))
         for s, rr in split.items()}
    pts = {lam_key(l): l for l in (GRID + [FOUR["C"]] if a.full else FOUR.values())}
    res = dict(run=a.run, which=a.which, seed=cfg["seed"], arm=cfg["arm"], resid_schedule=cfg.get("resid_schedule"), has_predictor=preds is not None,
               epoch=cfg.get("epochs") if a.which == "final" else a.which, points={}, controls={}, geometry={}, predictor_audit={})
    base_reps = ["h1", "h2", "r1", "r2", "fusedR", "u1", "u2"] + (["P1", "P2", "e1", "e2"] if preds else [])
    Fr = features(m, X, RHEAVY, a.device, preds) if preds else None
    for name, lam in pts.items():
        Fe = features(m, X, lam, a.device, preds)
        res["points"][name] = dict(lam=list(lam), acc=probes(Fe, lab, base_reps, a.n_jobs))
        if name in [lam_key(l) for l in FOUR.values()]:
            ctrl, geo, aud = {}, {}, {}
            for k in (1, 2):
                h, r = f"h{k}", f"r{k}"
                Ptr = ridge_fit(Fe["train"][r], Fe["train"][h], Fe["val"][r], Fe["val"][h])
                perm = np.random.default_rng(0).permutation(len(Fe["train"][r]))
                Psh = ridge_fit(Fe["train"][r][perm], Fe["train"][h], Fe["val"][r], Fe["val"][h])
                G = np.random.default_rng(7).normal(size=(Fe["train"][r].shape[1], Fe["train"][h].shape[1]))
                scale = (np.linalg.norm(Fe["train"][f"P{k}"], axis=1).mean() if preds else np.linalg.norm(Ptr.predict(Fe["train"][r]), axis=1).mean()) \
                    / max(np.linalg.norm(Fe["train"][r] @ G, axis=1).mean(), 1e-12)
                extra = {}
                for s_ in Fe:
                    extra.setdefault(s_, {})
                    extra[s_][f"e{k}_posthoc"] = Fe[s_][h] - Ptr.predict(Fe[s_][r])
                    extra[s_][f"e{k}_shuffled"] = Fe[s_][h] - Psh.predict(Fe[s_][r])
                    extra[s_][f"e{k}_randproj"] = Fe[s_][h] - scale * (Fe[s_][r] @ G)
                    if preds and name != lam_key(FOUR["R"]):
                        extra[s_][f"e{k}_Rheavy_ref"] = Fe[s_][h] - Fr[s_][f"P{k}"]
                        with torch.no_grad():
                            extra[s_][f"u{k}_Rheavy_ref"] = m[f"proj_u{k}"](torch.tensor(extra[s_][f"e{k}_Rheavy_ref"], device=a.device)).cpu().numpy()
                for s_ in Fe:
                    Fe[s_].update(extra[s_])
                aud[f"m{k}"] = dict(posthoc_heldout_r2=r2(Fe["heldout"][h], Ptr.predict(Fe["heldout"][r])),
                                    shuffled_heldout_r2=r2(Fe["heldout"][h], Psh.predict(Fe["heldout"][r])),
                                    trained_heldout_r2=(r2(Fe["heldout"][h], Fe["heldout"][f"P{k}"]) if preds else None))
                for rep in [h, r, f"u{k}"] + ([f"P{k}", f"e{k}", f"u{k}_bypass"] if preds else []):
                    Z = Fe["heldout"][rep]
                    geo[rep] = dict(erank=erank(Z), dead=int((Z.std(0) < 1e-4).sum()), dim=int(Z.shape[1]), norm=float(np.linalg.norm(Z, axis=1).mean()))
                if preds:
                    geo[f"m{k}_resid_ratio"] = float((np.linalg.norm(Fe["heldout"][f"e{k}"], axis=1) / np.linalg.norm(Fe["heldout"][h], axis=1)).mean())
            creps = [x for x in next(iter(Fe.values())) if any(t in x for t in ("posthoc", "shuffled", "randproj", "Rheavy", "bypass"))]
            ctrl = probes(Fe, lab, creps, a.n_jobs)
            res["controls"][name], res["geometry"][name], res["predictor_audit"][name] = ctrl, geo, aud
        print(f"  {a.run} {a.which} {name} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if a.grad:
        res["gradients"] = gradients(a, m, preds, cfg)
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{a.run}__{a.which}.json"); res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(fp, "w"))
    print("->", fp, flush=True)


def gradients(a, m, preds, cfg):
    """routed gradients with the trained pathway (alpha = 1), mined unified U1 as in training."""
    import argparse as _ap
    import critic36 as C36
    P = C36.Trif(_ap.Namespace(device=a.device, run=a.run))
    T, PG = P.PG.T, P.PG
    if preds:
        P.m["pred_1"], P.m["pred_2"] = preds
        T.RESID_ON, T.RESID_ALPHA = True, 1.0
    for v in P.m.values():
        v.eval()
    T.CLUB_OFF, T.LAM_CLUB, T.LAM_CLUB_U1 = True, 0.0, 0.0
    P.batch(); views, bidx, xp, pidx = P.mined
    kind = lambda g: "head" if g.startswith("proj") else ("adapter" if "adapter" in g else "base")   # noqa: E731

    def routed(lam):
        T.U1_SHAPE_SIM = torch.zeros(1, device=a.device); T.MINED_P = (xp.to(a.device), (pidx >= 0).to(a.device)); T.MINED_IDX = (bidx, pidx, None)
        tt = PG.terms(P.m, views, P.PG.C.mix(lam), a.device, club=False)
        T.U1_SHAPE_SIM = None; T.MINED_P = None; T.MINED_IDX = None
        out = {}
        for name, k in (("R", 0), ("U1", 1), ("U2", 2)):
            if lam[k] == 0:
                continue
            for g, ps in P.G.items():
                mod = g.split(":")[0]
                okk = (name == "R" and "Uadapter" not in g and g not in ("proj_u1", "proj_u2")) or \
                      (name != "R" and ((mod == ("M1" if name == "U1" else "M2") and "Radapter" not in g) or g == ("proj_u1" if name == "U1" else "proj_u2")))
                if okk:
                    gs = torch.autograd.grad(lam[k] * tt[k], ps, retain_graph=True, allow_unused=True)
                    out[(name, g)] = torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1) for p, x in zip(ps, gs)]).double().cpu()
        del tt
        return out
    cos = lambda x, y: None if float(x.norm()) < 1e-20 or float(y.norm()) < 1e-20 else float(x @ y / (x.norm() * y.norm()))   # noqa: E731
    pts = {**FOUR, "R-heavy": (0.5, 0.25, 0.25), "U1-heavy": (0.25, 0.5, 0.25), "U2-heavy": (0.25, 0.25, 0.5)}
    G_ = {pn: routed(l) for pn, l in pts.items()}
    res = {}
    for pn, g in G_.items():
        rows = {}
        for name in ("R", "U1", "U2"):
            gs = {gg: v for (n, gg), v in g.items() if n == name}
            if not gs:
                continue
            tot = sum(float(v.norm()) ** 2 for v in gs.values())
            rows[name] = dict(norm=tot ** 0.5, share={kd: sum(float(v.norm()) ** 2 for gg, v in gs.items() if kind(gg) == kd) / tot for kd in ("base", "adapter", "head")})
        conf = {}
        for k in ("U1", "U2"):
            cs = [cos(g[(k, gg)], g[("R", gg)]) for (n, gg) in g if n == k and kind(gg) == "base" and ("R", gg) in g]
            cs = [c for c in cs if c is not None]
            conf[k] = float(np.median(cs)) if cs else None
        res[pn] = dict(terms=rows, cos_U_vs_R_on_base=conf)
    agg = {}
    for l in GRID:
        for k_, v in routed(l).items():
            agg[k_] = v / len(GRID) if k_ not in agg else agg[k_] + v / len(GRID)
    groups = {gg for (_, gg) in agg}
    tot = lambda D, gg: sum((v for (n, g2), v in D.items() if g2 == gg), torch.zeros(1, dtype=torch.float64))   # noqa: E731
    cs = [cos(tot(agg, gg), tot(G_["C"], gg)) for gg in groups]
    res["aggregate_vs_centroid_median_cos"] = float(np.median([c for c in cs if c is not None]))
    T.RESID_ON, T.RESID_ALPHA = False, 0.0
    return res


if __name__ == "__main__":
    main()
