"""Experiment 35 -- Trifeature V2 reference (existing checkpoints only; the sealed set is never read).

For STEER V2.0 (Exp27 arm D, `exp27_cond_d9600unifullexcl`, CLUB 0.5) and its no-CLUB ablation (Exp29 C1,
`exp29_cond_unifullexcl_club0`), checkpoint `cwes`, at R / U1 / U2 / centroid / mixed points:
  head dependence and cross predictability (dep_core; train subset 3000, validation 3000, test 3000 of the standard splits)
  CLUB-critic reliability on (u1 | r1), (u2 | r2); collapse controls
  factor accessibility: linear probe (fit train, C on validation) of shape (R), deformation (U1), texture (U2) from
  h1, h2, r1, r2, u1, u2, R  -> test AND held-out accuracy
  layer-wise CLUB gradient ratio (Exp32 decomposition): for conv1..conv5 and the final layer of each encoder, the U
  adapters, R adapters and base weights, and the heads: club part = grad[L_Uk with CLUB] - grad[L_Uk without CLUB]
  (both lambda-weighted, exclusive routing), gamma = ||club part|| / ||routed SSL gradient of the group||
    python3 steer_v2/exp35_club_strength/synth35.py --run exp27_cond_d9600unifullexcl_s42 --out <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp28_steer_v2_reference"), os.path.join(HERE, "..", "exp32_adapter_strength_and_interference")]
import dep_core as D                                                                           # noqa: E402
import simplex_diagnostics as SD                                                               # noqa: E402  (Trifeature data + forward)
import preference_gradients as PG                                                              # noqa: E402  (layer groups, term capture)
T, Cm = PG.T, PG.C
PTS = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0), "C": (1 / 3, 1 / 3, 1 / 3),
       "R-heavy": (0.5, 0.25, 0.25), "U1-heavy": (0.25, 0.5, 0.25), "U2-heavy": (0.25, 0.25, 0.5)}


def probe(Xtr, ytr, Xva, yva, Xte, yte, Xho, yho):
    sc = StandardScaler().fit(Xtr); a, b, c, d = (sc.transform(x) for x in (Xtr, Xva, Xte, Xho))
    best = max(((C_, float((LogisticRegression(C=C_, max_iter=1000).fit(a, ytr).predict(b) == yva).mean())) for C_ in (0.01, 0.1, 1.0, 10.0)), key=lambda t: t[1])
    clf = LogisticRegression(C=best[0], max_iter=1000).fit(a, ytr)
    return dict(test=100 * float((clf.predict(c) == yte).mean()), heldout=100 * float((clf.predict(d) == yho).mean()), C=best[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--which", default="cwes"); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--n-batches", type=int, default=4); ap.add_argument("--small", action="store_true")
    ap.add_argument("--no-grad", action="store_true", help="Exp37: skip the CLUB-gradient section (its objective is the CLUB-era one)")
    a = ap.parse_args()
    t0 = time.time()
    ck = os.path.join(str(PG.PHASES["exp29"].parent / "checkpoints"), a.run)
    m, cfg = Cm.load(ck, a.which, a.device)
    for v in m.values():
        v.eval()
    recs = json.load(open(os.path.join(SD.DATA, "metadata.json"))); held = json.load(open(os.path.join(SD.DATA, "metadata_heldout.json")))
    split = {"train": recs[:SD.N_TRAIN], "val": recs[SD.N_TRAIN:SD.N_TRAIN + SD.N_TEST], "test": recs[SD.N_TRAIN + SD.N_TEST:SD.N_TRAIN + 2 * SD.N_TEST], "heldout": held}
    nmax = 300 if a.small else 3000
    split = {s: v[:nmax] for s, v in split.items()}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in ("R", "U1", "U2")} for s, rr in split.items()}
    X = {s: tuple(torch.cat(list(DataLoader(SD.Imgs(SD.DATA, rr, key), batch_size=250, num_workers=8))) for key in ("M1_path", "M2_path")) for s, rr in split.items()}
    res = dict(run=a.run, which=a.which, seed=cfg["seed"], lam_club=cfg.get("lam_club"), points={},
               gradient_note="CLUB parts are computed with the global beta of train.py (0.5); for a CLUB-off run the stored critic is untrained, so its CLUB gradient is a counterfactual only")
    for pn, lam in PTS.items():
        F = SD.represent(m, X, *Cm.mix(lam), a.device)
        F = {s: {"h1": f["m1"], "h2": f["m2"], "r1": f["r1"], "r2": f["r2"], "u1": f["u1"], "u2": f["u2"], "R": f["fusedR"]} for s, f in F.items()}
        out = {"pairs": {}, "cross": {}, "collapse": {}, "critic": {}, "access": {}}
        for x, z in (("r1", "u1"), ("r2", "u2"), ("r1", "r2"), ("r1", "u2"), ("r2", "u1"), ("u1", "u2")):
            e = dict(lin_cka=D.lin_cka(F["test"][x], F["test"][z]), rbf_cka=D.rbf_cka(F["test"][x], F["test"][z]), hsic=D.hsic_test(F["test"][x], F["test"][z]))
            e[f"{z}<-{x}"] = D.predictability(F["train"][x], F["train"][z], F["val"][x], F["val"][z], F["test"][x], F["test"][z])
            e[f"{x}<-{z}"] = D.predictability(F["train"][z], F["train"][x], F["val"][z], F["val"][x], F["test"][z], F["test"][x])
            out["pairs"][f"{x}~{z}"] = e
        for x, z in (("h2", "u1"), ("r2", "u1"), ("h1", "u2"), ("r1", "u2")):
            out["cross"][f"{z}<-{x}"] = D.predictability(F["train"][x], F["train"][z], F["val"][x], F["val"][z], F["test"][x], F["test"][z])
        for k in F["test"]:
            out["collapse"][k] = D.collapse(F["test"][k], {f: lab["test"][f] for f in ("R", "U1", "U2")})
            out["access"][k] = {f: probe(F["train"][k], lab["train"][f], F["val"][k], lab["val"][f], F["test"][k], lab["test"][f], F["heldout"][k], lab["heldout"][f])
                                for f in ("R", "U1", "U2")}
        for (u, r), cname in ((("u1", "r1"), "club_1"), (("u2", "r2"), "club_2")):
            out["critic"][f"{u}|{r}"] = D.critic_reliability(F["train"][u], F["train"][r], F["val"][u], F["val"][r], a.device, steps=200 if a.small else 1500)
            # the TRAINED critic is stored in Trifeature checkpoints (not in MultiBench ones): audit it directly
            est, ll = D._club_estimate(m[cname], F["val"][u], F["val"][r], a.device, 128)
            out["critic"][f"{u}|{r}"]["trained_critic"] = dict(club_val_bs128=est, val_infonce_loss=ll, pair_auc_val=D._pair_auc(m[cname], F["val"][u], F["val"][r], a.device),
                                                              note="untrained (random) if the run had CLUB off" if not cfg.get("lam_club") else "trained with the model")
        out["lam"] = list(lam); res["points"][pn] = out
        print(f"  {a.run} {pn} representations done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if a.no_grad:
        os.makedirs(a.out, exist_ok=True); res["minutes"] = (time.time() - t0) / 60
        fp = os.path.join(a.out, f"trifeature__{a.run}__{a.which}.json"); json.dump(res, open(fp, "w")); print("->", fp, flush=True); return
    # ---- layer-wise CLUB gradient ratio (training batches of the mined dataset, as Exp32)
    XD = str(PG.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")
    mp = np.load(os.path.join(PG.HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{cfg['seed']}.npz"))["full"]
    ds = T.MinedExpanded(Cm.DATA, XD, mp)
    T.U1_MODE, T.NN_ALPHA, T.U1_FORM = "mined_full", float(cfg.get("nn_weight", 1.0)), cfg.get("u1_form")
    for v in m.values():
        v.train()
    layers = list(PG.LAYER_IDX)
    G = {}
    for e, tag in (("enc_m1", "M1"), ("enc_m2", "M2")):
        for l in layers:
            G[f"{tag}:{l}:W"] = PG.base_params(m[e], l)
            G[f"{tag}:{l}:Radapter"] = PG.layer_params(m[e], l, ("A_r", "B_r")); G[f"{tag}:{l}:Uadapter"] = PG.layer_params(m[e], l, ("A_u", "B_u"))
    for h in ("proj_r1", "proj_r2", "proj_u1", "proj_u2"):
        G[h] = list(m[h].parameters())
    def permitted(term, g):                  # exclusive routing of STEER V2.0
        mod = g.split(":")[0]
        if term == "R":
            return ("Uadapter" not in g) and (g not in ("proj_u1", "proj_u2"))
        k = "M1" if term == "U1" else "M2"
        return (mod == k and "Radapter" not in g) or g == ("proj_u1" if term == "U1" else "proj_u2")
    dl = DataLoader(ds, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0), num_workers=8)
    grads = {pn: {} for pn in PTS}
    for bi, (views, bidx, xp, pidx) in enumerate(dl):
        if bi == (1 if a.small else a.n_batches):
            break
        for pn, lam in PTS.items():
            for club in (True, False):
                torch.manual_seed(100 + bi)
                T.U1_SHAPE_SIM = torch.zeros(1, device=a.device); T.MINED_P = (xp.to(a.device), (pidx >= 0).to(a.device)); T.MINED_IDX = (bidx, pidx, None)
                tt = PG.terms(m, views, Cm.mix(lam), a.device, club=club)
                for k, term in ((0, "R"), (1, "U1"), (2, "U2")):
                    if (term == "R" and not club) or lam[k] == 0:
                        continue
                    for g, ps in G.items():
                        f = PG.flat(torch.autograd.grad(tt[k] * lam[k], ps, allow_unused=True, retain_graph=True), ps).cpu() / (1 if a.small else a.n_batches)
                        kk = (term, club, g); grads[pn][kk] = f if kk not in grads[pn] else grads[pn][kk] + f
                T.U1_SHAPE_SIM = None; T.MINED_P = None; T.MINED_IDX = None
                del tt
    res["gradients"] = {}
    for pn in PTS:
        rows = {}
        for g, ps in G.items():
            z = torch.zeros(sum(p.numel() for p in ps), dtype=torch.float64)
            get = lambda t, c: (grads[pn].get((t, c, g), z) if permitted(t, g) else z)        # noqa: E731
            gR, gU1, gU2 = get("R", True), get("U1", False), get("U2", False)
            c1, c2 = get("U1", True) - gU1, get("U2", True) - gU2                       # beta * CLUB part, lambda-weighted
            ssl = gR + gU1 + gU2; ns = float(ssl.norm())
            rows[g] = dict(ssl_norm=ns, club1=float(c1.norm()), club2=float(c2.norm()),
                           gamma1=(float(c1.norm()) / ns if ns > 1e-12 else None), gamma2=(float(c2.norm()) / ns if ns > 1e-12 else None),
                           cos_c1_gU1=PG.cos(c1, gU1), cos_c2_gU2=PG.cos(c2, gU2), cos_c1_gR=PG.cos(c1, gR), cos_c2_gR=PG.cos(c2, gR))
        res["gradients"][pn] = rows
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"trifeature__{a.run}__{a.which}.json")
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(fp, "w"))
    print("->", fp, flush=True)


if __name__ == "__main__":
    main()
