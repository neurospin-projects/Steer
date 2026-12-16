"""Experiment 31B (inference only): do L_R and the unique objectives interact in the SHARED BASE BACKBONES of STEER V2.0?

Exclusive routing removes cross-objective ADAPTER gradients, but the base of M1 still receives L_R and L_U1, and the base of
M2 receives L_R and L_U2. For each checkpoint (STEER V2.0 = D; the unrestricted counterpart A2; the plain preference-
independent P_C) and each available training stage (best / cwes / final -- no other epochs were saved), on 4 fixed training
batches of 32 (9,600 mined pairs, training augmentation, fixed seeds), at the preference sets R / U1 / U2 vertices,
centroid, (0.5, 0.25, 0.25), (0.25, 0.5, 0.25), (0.25, 0.25, 0.5) and the 15-preference training set of the last step:
  gradients of the lambda-weighted objective terms, with the unique objectives split into their contrastive part and their
  CLUB part:  L_R,  L_U1 contrastive,  L_U1 CLUB,  L_U2 contrastive,  L_U2 CLUB
  w.r.t. the BASE parameters of every adapted layer (conv1..conv5, final linear) of each encoder, the R / U adapter families
  of each encoder, and the four heads.
Reported per group: per-term gradient norm, cos(L_R, L_U contrastive), cos(L_R, L_U total), share of each term in the summed
gradient norm. AdamW optimiser states were not saved, so actual AdamW updates cannot be reconstructed; gradient norms are
reported as gradients, never as updates.

    python3 steer_v2/exp31b_gradient_interaction/gradient_interaction.py --run exp27_cond_d9600unifullexcl_s42 --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference")]
import train as T                                   # noqa: E402
import common as C                                  # noqa: E402
from lib.paths import PHASES                        # noqa: E402

LORA = ("A_r", "B_r", "A_u", "B_u")
TERMS = ("L_R", "L_U1_con", "L_U1_club", "L_U2_con", "L_U2_club")


def groups(m):
    G = {}
    for e, tag in (("enc_m1", "M1"), ("enc_m2", "M2")):
        enc = m[e]
        for j, mod in enumerate(getattr(enc, "features", [])):
            ps = [p for n, p in mod.named_parameters() if not any(k in n for k in LORA)]
            if ps and any(p.dim() == 4 for p in ps):
                G[f"{tag} base conv@{j}"] = ps
        cl = enc.classifier
        G[f"{tag} base final"] = [p for n, p in cl.named_parameters() if not any(k in n for k in LORA)]
        for fam, ks in (("R", ("A_r", "B_r")), ("U", ("A_u", "B_u"))):
            ps = [p for n, p in enc.named_parameters() if any(k in n for k in ks)]
            if ps:
                G[f"{tag} {fam} adapters"] = ps
    for h in ("proj_r1", "proj_u1", "proj_r2", "proj_u2"):
        G[f"head {h[5:]}"] = list(m[h].parameters())
    return G


def term_values(m, views, lam, device):
    """the five lambda-weighted terms of objective() at one preference (same forward, CLUB recomputed on the same heads)."""
    T.CAPTURE_TERMS = True
    T.objective(m, views, [lam], False, device)
    T.CAPTURE_TERMS = False
    tR, tU1, tU2 = T.OBJ_TERMS; T.OBJ_TERMS = None
    (a, b), (c, d) = C.mix(lam)
    h1 = C.head(m["enc_m1"], C.trunk(m["enc_m1"], views[0][0].to(device)), a, b)
    h2 = C.head(m["enc_m2"], C.trunk(m["enc_m2"], views[1][0].to(device)), c, d)
    cl1 = lam[1] * T.LAM_CLUB_U1 * torch.clamp(m["club_1"](m["proj_u1"](h1), m["proj_r1"](h1).detach()), min=0.0)
    cl2 = lam[2] * T.LAM_CLUB * torch.clamp(m["club_2"](m["proj_u2"](h2), m["proj_r2"](h2).detach()), min=0.0)
    return {"L_R": tR, "L_U1_con": tU1 - cl1, "L_U1_club": cl1, "L_U2_con": tU2 - cl2, "L_U2_club": cl2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--which", nargs="+", default=["best", "cwes", "final"])
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--n-batches", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{a.run}.json")
    res = json.load(open(fp)) if os.path.exists(fp) else {}
    ck = os.path.join(str(PHASES["exp29"].parent / "checkpoints"), a.run)
    XD = str(PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")
    total = 200 * 18
    P = {"R vertex": [C.PREFS["R"]], "U1 vertex": [C.PREFS["U1"]], "U2 vertex": [C.PREFS["U2"]], "centroid": [C.PREFS["C"]],
         "R-heavy": [(0.5, 0.25, 0.25)], "U1-heavy": [(0.25, 0.5, 0.25)], "U2-heavy": [(0.25, 0.25, 0.5)],
         "training set (last step)": C.schedule_prefs("palora", T.GRID, total - 1, total)}
    for w in a.which:
        if w in res:
            continue
        try:
            m, cfg = C.load(ck, w, a.device)
        except FileNotFoundError:
            continue
        for v in m.values():
            v.train()
        seed = cfg["seed"]
        mp = np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{seed}.npz"))["full"]
        ds = T.MinedExpanded(C.DATA, XD, mp)
        T.U1_MODE, T.NN_ALPHA, T.U1_FORM = "mined_full", float(cfg.get("nn_weight", 1.0)), cfg.get("u1_form")
        G = groups(m)
        out = {}
        if cfg["arm"] in ("off", "fixed"):
            P_run = {"training preference": [tuple(cfg["train_lam"])]}
        else:
            P_run = P
        for pname, prefs in P_run.items():
            acc = {g: {t: None for t in TERMS} for g in G}
            dl = DataLoader(ds, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0), num_workers=8)
            for bi, (views, bidx, xp, pidx) in enumerate(dl):
                if bi == a.n_batches:
                    break
                for lam in prefs:
                    torch.manual_seed(100 + bi)
                    T.U1_SHAPE_SIM = torch.zeros(1, device=a.device); T.MINED_P = (xp.to(a.device), (pidx >= 0).to(a.device)); T.MINED_IDX = (bidx, pidx, None)
                    tv = term_values(m, views, lam, a.device)
                    for g, ps in G.items():
                        for t in TERMS:
                            if not tv[t].requires_grad:
                                continue
                            gr = torch.autograd.grad(tv[t] / len(prefs), ps, allow_unused=True, retain_graph=True)
                            f = torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1) for p, x in zip(ps, gr)]).double().cpu()
                            acc[g][t] = f if acc[g][t] is None else acc[g][t] + f
                    T.U1_SHAPE_SIM = None; T.MINED_P = None; T.MINED_IDX = None
                    del tv
            rows = {}
            for g in G:
                v = {t: (acc[g][t] if acc[g][t] is not None else None) for t in TERMS}
                nrm = {t: (float(x.norm()) if x is not None else 0.0) for t, x in v.items()}
                tot = sum(nrm.values()) or 1e-30
                def cos(x, y):
                    if x is None or y is None or x.norm() == 0 or y.norm() == 0:
                        return None
                    return float(x @ y / (x.norm() * y.norm()))
                one = g.startswith("M1") or g in ("head r1", "head u1")      # modality of the group decides its unique objective
                uc = "L_U1_con" if one else "L_U2_con"
                uk = "L_U1_club" if uc == "L_U1_con" else "L_U2_club"
                utot = None if v[uc] is None else (v[uc] + (v[uk] if v[uk] is not None else 0))
                rows[g] = dict(norms=nrm, share={t: nrm[t] / tot for t in TERMS}, cos_R_Ucon=cos(v["L_R"], v[uc]), cos_R_Utotal=cos(v["L_R"], utot),
                               cos_Ucon_club=cos(v[uc], v[uk]))
            out[pname] = rows
        res[w] = dict(arm=cfg["arm"], prefs=list(P_run), rows=out)
        json.dump(res, open(fp, "w"), indent=1)
        print(a.run, w, "done", flush=True)
    print("->", fp)


if __name__ == "__main__":
    main()
