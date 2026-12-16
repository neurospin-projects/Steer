"""Experiment 32 Part B (gradients only, no optimiser step): inter-PREFERENCE gradient interference within each adapter family
of STEER V2.0 (Exp27 D), plus forward-interaction counterfactuals.

Branches and their (only) objective under exclusive routing:  R-M1 <- L_R,  R-M2 <- L_R,  U1-M1 <- L_U1,  U2-M2 <- L_U2.
For every branch and adapted layer (conv1..conv5, final linear), on 4 fixed training batches of 32 (identical batches,
augmentations and seeds across preferences), at the 15 grid preferences + centroid:
  A  g_unw(lam)  = d L_k / d theta_branch with the forward coefficients of lam and loss weight 1 (unweighted objective)
  B  g_w(lam)    = lam_k * g_unw(lam)                     (the actual preference-weighted objective)
  C  routed      = B for the corresponding branch: exclusive routing passes nothing else (by construction; verified exactly in Exp27)
  intrinsic      = g_unw(lam) / lam_k  (factors out the forward coefficient; defined only for lam_k > 0)
  INACTIVE preferences (lam_k = 0) give a zero gradient: excluded from every cosine statistic and reported separately.
Reported per branch x layer: norms (unweighted / weighted / intrinsic), cos to the own-vertex gradient, the pairwise
preference x preference cosine matrix, the fraction (and mean magnitude) of negative pairs, cos(own vertex, aggregated) and
the projection <g_agg, g_vertex> / ||g_vertex||^2 for the aggregate = mean over the last-step 15-preference training set of B,
and the per-batch spread of cos-to-vertex. CLUB: the unique objectives are split into contrastive and CLUB parts
(CLUB weight set to 0 for the contrastive part). Controls: heads (own objective) and base layers (cos to own vertex).
Forward interaction (Section 14), at the centroid and the three heavy mixtures, for each objective k with its own coefficient
held fixed: (A) own vertex, (B) all adapters active, (C) the non-corresponding adapter family of that modality disabled,
(D) the corresponding family disabled -- loss value, cos between the branch gradients of B and C, and linear full-label
accessibility of the factor from h (probe fit on the training split, held-out evaluation). No renormalisation.
Checkpoints: best / cwes / final (the only ones saved); optimiser states were not saved -- no update is reconstructed.

    python3 steer_v2/exp32_adapter_strength_and_interference/preference_gradients.py --run exp27_cond_d9600unifullexcl_s42 --out <dir>
"""
import argparse
import contextlib
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark"),
                os.path.join(HERE, "..", "exp31a_quality_audit")]
import train as T                                   # noqa: E402
import common as C                                  # noqa: E402
from lib.paths import PHASES                        # noqa: E402

LAYER_IDX = {"conv1": 0, "conv2": 3, "conv3": 6, "conv4": 8, "conv5": 10, "final": "final"}
BRANCH = {"R-M1": ("enc_m1", ("A_r", "B_r"), 0), "R-M2": ("enc_m2", ("A_r", "B_r"), 0), "U1-M1": ("enc_m1", ("A_u", "B_u"), 1), "U2-M2": ("enc_m2", ("A_u", "B_u"), 2)}
HEAD = {"R-M1": "proj_r1", "R-M2": "proj_r2", "U1-M1": "proj_u1", "U2-M2": "proj_u2"}
VERTEX = {0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)}
key = lambda l: "(" + ",".join(f"{x:.3f}" for x in l) + ")"   # noqa: E731


def layer_params(enc, layer, names):
    mod = enc.classifier if layer == "final" else enc.features[LAYER_IDX[layer]]
    return [getattr(mod, n) for n in names]


def base_params(enc, layer):
    mod = enc.classifier if layer == "final" else enc.features[LAYER_IDX[layer]]
    return [p for n, p in mod.named_parameters() if n.split(".")[-1] not in ("A_r", "B_r", "A_u", "B_u")]


@contextlib.contextmanager
def coefficients(c1, c2):
    """override the per-modality LoRA coefficients used by objective() (diagnostic counterfactuals)."""
    orig = T.mix
    T.mix = lambda lam: (c1, c2)
    try:
        yield
    finally:
        T.mix = orig


def terms(m, views, coef, device, club=True):
    """unweighted (L_R, L_U1, L_U2) at per-modality coefficients coef = ((wr1, wu1), (wr2, wu2))."""
    saved = (T.LAM_CLUB_U1, T.LAM_CLUB)
    if not club:
        T.LAM_CLUB_U1 = T.LAM_CLUB = 0.0
    try:
        with coefficients(*coef):
            T.CAPTURE_TERMS = True
            T.objective(m, views, [(1.0, 1.0, 1.0)], False, device)
            T.CAPTURE_TERMS = False
            out = T.OBJ_TERMS; T.OBJ_TERMS = None
    finally:
        T.LAM_CLUB_U1, T.LAM_CLUB = saved
    return out


def flat(gs, ps):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(ps, gs)]).double()


def cos(a, b):
    na, nb = float(a.norm()), float(b.norm())
    return None if na == 0 or nb == 0 else float(a @ b / (na * nb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--which", nargs="+", default=["best", "cwes", "final"])
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--n-batches", type=int, default=4)
    ap.add_argument("--ckpt-root", default=None); ap.add_argument("--no-forward", action="store_true")
    ap.add_argument("--n-train", type=int, default=None, help="smoke test only: subsample the probe splits of the forward-interaction part")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, f"{a.run}.json")
    res = json.load(open(fp)) if os.path.exists(fp) else {}
    ck = os.path.join(a.ckpt_root or str(PHASES["exp29"].parent / "checkpoints"), a.run)
    XD = str(PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")
    prefs = [tuple(p) for p in T.GRID] + [C.PREFS["C"]]
    total = 200 * 18
    train_set = [tuple(p) for p in C.schedule_prefs("palora", T.GRID, total - 1, total)]
    for w in a.which:
        if w in res:
            continue
        try:
            m, cfg = C.load(ck, w, a.device)
        except FileNotFoundError:
            continue
        for v in m.values():
            v.train()
        mp = np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{cfg['seed']}.npz"))["full"]
        ds = T.MinedExpanded(C.DATA, XD, mp)
        T.U1_MODE, T.NN_ALPHA, T.U1_FORM = "mined_full", float(cfg.get("nn_weight", 1.0)), cfg.get("u1_form")
        layers = list(LAYER_IDX)
        P = {b: {l: layer_params(m[e], l, ns) for l in layers} for b, (e, ns, _) in BRANCH.items()}
        Bp = {e: {l: base_params(m[e], l) for l in layers} for e in ("enc_m1", "enc_m2")}
        Hp = {b: list(m[HEAD[b]].parameters()) for b in BRANCH}
        G = {b: {l: {key(p): None for p in prefs} for l in layers} for b in BRANCH}          # unweighted, summed over batches
        Gc = {b: {l: {key(p): None for p in prefs} for l in layers} for b in ("U1-M1", "U2-M2")}   # contrastive-only part
        Gh = {b: {key(p): None for p in prefs} for b in BRANCH}
        Gb = {b: {l: {key(p): None for p in prefs} for l in layers} for b in BRANCH}        # base layer, own objective (control)
        cosb = {b: {l: [] for l in layers} for b in BRANCH}                                   # per-batch cos to own vertex
        Gtrain = {b: {l: None for l in layers} for b in BRANCH}
        dl = DataLoader(ds, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0), num_workers=8)
        def add(store, k_, v):
            store[k_] = v if store[k_] is None else store[k_] + v
        for bi, (views, bidx, xp, pidx) in enumerate(dl):
            if bi == a.n_batches:
                break
            per_batch = {b: {l: {} for l in layers} for b in BRANCH}
            for lam in prefs + [p for p in train_set if p not in prefs]:
                for club in (True, False):
                    torch.manual_seed(100 + bi)
                    T.U1_SHAPE_SIM = torch.zeros(1, device=a.device); T.MINED_P = (xp.to(a.device), (pidx >= 0).to(a.device)); T.MINED_IDX = (bidx, pidx, None)
                    tt = terms(m, views, C.mix(lam), a.device, club=club)
                    for b, (e, ns, k) in BRANCH.items():
                        if not club and b in ("R-M1", "R-M2"):
                            continue
                        t = tt[k]
                        ps_all = [p for l in layers for p in P[b][l]] + (Hp[b] + [p for l in layers for p in Bp[e][l]] if club else [])
                        gs = torch.autograd.grad(t, ps_all, allow_unused=True, retain_graph=True)
                        i = 0
                        for l in layers:
                            n = len(P[b][l]); f = flat(gs[i:i + n], P[b][l]); i += n
                            if club:
                                if lam in prefs:
                                    add(G[b][l], key(lam), f); per_batch[b][l][key(lam)] = f
                                if lam in train_set:
                                    wf = f * lam[k] / len(train_set)
                                    Gtrain[b][l] = wf if Gtrain[b][l] is None else Gtrain[b][l] + wf
                            elif lam in prefs:
                                add(Gc[b][l], key(lam), f)
                        if club and lam in prefs:
                            nh = len(Hp[b]); add(Gh[b], key(lam), flat(gs[i:i + nh], Hp[b])); i += nh
                            for l in layers:
                                n = len(Bp[e][l]); add(Gb[b][l], key(lam), flat(gs[i:i + n], Bp[e][l]).float()); i += n
                    T.U1_SHAPE_SIM = None; T.MINED_P = None; T.MINED_IDX = None
                    del tt
            for b, (e, ns, k) in BRANCH.items():
                v = key(VERTEX[k])
                for l in layers:
                    for p in prefs:
                        if p[k] > 0 and key(p) != v:
                            cosb[b][l].append(cos(per_batch[b][l][v], per_batch[b][l][key(p)]))
        out = {}
        for b, (e, ns, k) in BRANCH.items():
            v = key(VERTEX[k]); ob = {}
            for l in layers + ["all_layers"]:
                g = ({p: torch.cat([G[b][x][p] for x in layers]) for p in G[b][layers[0]]} if l == "all_layers" else G[b][l])
                act = [p for p in prefs if p[k] > 0]
                ks = [key(p) for p in act]
                mat = [[cos(g[x], g[y]) for y in ks] for x in ks]
                off = [mat[i][j] for i in range(len(ks)) for j in range(len(ks)) if i < j and mat[i][j] is not None]
                gt = torch.cat([Gtrain[b][x] for x in layers]) if l == "all_layers" else Gtrain[b][l]
                gv = g[v]
                row = dict(active=ks, inactive=[key(p) for p in prefs if p[k] == 0],
                           norm_unweighted={key(p): float(g[key(p)].norm()) for p in act},
                           norm_weighted={key(p): float(g[key(p)].norm()) * p[k] for p in act},
                           norm_intrinsic={key(p): float(g[key(p)].norm()) / p[k] for p in act},
                           cos_to_vertex={key(p): cos(g[key(p)], gv) for p in act if key(p) != v},
                           pairwise=mat, frac_negative_pairs=float(np.mean([x < 0 for x in off])) if off else None,
                           mean_negative=float(np.mean([x for x in off if x < 0])) if any(x < 0 for x in off) else None,
                           cos_vertex_aggregate=cos(gv, gt), projection_aggregate_on_vertex=float(gt @ gv / (gv @ gv)) if float(gv.norm()) > 0 else None)
                if l != "all_layers":
                    row["per_batch_cos_to_vertex"] = [x for x in cosb[b][l] if x is not None]
                    if b in Gc:
                        gc = Gc[b][l]
                        row["club"] = {key(p): dict(cos_contrastive_vs_total=cos(gc[key(p)], g[key(p)]),
                                                    club_norm=float((g[key(p)] - gc[key(p)]).norm()), contrastive_norm=float(gc[key(p)].norm())) for p in act}
                        row["cos_to_vertex_contrastive_only"] = {key(p): cos(gc[key(p)], gc[v]) for p in act if key(p) != v}
                    row["base_cos_to_vertex"] = {key(p): cos(Gb[b][l][key(p)].double(), Gb[b][l][v].double()) for p in prefs if key(p) != v}
                ob[l] = row
            ob["head"] = dict(cos_to_vertex={key(p): cos(Gh[b][key(p)], Gh[b][v]) for p in prefs if p[k] > 0 and key(p) != v})
            out[b] = ob
        res[w] = dict(prefs=[key(p) for p in prefs], train_set=[key(p) for p in train_set], branches=out)
        if not a.no_forward and w == "cwes":
            res[w]["forward_interaction"] = forward_interaction(m, ds, a.device, a.n_train)
        json.dump(res, open(fp, "w"), default=float)
        print(a.run, w, "done", flush=True)
    print("->", fp)


def forward_interaction(m, ds, device, n_sub=None):
    """Section 14 counterfactuals at the centroid and heavy mixtures; own coefficient fixed, no renormalisation."""
    import quality_audit as Q
    from probe_encoders import Imgs, probe, N_TRAIN, N_TEST
    recs = json.load(open(os.path.join(C.DATA, "metadata.json"))); held = json.load(open(os.path.join(C.DATA, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    if n_sub:
        split = {s: v[:n_sub] for s, v in split.items()}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in ("R", "U1", "U2")} for s, rr in split.items()}
    X = {s: tuple(torch.cat(list(DataLoader(Imgs(C.DATA, rr, k_), batch_size=250, num_workers=8))) for k_ in ("M1_path", "M2_path")) for s, rr in split.items()}
    views, bidx, xp, pidx = next(iter(DataLoader(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(1), num_workers=8)))
    out = {}
    mixes = {"C": C.PREFS["C"], "Rh": (0.5, 0.25, 0.25), "U1h": (0.25, 0.5, 0.25), "U2h": (0.25, 0.25, 0.5)}
    for obj, k, fac, rep in (("U2", 2, "U2", "m2_h"), ("U1", 1, "U1", "m1_h"), ("R", 0, "R", "m1_h")):
        b = {"U2": "U2-M2", "U1": "U1-M1", "R": "R-M1"}[obj]
        e, ns, _ = BRANCH[b]
        ps = [p for l in LAYER_IDX for p in layer_params(m[e], l, ns)]
        for mn, lam in mixes.items():
            (r1, u1), (r2, u2) = C.mix(lam)
            if obj == "U2":
                conds = {"all": ((r1, u1), (r2, u2)), "no_noncorr": ((r1, u1), (0.0, u2)), "no_own": ((r1, u1), (r2, 0.0))}
            elif obj == "U1":
                conds = {"all": ((r1, u1), (r2, u2)), "no_noncorr": ((0.0, u1), (r2, u2)), "no_own": ((r1, 0.0), (r2, u2))}
            else:
                conds = {"all": ((r1, u1), (r2, u2)), "no_noncorr": ((r1, 0.0), (r2, 0.0)), "no_own": ((0.0, u1), (0.0, u2))}
            row = {}
            gl = {}
            for cn, coef in conds.items():
                torch.manual_seed(7)
                T.U1_SHAPE_SIM = torch.zeros(1, device=device); T.MINED_P = (xp.to(device), (pidx >= 0).to(device)); T.MINED_IDX = (bidx, pidx, None)
                tt = terms(m, views, coef, device)
                gs = torch.autograd.grad(tt[k], ps, allow_unused=True)
                gl[cn] = flat(gs, ps); T.U1_SHAPE_SIM = None; T.MINED_P = None; T.MINED_IDX = None
                row[cn] = dict(loss=float(tt[k]))
                del tt
            # accessibility through quality_audit uses common.mix, so evaluate each condition by patching common.mix too
            for cn, coef in conds.items():
                orig = C.mix; C.mix = lambda lam, c=coef: c
                try:
                    Fe = Q.extract("D", m, X, (1.0, 1.0, 1.0), device)
                finally:
                    C.mix = orig
                tests = {s: (Fe[s][rep], lab[s][fac]) for s in ("test", "heldout")}
                r = probe(Fe["train"][rep], lab["train"][fac], Fe["val"][rep], lab["val"][fac], tests, k=0, n_cls=15 if fac == "R" else 10)
                row[cn].update(heldout=r["heldout"], test=r["test"])
            row["cos_grad_all_vs_no_noncorr"] = cos(gl["all"], gl["no_noncorr"])
            row["grad_norm"] = {cn: float(v.norm()) for cn, v in gl.items()}
            out[f"{obj}|{mn}"] = row
        Fe = Q.extract("D", m, X, VERTEX[k], device)
        tests = {s: (Fe[s][rep], lab[s][fac]) for s in ("test", "heldout")}
        r = probe(Fe["train"][rep], lab["train"][fac], Fe["val"][rep], lab["val"][fac], tests, k=0, n_cls=15 if fac == "R" else 10)
        out[f"{obj}|own_vertex"] = dict(heldout=r["heldout"], test=r["test"])
    return out


if __name__ == "__main__":
    main()
