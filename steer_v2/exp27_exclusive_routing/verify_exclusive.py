"""Exp27 part 5: empirical verification of the exclusive objective-specific adapter routing (no training).

Conditional B_all model (random init, every adapter perturbed to be non-zero), real training batches of 9,600-pair data, CPU.
For each preference set -- the R, U1, U2 vertices, the centroid, (0.5, 0.25, 0.25), and the 15 PaLoRA-annealed training
preferences at mid-training -- with identical parameters and inputs:
  joint      unrestricted STEER gradient of the joint objective (one graph over all preferences; the current implementation)
  seq        unrestricted gradient accumulated preference by preference (memory-efficient path)          -> must equal joint
  routed     exclusive routing (train.exclusive_step)                                                    -> per group:
             base M1 / base M2 / heads = joint; R adapters = d(L_R terms); U adapters of M1 = d(L_U1 terms); of M2 = d(L_U2 terms)
  zero       each objective's gradient on non-corresponding adapters must be exactly 0 in `routed` (checked as routed - expected)
  loss       objective value of the routed path = joint value (forward unchanged)
  weighting  routed R-adapter gradient = sum_p lambda_R(p) d L_R(p)/|P| (computed independently)
Also: norms and cosines of the adapter gradients before (unrestricted) vs after (routed) routing, and ONE AdamW step from a fresh
optimiser (train.py learning rates: base 3e-4, adapters x10) applied to joint vs routed gradients: parameter-update norms and
cosines per group (raw gradients vs actual updates).

    python3 steer_v2/exp27_exclusive_routing/verify_exclusive.py [--mined]
"""
import argparse
import copy
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference")]
import train as T                                          # noqa: E402
import common as C                                         # noqa: E402
from lib.paths import PHASES                               # noqa: E402

AD = ("A_r", "B_r", "A_u", "B_u")


def named_groups(m):
    g = {}
    for e, tag in (("enc_m1", "M1"), ("enc_m2", "M2")):
        for n, p in m[e].named_parameters():
            k = f"{tag} R adapters" if any(x in n for x in ("A_r", "B_r")) else f"{tag} U adapters" if any(x in n for x in ("A_u", "B_u")) else f"{tag} base"
            g.setdefault(k, []).append(p)
    for h in ("proj_r1", "proj_r2", "proj_u1", "proj_u2"):
        g[f"head {h[5:]}"] = list(m[h].parameters())
    return g


def flat(ps, grads):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(ps, grads)]).double()


UNI = False


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mined", action="store_true"); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--sets", nargs="*", default=None, help="subset of preference sets (by leading word: R U1 U2 centroid mixed 15)")
    ap.add_argument("--no-adamw", action="store_true")
    ap.add_argument("--unified", action="store_true", help="with --mined: the unified one-softmax U1 objective")
    ap.add_argument("--uniform", action="store_true", help="exp29 A1 / A3: uniform loss weights (L_R + L_U1 + L_U2) / 3")
    ap.add_argument("--club0", action="store_true", help="exp29 C1: CLUB removed")
    a = ap.parse_args()
    torch.manual_seed(0)
    m = C.build("cond", "cpu", placement="all", seed=42)
    with torch.no_grad():
        for k in m:
            for n, p in m[k].named_parameters():
                if any(x in n for x in AD):
                    p.add_(0.02 * torch.randn_like(p))
    for v in m.values():
        v.train()
    xd = str(PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")
    if a.mined:
        mp = np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", "mining9600_s42.npz"))["full"]
        ds = T.MinedExpanded(C.DATA, xd, mp)
        views, bidx, xp, pidx = next(iter(DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(0))))
        T.U1_MODE, T.NN_ALPHA = "mined_full", 1.0
    else:
        ds = T.ExpandedTrain(C.DATA, xd)
        views = next(iter(DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(0))))
        T.U1_MODE = "ntxent"
    T.U1_FORM = "unified" if a.unified else None
    global UNI
    UNI = a.uniform
    if a.club0:
        T.LAM_CLUB_U1 = T.LAM_CLUB = 0.0; T.CLUB_OFF = True
    def setup():
        if a.mined:
            T.U1_SHAPE_SIM = torch.zeros(1); T.MINED_P = (xp, (pidx >= 0))
            if a.unified:
                T.MINED_IDX = (bidx, pidx, None)
    def teardown():
        T.U1_SHAPE_SIM = None; T.MINED_P = None; T.MINED_IDX = None
    G = named_groups(m); allp = [p for ps in G.values() for p in ps]
    EG = T.exclusive_groups(m)
    total = 200 * 18
    psets = {"R vertex": [C.PREFS["R"]], "U1 vertex": [C.PREFS["U1"]], "U2 vertex": [C.PREFS["U2"]], "centroid": [C.PREFS["C"]],
             "mixed (0.5, 0.25, 0.25)": [(0.5, 0.25, 0.25)], "15 training preferences (mid-training)": C.schedule_prefs("palora", T.GRID, total // 2, total)}
    print(f"# Exp27 routing verification ({'with ' + ('unified one-softmax ' if a.unified else 'two-term ') + 'mining' if a.mined else 'without mining'}; batch {a.batch}; CPU)\n")
    for pname, prefs in psets.items():
        if a.sets and pname.split()[0] not in a.sets:
            continue
        n = len(prefs)
        # joint (current implementation)
        setup(); torch.manual_seed(1); lj, _ = T.objective(m, views, prefs, UNI, "cpu"); gj = torch.autograd.grad(lj, allp, allow_unused=True); teardown()
        # per-objective terms per preference (for expected routed gradients and the zero check)
        terms_g = {o: [torch.zeros_like(p) for p in allp] for o in ("R", "U1", "U2")}
        seq = [torch.zeros_like(p) for p in allp]
        for lam in prefs:
            setup(); torch.manual_seed(1); T.CAPTURE_TERMS = True
            l1, _ = T.objective(m, views, [lam], UNI, "cpu"); T.CAPTURE_TERMS = False
            ts, T.OBJ_TERMS = T.OBJ_TERMS, None
            for o, t in zip(("R", "U1", "U2"), ts):
                g = torch.autograd.grad(t / n, allp, allow_unused=True, retain_graph=True)
                for i, x in enumerate(g):
                    if x is not None:
                        terms_g[o][i] += x; seq[i] += x
            teardown()
        # routed (the training path)
        for p in allp:
            p.grad = None
        setup(); torch.manual_seed(1); lr_ = T.exclusive_step(m, views, prefs, UNI, "cpu", EG, 1.0 / n); teardown()
        gr = [p.grad for p in allp]
        ids = {id(p): k for k, ps in G.items() for p in ps}
        allowed = {o: {id(p) for p in EG[o]} for o in ("R", "U1", "U2")}
        exp_ = []
        for i, p in enumerate(allp):
            e = torch.zeros_like(p)
            for o in ("R", "U1", "U2"):
                if id(p) in allowed[o]:
                    e = e + terms_g[o][i]
            exp_.append(e)
        print(f"## {pname}  (|P| = {n}; objective joint {float(lj):.5f} vs routed path {float(lr_):.5f})")
        print("| group | ‖joint‖ | max|seq − joint| | ‖routed‖ | max|routed − expected| | routed vs joint (cos) | removed cross-objective share ‖joint − routed‖/‖joint‖ |")
        print("|---|---|---|---|---|---|---|")
        for k, ps in G.items():
            idx = [i for i, p in enumerate(allp) if ids[id(p)] == k]
            fj = flat([allp[i] for i in idx], [gj[i] for i in idx]); fs = flat([allp[i] for i in idx], [seq[i] for i in idx])
            fr = flat([allp[i] for i in idx], [gr[i] for i in idx]); fe = flat([allp[i] for i in idx], [exp_[i] for i in idx])
            cos = float(fr @ fj / (fr.norm() * fj.norm() + 1e-30)) if fj.norm() > 0 and fr.norm() > 0 else float("nan")
            print(f"| {k} | {float(fj.norm()):.3e} | {float((fs - fj).abs().max()):.1e} | {float(fr.norm()):.3e} | {float((fr - fe).abs().max()):.1e} | {cos:+.3f} | "
                  f"{float((fj - fr).norm() / (fj.norm() + 1e-30)):.3f} |")
        # cross-objective contamination per adapter group in the unrestricted gradient (what routing removes)
        def share(o, grp):
            idx = [i for i, p in enumerate(allp) if ids[id(p)] == grp]
            return float(flat([allp[i] for i in idx], [terms_g[o][i] for i in idx]).norm())
        print("cross-objective gradient on adapters in UNRESTRICTED STEER (norms): " + "; ".join(
            f"{grp}: " + ", ".join(f"L_{o} {share(o, grp):.2e}" for o in ("R", "U1", "U2")) for grp in ("M1 R adapters", "M1 U adapters", "M2 R adapters", "M2 U adapters")))
        print()
    if a.no_adamw:
        return
    # AdamW: raw gradients vs actual first-step updates (15-preference set)
    prefs = psets["15 training preferences (mid-training)"]; n = len(prefs)
    upd = {}
    for mode in ("joint", "routed"):
        mm = copy.deepcopy(m)
        for v in mm.values():
            v.train()
        ps_all = [p for k in ("enc_m1", "enc_m2", "proj_r1", "proj_r2", "proj_u1", "proj_u2") for p in mm[k].parameters()]
        named = [(nn_, p) for k in ("enc_m1", "enc_m2", "proj_r1", "proj_r2", "proj_u1", "proj_u2") for nn_, p in mm[k].named_parameters()]
        opt = torch.optim.AdamW([{"params": [p for nn_, p in named if not any(s in nn_ for s in AD)], "lr": 3e-4},
                                 {"params": [p for nn_, p in named if any(s in nn_ for s in AD)], "lr": 3e-4 * C.LORA_LR_MULT}], weight_decay=1e-4)
        before = [p.detach().clone() for p in ps_all]
        opt.zero_grad(); setup(); torch.manual_seed(1)
        if mode == "joint":
            l, _ = T.objective(mm, views, prefs, UNI, "cpu"); l.backward()
        else:
            T.exclusive_step(mm, views, prefs, UNI, "cpu", T.exclusive_groups(mm), 1.0 / n)
        teardown(); opt.step()
        Gm = named_groups(mm); idm = {id(p): k for k, ps in Gm.items() for p in ps}
        upd[mode] = {k: torch.cat([(p.detach() - b).reshape(-1) for p, b in zip(ps_all, before) if idm.get(id(p)) == k]).double() for k in Gm}
    print("## One AdamW step from a fresh optimiser (15 training preferences): parameter UPDATE (not gradient) per group")
    print("| group | ‖update‖ joint | ‖update‖ routed | cos(update joint, update routed) |"); print("|---|---|---|---|")
    for k in upd["joint"]:
        uj, ur = upd["joint"][k], upd["routed"][k]
        print(f"| {k} | {float(uj.norm()):.3e} | {float(ur.norm()):.3e} | {float(uj @ ur / (uj.norm() * ur.norm() + 1e-30)):+.3f} |")
    print("\nNote: with a fresh AdamW state the first update is ≈ lr · g / |g| per coordinate (bias-corrected moments), so update NORMS")
    print("barely depend on gradient magnitude; routing changes adapter update DIRECTIONS (cos < 1) and leaves base / head updates identical.")


if __name__ == "__main__":
    main()
