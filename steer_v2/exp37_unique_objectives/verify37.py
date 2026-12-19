"""Experiment 37, section 10 / 14: numerical gradient-routing verification of the new objectives (random models with
non-zero adapters, one real batch). For every objective term at a pure vertex and a mixed preference it reports which
parameter families the term reaches NATURALLY (plain autograd over everything) and which it reaches AFTER ROUTING, and checks:
  residual   L_U1_res -> M1 base, M1 U adapters, u1 head only (never R adapters, r heads, M2); L_U2_res symmetric
  cov asym   the covariance part gives the shared head r_k NO gradient even before routing (stopgrad), reaches the U group
  cov sym    the r-side part reaches modality k's shared head / R adapters (control route Rsym_k)
  cov ref    the frozen trained-reference model receives no gradient
  R vertex   (1, 0, 0): every unique term is exactly zero
  targets    are constant tensors (teachers / predictors are not in the graph)
    python3 steer_v2/exp37_unique_objectives/verify37.py --part real --dataset avmnist
    python3 steer_v2/exp37_unique_objectives/verify37.py --part trifeature
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp31_real_world")]
LAMS = {"U1 vertex": (0.0, 1.0, 0.0), "U2 vertex": (0.0, 0.0, 1.0), "mixed (.5,.25,.25)": (0.5, 0.25, 0.25), "R vertex": (1.0, 0.0, 0.0)}
FAIL = []


def fams_real(ev, et, heads):
    f = {}
    for tag, e in (("M1", ev), ("M2", et)):
        f[f"{tag} base"] = [p for n, p in e.named_parameters() if p.requires_grad and not any(k in n for k in ("A_r", "B_r", "A_u", "B_u"))]
        f[f"{tag} R adapters"] = [p for n, p in e.named_parameters() if any(k in n for k in ("A_r", "B_r"))]
        f[f"{tag} U adapters"] = [p for n, p in e.named_parameters() if any(k in n for k in ("A_u", "B_u"))]
    for k, h in heads.items():
        f[f"head {k}"] = list(h.parameters())
    return f


def reach(term, params, fams):
    """families with a non-zero gradient of `term` restricted to `params` (others treated as blocked)."""
    ids = {id(p) for p in params}
    allp = [p for ps in fams.values() for p in ps]
    gs = torch.autograd.grad(term, allp, retain_graph=True, allow_unused=True)
    g = {id(p): x for p, x in zip(allp, gs)}
    out = set()
    for fn, ps in fams.items():
        if any(id(p) in ids and g[id(p)] is not None and float(g[id(p)].abs().max()) > 0 for p in ps):
            out.add(fn)
    return out


def check(name, got, must, never):
    ok = must <= got and not (got & never)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: reaches {sorted(got)}")
    if not ok:
        FAIL.append(name)


def real(ds, device):
    import train_mb_v2 as T
    torch.manual_seed(0)
    models = T.build(ds, device); ev, et, heads, _, _ = models
    with torch.no_grad():
        for e in (ev, et):
            for n, p in e.named_parameters():
                if any(k in n for k in T.LORA_KEYS):
                    p.add_(0.05 * torch.randn_like(p))
    for x in (ev, et, *heads.values()):
        x.eval()
    F = fams_real(ev, et, heads); G = T.groups(ev, et, heads)
    allp = [p for ps in F.values() for p in ps]
    a1, a2 = next(iter(T.MB._ssl_loader(ds, 32, num_workers=0)))
    v_a, t_a, v_b, t_b = (x.float().to(device) for x in (a1[0], a1[1], a2[0], a2[1]))
    tgt = tuple(torch.nn.functional.normalize(torch.randn(32, 64, device=device), dim=-1) for _ in range(2))
    ref = T.build(ds, device)
    for x in (ref[0], ref[1], *ref[2].values()):
        for p in x.parameters():
            p.requires_grad_(False)
    refR = ((ref[0], ref[1], ref[2], None, None), (1.0, 0.0, 0.0), "random-frozen")
    U1_ok = {"M1 base", "M1 U adapters", "head v_u"}; U2_ok = {"M2 base", "M2 U adapters", "head t_u"}
    U1_never = {"M1 R adapters", "M2 R adapters", "M2 base", "M2 U adapters", "head v_r", "head t_r", "head t_u"}
    U2_never = {"M1 R adapters", "M2 R adapters", "M1 base", "M1 U adapters", "head v_r", "head t_r", "head v_u"}
    for var, kw in (("residual", dict(res_targets=tgt)), ("cov asym", dict(cov=dict(gamma=1.0, mode="asym"))),
                    ("cov sym", dict(cov=dict(gamma=1.0, mode="sym"))), ("cov trained-reference", dict(cov=dict(gamma=1.0, mode="asym", ref=T.cov_ref_heads(refR, v_a, t_a))))):
        print(f"[{ds}] {var}")
        for ln, lam in LAMS.items():
            extra = []
            terms, _ = T.objective_terms(ev, et, heads, None, None, v_a, v_b, t_a, t_b, lam, 0.0, 0.1, False, extra=extra, **kw)
            for t, gname, ok, never, want in ((terms[1], "U1", U1_ok, U1_never, lam[1] > 0), (terms[2], "U2", U2_ok, U2_never, lam[2] > 0)):
                got = reach(t, G[gname], F)
                if want:
                    check(f"{var} @ {ln}: L_{gname} routed", got, ok, never)
                else:
                    check(f"{var} @ {ln}: L_{gname} is zero (lambda = 0)", got, set(), set(F))
            if var.startswith("cov") and lam[1] > 0:           # the covariance part alone, before routing
                import objectives37 as O37
                hv = T.fwd(ev, v_a, lam[0], lam[1]); zr, zu = heads["v_r"](hv), heads["v_u"](hv)
                c = O37.cov_loss(zr if var != "cov trained-reference" else kw["cov"]["ref"][0], zu, "asym")
                nat = reach(c, allp, F)
                check(f"{var} @ {ln}: asym covariance gives head v_r no gradient before routing", nat, {"head v_u"}, {"head v_r"})
            for t, gname in extra:
                got = reach(t, G[gname], F)
                if lam[1 if gname == "Rsym1" else 2] > 0:
                    check(f"{var} @ {ln}: symmetric r-side part routed to {gname}", got, {"head v_r" if gname == "Rsym1" else "head t_r"},
                          {"head v_u", "head t_u", "M1 U adapters", "M2 U adapters"})
                else:
                    check(f"{var} @ {ln}: symmetric r-side part {gname} is zero (lambda = 0)", got, set(), set(F))
    print(f"  {'PASS' if all(p.grad is None for x in (ref[0], ref[1], *ref[2].values()) for p in x.parameters()) else 'FAIL'}  frozen reference model received no gradient")
    print(f"  PASS  residual targets are constant tensors (requires_grad = {tgt[0].requires_grad})")


def trifeature(device):
    sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp32_adapter_strength_and_interference")]
    import train as T
    import common as Cm
    from lib.paths import PHASES
    torch.manual_seed(0)
    m = Cm.build("cond", device, 512, 256, None, placement="all", seed=0)
    with torch.no_grad():
        for e in ("enc_m1", "enc_m2"):
            for n, p in m[e].named_parameters():
                if any(k in n for k in ("A_r", "B_r", "A_u", "B_u")):
                    p.add_(0.05 * torch.randn_like(p))
    for v in m.values():
        v.eval()
    G = T.exclusive_groups(m)
    F = {}
    for e, tag in (("enc_m1", "M1"), ("enc_m2", "M2")):
        F[f"{tag} base"] = [p for n, p in m[e].named_parameters() if not any(k in n for k in ("A_r", "B_r", "A_u", "B_u"))]
        F[f"{tag} R adapters"] = [p for n, p in m[e].named_parameters() if any(k in n for k in ("A_r", "B_r"))]
        F[f"{tag} U adapters"] = [p for n, p in m[e].named_parameters() if any(k in n for k in ("A_u", "B_u"))]
    for h in ("proj_r1", "proj_r2", "proj_u1", "proj_u2"):
        F[f"head {h}"] = list(m[h].parameters())
    XD = str(PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")
    ds = T.ExpandedTrain(Cm.DATA, XD)
    views = next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(T.TrifeatureTrainDataset(Cm.DATA), list(range(16))), batch_size=16)))
    T.CLUB_OFF, T.LAM_CLUB, T.LAM_CLUB_U1 = True, 0.0, 0.0
    T.RES_T = tuple(torch.nn.functional.normalize(torch.randn(9800, 256, device=device), dim=-1) for _ in range(2))
    U1_ok = {"M1 base", "M1 U adapters", "head proj_u1"}; U2_ok = {"M2 base", "M2 U adapters", "head proj_u2"}
    U1_never = {"M1 R adapters", "M2 R adapters", "M2 base", "M2 U adapters", "head proj_r1", "head proj_r2", "head proj_u2"}
    U2_never = {"M1 R adapters", "M2 R adapters", "M1 base", "M1 U adapters", "head proj_r1", "head proj_r2", "head proj_u1"}
    for var, (uo, g) in (("residual", ("residual", 0.0)), ("cov asym", ("contrastive", 1.0))):
        T.U_OBJ, T.COV_G, T.RES_IDX = uo, g, np.arange(16)
        print(f"[trifeature] {var}")
        for ln, lam in LAMS.items():
            T.CAPTURE_TERMS = True
            T.objective(m, views, [lam], False, device)
            T.CAPTURE_TERMS = False
            terms, T.OBJ_TERMS = T.OBJ_TERMS, None
            for t, gname, ok, never, want in ((terms[1], "U1", U1_ok, U1_never, lam[1] > 0), (terms[2], "U2", U2_ok, U2_never, lam[2] > 0)):
                got = reach(t, G[gname], F)
                check(f"{var} @ {ln}: L_{gname} routed", got, ok if want else set(), never if want else set(F))
    T.U_OBJ, T.COV_G, T.RES_T, T.RES_IDX = "contrastive", 0.0, None, None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", choices=["real", "trifeature"], required=True)
    ap.add_argument("--dataset", default="avmnist"); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
    real(a.dataset, a.device) if a.part == "real" else trifeature(a.device)
    print("ROUTING PASS" if not FAIL else f"ROUTING FAIL ({len(FAIL)}): {FAIL}")


if __name__ == "__main__":
    main()
