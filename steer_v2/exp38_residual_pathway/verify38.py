"""Experiment 38, section 21: pre-launch tests of the end-to-end residual pathway (random model, non-zero adapters, real
Trifeature batch). Prints PASS / FAIL per test and RESIDUAL PATHWAY PASS at the end.
  1 shapes          h 512, r 256, P: 256 -> 512, e 512, u 256 on both modalities
  2 alpha = 0       the objective equals the model without the pathway exactly
  3 stop-gradient   L_Uk (unrouted) gives the shared head r_k and P_k NO gradient, but reaches base / U adapters / u_k head
  4 routing         exclusive routing at U1, U2, centroid, mixed and R vertices: L_U1 -> M1 base, M1 U adapters, u1 head only;
                    L_U2 symmetric; L_R never reaches u heads, U adapters or predictors; U terms are zero at the R vertex
  5 predictor-only  pred_step changes only P_1 / P_2
  6 encoder-only    the routed encoder step + AdamW leaves P_1 / P_2 unchanged and writes no gradient into them
  7 reload          saving and reloading the model (incl. predictors) reproduces e and u exactly
  8 schedules       alpha(t) of immediate / delayed / progressive / noresid at prespecified fractions
    python3 steer_v2/exp38_residual_pathway/verify38.py
"""
import copy
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference")]
import train as T                                              # noqa: E402
import common as Cm                                            # noqa: E402

FAIL = []


def ok(name, cond, info=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name} {info}")
    if not cond:
        FAIL.append(name)


def fams(m):
    F = {}
    for e, tag in (("enc_m1", "M1"), ("enc_m2", "M2")):
        F[f"{tag} base"] = [p for n, p in m[e].named_parameters() if not any(k in n for k in ("A_r", "B_r", "A_u", "B_u"))]
        F[f"{tag} R adapters"] = [p for n, p in m[e].named_parameters() if any(k in n for k in ("A_r", "B_r"))]
        F[f"{tag} U adapters"] = [p for n, p in m[e].named_parameters() if any(k in n for k in ("A_u", "B_u"))]
    for h in ("proj_r1", "proj_r2", "proj_u1", "proj_u2", "pred_1", "pred_2"):
        F[h] = list(m[h].parameters())
    return F


def reach(term, params, F):
    ids = {id(p) for p in params}
    allp = [p for ps in F.values() for p in ps]
    gs = dict(zip(map(id, allp), torch.autograd.grad(term, allp, retain_graph=True, allow_unused=True)))
    return {fn for fn, ps in F.items() if any(id(p) in ids and gs[id(p)] is not None and float(gs[id(p)].abs().max()) > 0 for p in ps)}


def main(device="cuda"):
    torch.manual_seed(0)
    m = Cm.build("cond", device, 512, 256, None, placement="all", seed=0)
    with torch.no_grad():
        for e in ("enc_m1", "enc_m2"):
            for n, p in m[e].named_parameters():
                if any(k in n for k in ("A_r", "B_r", "A_u", "B_u")):
                    p.add_(0.05 * torch.randn_like(p))
    for k in (1, 2):
        m[f"pred_{k}"] = torch.nn.Linear(256, 512).to(device)
    for v in m.values():
        v.eval()
    views = next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(T.TrifeatureTrainDataset(Cm.DATA), list(range(16))), batch_size=16)))
    T.CLUB_OFF, T.LAM_CLUB, T.LAM_CLUB_U1, T.U1_SHAPE_SIM = True, 0.0, 0.0, None
    F = fams(m); G = T.exclusive_groups(m)
    # 1 shapes
    f1 = Cm.trunk(m["enc_m1"], views[0][0].to(device)); h = Cm.head(m["enc_m1"], f1, 1 / 3, 1 / 3); r = m["proj_r1"](h); s = m["pred_1"](r)
    T.RESID_ON, T.RESID_ALPHA = True, 1.0
    e = T.resid(m, h, r, 1); u = m["proj_u1"](e)
    ok("1 shapes", tuple(h.shape[1:]) == (512,) and tuple(r.shape[1:]) == (256,) and tuple(s.shape[1:]) == (512,) and tuple(e.shape[1:]) == (512,) and tuple(u.shape[1:]) == (256,),
       f"h {tuple(h.shape)} r {tuple(r.shape)} P(r) {tuple(s.shape)} e {tuple(e.shape)} u {tuple(u.shape)}")
    # 2 alpha = 0 equivalence
    lam = (0.25, 0.5, 0.25)
    T.RESID_ON, T.RESID_ALPHA = True, 0.0
    torch.manual_seed(1); l0, _ = T.objective(m, views, [lam], False, device)
    T.RESID_ON = False
    torch.manual_seed(1); l1, _ = T.objective(m, views, [lam], False, device)
    ok("2 alpha = 0 equals the model without the pathway", float((l0 - l1).abs()) == 0.0, f"|diff| = {float((l0 - l1).abs()):.1e}")
    # 3 + 4 stop-gradient and routing
    T.RESID_ON, T.RESID_ALPHA = True, 1.0
    U1_ok = {"M1 base", "M1 U adapters", "proj_u1"}; U2_ok = {"M2 base", "M2 U adapters", "proj_u2"}
    for ln, lam in {"U1": (0, 1, 0), "U2": (0, 0, 1), "C": (1 / 3, 1 / 3, 1 / 3), "mixed": (0.5, 0.25, 0.25), "R": (1, 0, 0)}.items():
        T.CAPTURE_TERMS = True; T.objective(m, views, [lam], False, device); T.CAPTURE_TERMS = False
        terms, T.OBJ_TERMS = T.OBJ_TERMS, None
        allp = [p for ps in F.values() for p in ps]
        for k, t, good in ((1, terms[1], U1_ok), (2, terms[2], U2_ok)):
            nat = reach(t, allp, F); rout = reach(t, G[f"U{k}"], F)
            if lam[k] > 0:
                ok(f"3 stop-gradient @ {ln}: L_U{k} gives r head / predictor no gradient", not (nat & {f"proj_r{k}", f"pred_{k}", "pred_1", "pred_2"}), f"natural reach {sorted(nat)}")
                ok(f"4 routing @ {ln}: L_U{k}", rout == good, f"routed {sorted(rout)}")
            else:
                ok(f"4 routing @ {ln}: L_U{k} zero at lambda_U{k} = 0", not rout, f"routed {sorted(rout)}")
        if lam[0] > 0:
            rr = reach(terms[0], G["R"], F)
            ok(f"4 routing @ {ln}: L_R", not (rr & {"proj_u1", "proj_u2", "M1 U adapters", "M2 U adapters", "pred_1", "pred_2"}), f"routed {sorted(rr)}")
    # 5 predictor-only step
    for v in m.values():
        v.train()
    snap = {k: [p.detach().clone() for p in v.parameters()] for k, v in m.items()}
    opt_p = torch.optim.Adam(list(m["pred_1"].parameters()) + list(m["pred_2"].parameters()), lr=1e-3)
    T.pred_step(m, opt_p, views, T.GRID if hasattr(T, "GRID") else [(1 / 3,) * 3], device)
    ch = {k: max(float((p - q).abs().max()) for p, q in zip(v.parameters(), snap[k])) for k, v in m.items()}
    ok("5 predictor-only step changes only P_1 / P_2", all(ch[k] == 0 for k in ch if not k.startswith("pred")) and ch["pred_1"] > 0 and ch["pred_2"] > 0,
       f"max change: {({k: f'{v:.1e}' for k, v in ch.items()})}")
    # 6 encoder-only step
    snap = {k: [p.detach().clone() for p in m[k].parameters()] for k in ("pred_1", "pred_2")}
    for v in m.values():
        for p in v.parameters():
            p.grad = None
    enc = [p for k in ("enc_m1", "enc_m2", "proj_r1", "proj_r2", "proj_u1", "proj_u2") for p in m[k].parameters()]
    opt = torch.optim.AdamW(enc, lr=3e-4)
    T.exclusive_step(m, views, [(1 / 3,) * 3, (0, 1, 0), (0.5, 0.25, 0.25)], False, device, G, 1 / 3)
    gnone = all(p.grad is None for k in ("pred_1", "pred_2") for p in m[k].parameters())
    opt.step()
    ok("6 encoder step leaves the predictors unchanged (no gradient written)", gnone and all(float((p - q).abs().max()) == 0 for k in snap for p, q in zip(m[k].parameters(), snap[k])))
    # 7 reload
    for v in m.values():
        v.eval()
    with torch.no_grad():
        f1 = Cm.trunk(m["enc_m1"], views[0][0].to(device)); h = Cm.head(m["enc_m1"], f1, 0.25, 0.5); e0 = T.resid(m, h, m["proj_r1"](h), 1); u0 = m["proj_u1"](e0)
    with tempfile.TemporaryDirectory() as d:
        for k, v in m.items():
            torch.save(v.state_dict(), os.path.join(d, f"{k}.pth"))
        m2 = Cm.build("cond", device, 512, 256, None, placement="all", seed=1)
        for k in (1, 2):
            m2[f"pred_{k}"] = torch.nn.Linear(256, 512).to(device)
        for k, v in m2.items():
            v.load_state_dict(torch.load(os.path.join(d, f"{k}.pth"), map_location=device)); v.eval()
        with torch.no_grad():
            f1 = Cm.trunk(m2["enc_m1"], views[0][0].to(device)); h = Cm.head(m2["enc_m1"], f1, 0.25, 0.5); e1 = T.resid(m2, h, m2["proj_r1"](h), 1); u1 = m2["proj_u1"](e1)
    ok("7 checkpoint reload reproduces e and u", float((e0 - e1).abs().max()) == 0 and float((u0 - u1).abs().max()) == 0)
    # 8 schedules
    exp = {"immediate": [1, 1, 1, 1, 1, 1], "delayed": [0, 0, 1, 1, 1, 1], "progressive": [0, 0, 0.25, 1, 1, 1], "noresid": [0] * 6}
    ts = [0.0, 0.1, 0.15, 0.3, 0.5, 1.0]
    for kd, want in exp.items():
        got = [T.alpha_schedule(kd, t) for t in ts]
        ok(f"8 schedule {kd}", all(abs(g - w) < 1e-9 for g, w in zip(got, want)), f"alpha at {ts} = {got}")
    T.RESID_ON, T.RESID_ALPHA = False, 0.0
    print("RESIDUAL PATHWAY PASS" if not FAIL else f"RESIDUAL PATHWAY FAIL ({len(FAIL)}): {FAIL}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cuda")
