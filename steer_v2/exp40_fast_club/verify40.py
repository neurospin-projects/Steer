"""Experiment 40 sections 5, 7 and 10 (and 41 section 6): numerical equivalence, routing checks and step timing of the optimised
Trifeature step (fast40) against the legacy STEER V2 step (train.exclusive_step + train.critic_step), on a real mined batch.

  equivalence  legacy  vs  S (fast40, every flag off)  vs  B batch  vs  C group  vs  D batch+group  vs  E D + fastclub:
               encoder outputs, head outputs, raw losses, CLUB estimates, critic learning loss, routed gradients per parameter
               group (max abs / max relative error, min cosine), the AdamW update and the parameters after one step
               (identical copies of model, optimiser and critic states), for NoCLUB and CLUB (beta 0.25), at the 15 annealed
               preferences of t = 0.5, at pure vertices and at a mixed preference.
  routing      CLUB reach per route / weighting (base / nobase, pref / global) at R, U1, U2, mixed; the r head never reached;
               critic step writes no encoder gradient; cap ratio == c on the accumulated U-adapter gradient.
  exp41        cross-modal residual: alpha = 0 == no pathway; L_Uk (natural, before routing) never reaches the other encoder
               or the predictors; predictor step changes only the predictors.
  timing       median seconds per optimiser step (5 after 2 warm-up), peak memory, autograd.grad calls, for NoCLUB, CLUB,
               CLUB progressive + cap 0.5, CLUB 5 critic steps, under legacy / S / B / C / D / E.
Checkpoint states: --ckpt <run dir> --which <final | epNNN> loads trained weights (incl. critics when saved); default = init.
    cd steer_v2/exp40_fast_club && python3 verify40.py [--ckpt ... --which ...] [--no-timing] --out <json>
"""
import argparse
import copy
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp11_adapter_placement")]
import train as T                                                 # noqa: E402
import common as Cm                                               # noqa: E402
import fast40 as F40                                              # noqa: E402

FAIL, OUT = [], {}
XD_DEFAULT = os.path.join(HERE, "..", "..", "icml_outputs", "exp14_datascale", "dataset", "trifeature_v2_A_C_train_extra7200")


def ok(name, cond, info=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name} {info}", flush=True)
    OUT.setdefault("checks", []).append(dict(name=name, ok=bool(cond), info=str(info)))
    if not cond:
        FAIL.append(name)


def cfg_of(beta, **kw):
    c = dict(batch=False, group=False, fastclub=False, club=beta > 0, beta=beta, beta_max=beta, cap=0.0, club_weight="pref", club_route="base",
             club_ramp="const", critic_warmup=True, critic_steps=1, club_alpha=1.0, xres=False, xres_alpha=0.0)
    c.update(kw)
    return c


def setup_globals(beta, batch, device):
    T.U1_MODE, T.U1_FORM, T.NN_ALPHA = "mined_full", "unified", 1.0
    T.LAM_CLUB = T.LAM_CLUB_U1 = beta; T.CLUB_OFF = beta == 0
    views, bidx, xpart, pidx = batch[:4]
    T.U1_SHAPE_SIM = torch.zeros(1, device=device)
    T.MINED_P = (xpart.to(device), (pidx >= 0).to(device)) + ((batch[4].to(device),) if len(batch) > 4 else ())
    T.MINED_IDX = (bidx, pidx, None)
    return views


def grads(m):
    return {n: p.grad.detach().clone() for k, v in m.items() for n_, p in v.named_parameters() for n in [f"{k}.{n_}"] if p.grad is not None}


def zero(m):
    for v in m.values():
        for p in v.parameters():
            p.grad = None


def compare(ga, gb):
    ks = sorted(set(ga) | set(gb))
    miss = [k for k in ks if (k in ga) != (k in gb)]
    common = [k for k in ks if k in ga and k in gb]
    ab = max((float((ga[k] - gb[k]).abs().max()) for k in common), default=0.0)
    rel = max((float((ga[k] - gb[k]).norm() / (ga[k].norm() + 1e-12)) for k in common if float(ga[k].norm()) > 0), default=0.0)
    cos = min((float((ga[k] * gb[k]).sum() / (ga[k].norm() * gb[k].norm() + 1e-20)) for k in common if float(ga[k].norm()) > 0), default=1.0)
    num = sum(float(((ga[k] - gb[k]) ** 2).sum()) for k in common); den = sum(float((ga[k] ** 2).sum()) for k in common)
    worst = max(common, key=lambda k: float((ga[k] - gb[k]).norm() / (ga[k].norm() + 1e-12)) if float(ga[k].norm()) > 0 else 0.0) if common else None
    return dict(n=len(common), missing=len(miss), max_abs=ab, max_rel=rel, min_cos=cos, global_rel=(num / max(den, 1e-30)) ** 0.5,
                worst=worst, worst_norm=float(ga[worst].norm()) if worst else None)


def legacy_step(m, views, prefs, G, device):
    """train.py's exp29 step: critic_step (unless CLUB off) + exclusive_step (scale 1 / P). Returns (loss, critic loss)."""
    cl = None                     # critic NOT stepped here: encoder gradients are compared under the same critic
    zero(m)
    loss = T.exclusive_step(m, views, prefs, False, device, T.exclusive_groups(m), 1.0 / len(prefs))
    return float(loss), cl


def fast_grads(m, views, prefs, cfg, device, counter=None):
    G = F40.groups(T, m); zero(m); cbuf = {}
    per = F40.terms(T, m, views, prefs, cfg, device)
    F40.backward(G, per, cfg["group"], cbuf, counter)

    class _O:
        state = {}
    st = F40.apply_club(G, cbuf, cfg, _O()) if cbuf else {}
    return per, st


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default=None); ap.add_argument("--which", default="final")
    ap.add_argument("--extra-train", default=XD_DEFAULT); ap.add_argument("--out", default=None); ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--only-equiv", action="store_true"); ap.add_argument("--sections", default="equiv,routing,exp41,timing"); ap.add_argument("--no-tf32", action="store_true"); ap.add_argument("--deterministic", action="store_true"); ap.add_argument("--impl", default=None, help="timing: comma list of implementations")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=42); a = ap.parse_args(); dev = a.device
    if a.no_tf32:                                                  # exact fp32 everywhere (isolates float reassociation from TF32)
        torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    if a.deterministic:                                            # fixed cuDNN algorithms (no Winograd / FFT / atomics differences)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    OUT["tf32"] = bool(torch.backends.cudnn.allow_tf32)
    torch.manual_seed(0)
    if a.ckpt:
        m, _ = Cm.load(a.ckpt, a.which, dev)
    else:
        m = Cm.build("cond", dev, 512, 256, None, placement="all", seed=0)
        with torch.no_grad():                                      # non-zero adapters so preference terms differ
            for e in ("enc_m1", "enc_m2"):
                for n, p in m[e].named_parameters():
                    if any(k in n for k in ("A_r", "B_r", "A_u", "B_u")):
                        p.add_(0.02 * torch.randn_like(p))
    for v in m.values():
        v.train()
    part = np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]
    T.XRES_ON = True                                               # dataset returns the partner's M2 view too (used by the exp41 checks)
    ds = T.MinedExpanded(Cm.DATA, a.extra_train, part)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True, num_workers=8, generator=torch.Generator().manual_seed(1))))
    T.XRES_ON = False
    grid = [tuple(map(float, p)) for p in Cm.GRID] if hasattr(Cm, "GRID") else [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)]
    prefs15 = Cm.schedule_prefs("palora", grid, 500, 1000)
    sets = {"15 annealed (t=0.5)": prefs15, "vertices": [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)], "mixed": [(0.5, 0.25, 0.25)]}
    OUT["setup"] = dict(ckpt=a.ckpt, which=a.which, n_prefs=len(prefs15))
    # ------------------------------------------------------------------ equivalence --------------------------------------------
    SEC = set(a.sections.split(","))
    for beta in ((0.0, 0.25) if "equiv" in SEC else ()):
        views = setup_globals(beta, batch, dev)
        Gl = T.exclusive_groups(m)
        for sname, prefs in sets.items():
            m0 = copy.deepcopy(m)
            zero(m0); legacy_step(m0, views, prefs, Gl, dev); g_leg = grads(m0)
            res = {}
            if not a.no_tf32:                              # noise floor: the legacy step itself, TF32 vs exact fp32
                torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
                mz = copy.deepcopy(m); zero(mz); legacy_step(mz, views, prefs, Gl, dev); g32 = grads(mz); del mz
                torch.backends.cudnn.allow_tf32 = True; torch.backends.cuda.matmul.allow_tf32 = True
                res["legacy_tf32_vs_fp32"] = compare(g32, g_leg)
            for tag, kw in {"S": {}, "B": dict(batch=True), "Bf": dict(batch="factored", group=True), "C": dict(group=True),
                            "D": dict(batch=True, group=True), "E": dict(batch=True, group=True, fastclub=True)}.items():
                m1 = copy.deepcopy(m)
                per, _ = fast_grads(m1, views, prefs, cfg_of(beta, **kw), dev)
                res[tag] = compare(g_leg, grads(m1))
            OUT.setdefault("grad_equivalence", {})[f"beta{beta}|{sname}"] = res
            floor = res.get("legacy_tf32_vs_fp32", {}).get("global_rel", 0.0)
            var = {t: r for t, r in res.items() if t != "legacy_tf32_vs_fp32"}
            ok(f"gradients beta={beta} {sname}: every variant == legacy (TF32: global rel < 3 x legacy TF32 floor {floor:.1e}; fp32: grouping < 5e-4, batched < 5e-3)",
               all(r["missing"] == 0 and r["global_rel"] < (max(1e-4, 3 * floor) if floor > 0 else (5e-3 if t in ("B", "Bf", "D", "E") else 5e-4)) for t, r in var.items()),
               " ".join(f"{t}:glob {r['global_rel']:.1e} maxrel {r['max_rel']:.1e}({r['worst'].split('.')[0] if r['worst'] else ''})" for t, r in res.items()))
            del m0, m1; torch.cuda.empty_cache()
        if a.only_equiv:
            break
    # encoder / head outputs, CLUB estimate, critic loss
    views = setup_globals(0.25, batch, dev)
    if "routing" not in SEC and "equiv" not in SEC:
        pass
    else:
        _sections_equiv_routing(a, m, views, batch, prefs15, dev)
    if "exp41" in SEC:
        _section_exp41(a, m, batch, prefs15, dev)
    if "timing" in SEC and not a.no_timing:
        _section_timing(a, m, batch, prefs15, dev)
    OUT["pass"] = not FAIL
    print("FAST40 PASS" if not FAIL else f"FAST40 FAIL ({len(FAIL)}): {FAIL}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(OUT, open(a.out, "w"), indent=1)


def _sections_equiv_routing(a, m, views, batch, prefs15, dev):
    import gc
    with torch.no_grad():
        f1 = T.trunk(m["enc_m1"], views[0][0].to(dev))
        hs = F40.heads_all(T, m["enc_m1"], f1, prefs15, 1, False); hb = F40.heads_all(T, m["enc_m1"], f1, prefs15, 1, True)
        e_h = max(float((x - y).abs().max()) for x, y in zip(hs, hb))
        e_z = max(float((m["proj_u1"](x) - m["proj_u1"](y)).abs().max()) for x, y in zip(hs, hb))
        u, r = m["proj_u1"](hs[0]), m["proj_r1"](hs[0])
        e_c = abs(float(m["club_1"](u, r)) - float(F40.club_estimate(m["club_1"], u, r, True)))
        U, R_ = m["proj_u1"](torch.cat(hs)), m["proj_r1"](torch.cat(hs))
        lc, lf = float(m["club_1"].learning_loss(U, R_)), float(F40.club_learning_loss(m["club_1"], U, R_, True))
    OUT["outputs"] = dict(enc_max_abs=e_h, head_max_abs=e_z, club_est_abs=e_c, critic_loss_legacy=lc, critic_loss_fast=lf)
    ok("encoder / head outputs batched == sequential", e_h < (1e-5 if a.no_tf32 else 1e-3) and e_z < (1e-5 if a.no_tf32 else 1e-3), f"enc {e_h:.1e} head {e_z:.1e}")
    ok("CLUB estimate and critic learning loss: fastclub == original", e_c < 1e-3 and abs(lc - lf) < 1e-3 * max(1, abs(lc)), f"est {e_c:.1e} critic {lc:.5f} vs {lf:.5f}")
    # one full optimiser step (critic + encoder + AdamW): parameters after the step
    Gl = T.exclusive_groups(m)
    mL = copy.deepcopy(m); oL = torch.optim.AdamW([p for k in mL if not k.startswith("club") for p in mL[k].parameters()], lr=3e-4, weight_decay=1e-4)
    ocL = torch.optim.Adam(list(mL["club_1"].parameters()) + list(mL["club_2"].parameters()), lr=3e-4)
    zero(mL); T.critic_step(mL, ocL, views, prefs15, dev); zero(mL); T.exclusive_step(mL, views, prefs15, False, dev, T.exclusive_groups(mL), 1 / 15); oL.step()
    mF = copy.deepcopy(m); oF = torch.optim.AdamW([p for k in mF if not k.startswith("club") for p in mF[k].parameters()], lr=3e-4, weight_decay=1e-4)
    ocF = torch.optim.Adam(list(mF["club_1"].parameters()) + list(mF["club_2"].parameters()), lr=3e-4)
    F40.train_step(T, mF, oF, ocF, views, prefs15, cfg_of(0.25, batch=True, group=True, fastclub=True), F40.groups(T, mF), dev)
    dP = {f"{k}.{n}": (p1.detach() - p0.detach()) for k in m for (n, p1), p0 in zip(mF[k].named_parameters(), m[k].parameters())}
    dL = {f"{k}.{n}": (p1.detach() - p0.detach()) for k in m for (n, p1), p0 in zip(mL[k].named_parameters(), m[k].parameters())}
    cu = compare(dL, dP); dmax = max(float((dL[k] - dP[k]).abs().max()) for k in dL)
    flip = sum(int(((dL[k] * dP[k]) < 0).sum()) for k in dL) / sum(dL[k].numel() for k in dL)
    cu.update(param_max_abs_diff=dmax, lr=3e-4, sign_flip_frac=flip); OUT["one_step_update"] = cu
    ok("one optimiser step (critic + routed encoder + AdamW): parameters E == legacy within 2 lr", dmax <= 2 * 3e-4,
       f"max |dp| diff {dmax:.1e} (lr 3e-4), update cos min {cu['min_cos']:.4f}, sign flips {flip:.1e}")
    # ------------------------------------------------------------------ routing ------------------------------------------------
    F = F40.groups(T, m)
    fam = {k: F[k] for k in ("base1", "base2", "U1ad", "U2ad", "U1head", "U2head")}
    fam["R1head"], fam["R2head"] = list(m["proj_r1"].parameters()), list(m["proj_r2"].parameters())
    for route in ("base", "nobase"):
        for weight in ("pref", "global"):
            for lam in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.), (0.5, 0.25, 0.25)):
                m1 = copy.deepcopy(m); Fm = F40.groups(T, m1); zero(m1); cb = {}
                per = F40.terms(T, m1, views, [lam], cfg_of(0.25, club_route=route, club_weight=weight, batch=True), dev)
                only_c = [{g: t for g, t in d.items() if g.startswith("C")} for d in per]
                F40.backward(Fm, only_c, True, cb)
                famm = {k: Fm[k] for k in ("base1", "base2", "U1ad", "U2ad", "U1head", "U2head")}
                famm["R1head"], famm["R2head"] = list(m1["proj_r1"].parameters()), list(m1["proj_r2"].parameters())
                got = {f for f, ps in famm.items() if any(id(p) in cb and float(cb[id(p)].abs().max()) > 0 for p in ps)}
                want = set()
                for k in (1, 2):
                    if (lam[k] if weight == "pref" else 1.0) > 0:
                        want |= {f"U{k}head"} | ({f"U{k}ad"} if lam[k] > 0 else set()) | ({f"base{k}"} if route == "base" else set())
                ok(f"CLUB routing route={route} weight={weight} lam={lam}", got == want, f"reached {sorted(got)}")
                del m1, per, only_c, cb
    for c in (0.1, 0.5):
        m1 = copy.deepcopy(m); Fm = F40.groups(T, m1); zero(m1); cb = {}
        per = F40.terms(T, m1, views, prefs15, cfg_of(0.25, batch=True, cap=c, beta_max=100.0), dev)
        F40.backward(Fm, per, True, cb)

        class _O:
            state = {}
        st = F40.apply_club(Fm, cb, cfg_of(0.25, cap=c, beta_max=100.0), _O())
        ok(f"cap c={c}: accumulated U-adapter ratio == c", all(abs(st.get(f"ratio_ad_{k}", -1) - c) < 1e-4 for k in (1, 2)),
           f"ratios {[round(st.get(f'ratio_ad_{k}', -1), 5) for k in (1, 2)]} beta_eff {[round(st[f'beta_eff_{k}'], 5) for k in (1, 2)]}")
    import gc; gc.collect(); torch.cuda.empty_cache()
    m1 = copy.deepcopy(m); zero(m1)
    with torch.no_grad():
        hh = torch.cat(F40.heads_all(T, m1["enc_m1"], T.trunk(m1["enc_m1"], views[0][0].to(dev)), prefs15, 1, True))
        U_, R_ = m1["proj_u1"](hh), m1["proj_r1"](hh)
    # chunked fast critic vs legacy learning_loss: strict fp32, UNSATURATED critic (a saturated InfoNCE bound has ~0 gradient,
    # so relative errors are meaningless there), synthetic correlated pairs (640 rows), critic fitted 20 Adam steps
    tf = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    from pareto_ssl.factorcl import CLUBInfoNCECritic
    torch.manual_seed(0); cc_ = CLUBInfoNCECritic(256, 256, 512, 1, "relu").to(dev)
    xs = torch.randn(640, 256, device=dev); ys = 0.15 * xs + 0.99 * torch.randn(640, 256, device=dev)
    o_ = torch.optim.Adam(cc_.parameters(), 1e-3)
    for _ in range(20):
        o_.zero_grad(); cc_.learning_loss(xs, ys).backward(); o_.step()
    for q in cc_.parameters():
        q.grad = None
    ll = cc_.learning_loss(xs, ys); ll.backward(); gl = {n: q.grad.clone() for n, q in cc_.named_parameters()}
    for q in cc_.parameters():
        q.grad = None
    lf = F40.club_learning_backward(cc_, xs, ys, True, 128); gf = {n: q.grad.clone() for n, q in cc_.named_parameters()}
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf
    cc = compare(gl, gf); gch = None; OUT["critic_chunked"] = dict(cc, loss_legacy=float(ll), loss_fast=lf)
    ok("chunked fast critic == legacy learning_loss (fp32, unsaturated critic, 640 rows): value and gradients",
       abs(float(ll) - lf) < 1e-5 * max(1, abs(float(ll))) and cc["global_rel"] < 1e-4, f"loss {float(ll):.6f} vs {lf:.6f}, grad global rel {cc['global_rel']:.1e}")
    del m1, hh, U_, R_, gl, gf, cc_; gc.collect(); torch.cuda.empty_cache()


def _section_exp41(a, m, batch, prefs15, dev):
    T.XRES_ON = True
    views = setup_globals(0.0, batch, dev)
    mx = copy.deepcopy(m)
    mx["pred_21"], mx["pred_12"] = torch.nn.Linear(512, 512).to(dev), torch.nn.Linear(512, 512).to(dev)
    p0 = fast_grads(copy.deepcopy(mx), views, prefs15, cfg_of(0.0, batch=True, group=True, xres=True, xres_alpha=0.0), dev)
    mA, mB = copy.deepcopy(mx), copy.deepcopy(m)
    fast_grads(mA, views, prefs15, cfg_of(0.0, batch=True, group=True, xres=True, xres_alpha=0.0), dev); T.MINED_P = T.MINED_P[:2]
    fast_grads(mB, views, prefs15, cfg_of(0.0, batch=True, group=True), dev)
    cA = compare(grads(mB), {k: v for k, v in grads(mA).items() if not k.startswith("pred")})
    ok("exp41 alpha = 0 == no pathway", cA["max_abs"] == 0.0, f"max abs {cA['max_abs']:.1e}")
    views = setup_globals(0.0, batch, dev)
    m1 = copy.deepcopy(mx); zero(m1)
    per = F40.terms(T, m1, views, [(0.2, 0.4, 0.4)], cfg_of(0.0, batch=True, xres=True, xres_alpha=1.0), dev)
    allp = {k: list(m1[k].parameters()) for k in m1}
    for g, other in (("U1", ("enc_m2", "pred_21", "pred_12", "proj_r1", "proj_r2")), ("U2", ("enc_m1", "pred_21", "pred_12", "proj_r1", "proj_r2"))):
        flat = [p for k in allp for p in allp[k]]
        gs = torch.autograd.grad(per[0][g], flat, retain_graph=True, allow_unused=True)
        hit = {k for k in allp if any(x is not None and float(x.abs().max()) > 0 for p, x in zip(flat, gs) if any(p is q for q in allp[k]))}
        ok(f"exp41 natural L_{g} reach excludes the other encoder, predictors and r heads", not (hit & set(other)), f"reached {sorted(hit)}")
    m1 = copy.deepcopy(mx); snap = {k: [p.detach().clone() for p in m1[k].parameters()] for k in m1}
    op = torch.optim.Adam(list(m1["pred_21"].parameters()) + list(m1["pred_12"].parameters()), lr=1e-3)
    F40.pred_step(T, m1, op, views, prefs15, dev, True)
    ch = {k: max(float((p - q).abs().max()) for p, q in zip(m1[k].parameters(), snap[k])) for k in m1}
    ok("exp41 predictor step changes only the predictors", all(v == 0 for k, v in ch.items() if not k.startswith("pred")) and ch["pred_21"] > 0 and ch["pred_12"] > 0)
    T.XRES_ON = False


def _section_timing(a, m, batch, prefs15, dev):
    if True:
        views = setup_globals(0.25, batch, dev)
        arms = {"NoCLUB": (0.0, {}), "CLUB": (0.25, {}), "CLUB prog+cap0.5": (0.25, dict(cap=0.5, club_alpha=1.0)), "CLUB 5 critic steps": (0.25, dict(critic_steps=5))}
        impl = {"legacy": None, "S": {}, "C": dict(group=True), "D": dict(batch=True, group=True), "Df": dict(batch="factored", group=True),
                "E": dict(batch=True, group=True, fastclub=True), "E5": dict(batch=True, group=True, fastclub=True, pref_chunk=5),
                "F": dict(fastclub=True), "F5": dict(group=True, fastclub=True, pref_chunk=5)}
        if a.impl:
            impl = {k: v for k, v in impl.items() if k in a.impl.split(",")}
        for an, (beta, kw) in arms.items():
            for iname, ikw in impl.items():
                if iname == "legacy" and kw:
                    continue
                setup_globals(beta, batch, dev)
                mt = copy.deepcopy(m)
                ot = torch.optim.AdamW([p for k in mt if not k.startswith("club") for p in mt[k].parameters()], lr=1e-9)
                oc = torch.optim.Adam(list(mt["club_1"].parameters()) + list(mt["club_2"].parameters()), lr=1e-9)
                cfg = cfg_of(beta, **kw, **(ikw or {})); Gm = F40.groups(T, mt); cnt = [0]; Gl = T.exclusive_groups(mt)

                def one():
                    if iname == "legacy":
                        zero(mt)
                        if beta > 0:
                            T.critic_step(mt, oc, views, prefs15, dev)
                        T.exclusive_step(mt, views, prefs15, False, dev, Gl, 1 / 15); ot.step()
                    else:
                        F40.train_step(T, mt, ot, oc, views, prefs15, cfg, Gm, dev, cnt)
                torch.cuda.reset_peak_memory_stats(dev); ts = []
                for i in range(7):
                    torch.cuda.synchronize(); t0 = time.perf_counter(); one(); torch.cuda.synchronize()
                    if i >= 2:
                        ts.append(time.perf_counter() - t0)
                OUT.setdefault("timing", {})[f"{an}|{iname}"] = dict(s_per_step=statistics.median(ts), peak_gb=torch.cuda.max_memory_allocated(dev) / 2 ** 30,
                                                                     grad_calls=(cnt[0] / 7 if iname != "legacy" else 3 * 15))
                print(f"  timing {an:22s} {iname:6s} {statistics.median(ts):.3f} s/step  peak {torch.cuda.max_memory_allocated(dev) / 2 ** 30:.1f} GB", flush=True)
                del mt, ot, oc
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
