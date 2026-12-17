"""Experiment 33, section 16 -- gradient-routing audit of the REAL-DATA STEER V2 trainer on its TRAINED checkpoints.

No optimiser step is ever taken. AdamW states were not saved, so historical UPDATES cannot be reconstructed; everything
below is a raw gradient on fixed real training batches (dropout off).

  1. optimiser coverage: the optimiser train_mb_v2 builds -- every trainable parameter in exactly one group, and the
     learning rate each parameter FAMILY actually received (base / R adapters / U adapters / heads), next to V1's
  2. reachability: per objective term (L_R, L_U1 contrastive, L_U1 CLUB, L_U2 contrastive, L_U2 CLUB), the gradient norm
     into every family WITHOUT routing, and what exclusive routing lets through (the permitted groups of train_mb_v2)
  3. exactness: train_mb_v2.step_accumulate(exclusive) == sum of each term restricted to its permitted group
  4. CLUB: the CLUB term must put no gradient on the shared (R) heads (r is detached); its R-adapter reach is reported
  5. same-objective gradients across the 15 preferences (own adapter family; weighted and unweighted): cos to the
     own-vertex gradient, cos of the preference-aggregated gradient to the vertex, norm distribution
    python3 steer_v2/exp33_real_world_audit/routing_audit.py --dataset mosei --model V2_exclusive --seed 42 --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp31_real_world")]
import common33 as C                                          # noqa: E402
import train_mb_v2 as TR                                      # noqa: E402
from encoder_diag import fit_club, head_feats, cache_views   # noqa: E402

FAM = ("v_base", "t_base", "v_R", "t_R", "v_U", "t_U", "head_v_r", "head_t_r", "head_v_u", "head_t_u")


def families(enc_v, enc_t, heads):
    f = lambda e, ks: [p for n, p in e.named_parameters() if p.requires_grad and any(k in n for k in ks)]   # noqa: E731
    b = lambda e: [p for n, p in e.named_parameters() if p.requires_grad and not any(k in n for k in TR.LORA_KEYS)]   # noqa: E731
    return {"v_base": b(enc_v), "t_base": b(enc_t), "v_R": f(enc_v, ("A_r", "B_r")), "t_R": f(enc_t, ("A_r", "B_r")),
            "v_U": f(enc_v, ("A_u", "B_u")), "t_U": f(enc_t, ("A_u", "B_u")), "head_v_r": list(heads["v_r"].parameters()),
            "head_t_r": list(heads["t_r"].parameters()), "head_v_u": list(heads["v_u"].parameters()), "head_t_u": list(heads["t_u"].parameters())}


def terms(models, views, lam, club):
    enc_v, enc_t, heads, cv, ct = models
    v_a, t_a, v_b, t_b = views
    w_r, w_u1, w_u2 = lam
    hv_a, hv_b = TR.fwd(enc_v, v_a, w_r, w_u1), TR.fwd(enc_v, v_b, w_r, w_u1)
    ht_a, ht_b = TR.fwd(enc_t, t_a, w_r, w_u2), TR.fwd(enc_t, t_b, w_r, w_u2)
    zvr, zvu, ztr, ztu = heads["v_r"](hv_a), heads["v_u"](hv_a), heads["t_r"](ht_a), heads["t_u"](ht_a)
    return {"L_R": w_r * TR.MB.infonce_cross(zvr, ztr, temperature=0.1),
            "L_U1_con": w_u1 * TR.MB.nt_xent(zvu, heads["v_u"](hv_b), temperature=0.1),
            "L_U1_club": w_u1 * club * torch.clamp(cv(zvu, zvr.detach()), min=0.0),
            "L_U2_con": w_u2 * TR.MB.nt_xent(ztu, heads["t_u"](ht_b), temperature=0.1),
            "L_U2_club": w_u2 * club * torch.clamp(ct(ztu, ztr.detach()), min=0.0)}


def flat(gs, ps):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(ps, gs)]).double()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--model", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--n-batches", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    tmpl, _, family, kind = C.registry(a.dataset)[a.model]
    assert family == "V2" and kind == "conditioned", "routing exists only in the conditioned STEER V2 arms"
    d = tmpl.format(seed=a.seed)
    meta = json.load(open(os.path.join(d, "train_meta.json")))
    routing = meta["steer_v2"]["routing"]; lc = float(meta["lam_club"])
    models = TR.build(a.dataset, a.device)
    enc_v, enc_t, heads, cv, ct = models
    for m, f in ((enc_v, "enc_v"), (enc_t, "enc_t")):
        m.load_state_dict(torch.load(os.path.join(d, f + ".pth"), map_location=a.device))
    for k, h in heads.items():
        h.load_state_dict(torch.load(os.path.join(d, f"proj_{k}.pth"), map_location=a.device))
    for m in (enc_v, enc_t, *heads.values()):
        m.eval()
    # CLUB critics were not saved: fit them on frozen features exactly as encoder_diag does (fixed seed)
    Mx = dict(enc_v=enc_v, enc_t=enc_t, heads=(heads["v_r"], heads["t_r"], heads["v_u"], heads["t_u"]), cond=True)
    tv = cache_views(TR.MB._ssl_loader(a.dataset, 128, num_workers=0), 8, seed=54321)
    cvf, ctf = fit_club(head_feats(Mx, tv, C.CENTROID, "full", a.device), a.device)
    cv.load_state_dict(cvf.state_dict()); ct.load_state_dict(ctf.state_dict())
    for p in list(cv.parameters()) + list(ct.parameters()):
        p.requires_grad_(False)
    models = (enc_v, enc_t, heads, cv, ct)
    Fm = families(enc_v, enc_t, heads)
    res = dict(dataset=a.dataset, model=a.model, seed=a.seed, routing=routing, lam_club=lc, ckpt=d)
    # ---- 1. optimiser coverage and learning rates (the optimiser train_mb_v2.main builds, reproduced from its source)
    enc_params = [p for e in (enc_v, enc_t) for p in e.parameters() if p.requires_grad]
    head_params = [p for h in heads.values() for p in h.parameters()]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": 3e-4}, {"params": head_params, "lr": 3e-4}], weight_decay=1e-4)
    pid = {}
    for gi, g in enumerate(opt.param_groups):
        for p in g["params"]:
            pid.setdefault(id(p), []).append((gi, g["lr"]))
    allp = [p for m in (enc_v, enc_t, *heads.values()) for p in m.parameters() if p.requires_grad]
    res["optimiser"] = dict(
        n_trainable=len(allp), n_in_exactly_one_group=sum(len(pid.get(id(p), [])) == 1 for p in allp),
        lr_by_family={f: sorted({lr for p in ps for _, lr in pid.get(id(p), [])}) for f, ps in Fm.items()},
        params_by_family={f: int(sum(p.numel() for p in ps)) for f, ps in Fm.items()},
        v1_reference="V1 approach 5 (paper arm): encoder base lr 3e-4; encoder R/U adapters lr x lora_lr_mult = 10 (vision) "
                     "and 10 x lora_lr_mult_t = 10 (text); heads lr 3e-4 (benchmark_multibench.py param_groups)")
    # ---- 2-4. reachability, exactness, CLUB
    G = TR.groups(enc_v, enc_t, heads)
    perm = {"L_R": "R", "L_U1_con": "U1", "L_U1_club": "U1", "L_U2_con": "U2", "L_U2_club": "U2"}
    res["permitted"] = {fam: {g: all(any(p is q for q in G[g]) for p in ps) for g in ("R", "U1", "U2")} for fam, ps in Fm.items()}
    loader = TR.MB._ssl_loader(a.dataset, a.batch, num_workers=0)
    torch.manual_seed(0)
    batches = []
    for i, (a1, a2) in enumerate(loader):
        if i == a.n_batches:
            break
        batches.append(tuple(x.float().to(a.device) for x in (a1[0], a1[1], a2[0], a2[1])))
    sets = {**{k: [v] for k, v in C.VERTICES.items()}, "centroid": [C.CENTROID], **{k: [v] for k, v in C.MIXED.items()}}
    reach, exact = {}, {}
    class A_: lam_club = lc; loss_weight = "pref"
    for nm, prefs in sets.items():
        acc = {t: {f: 0.0 for f in FAM} for t in perm}
        worst = 0.0
        for views in batches:
            for lam in prefs:
                T = terms(models, views, lam, lc)
                for t, val in T.items():
                    if not val.requires_grad:
                        continue
                    for f in FAM:
                        gs = torch.autograd.grad(val, Fm[f], retain_graph=True, allow_unused=True)
                        acc[t][f] += float(flat(gs, Fm[f]).norm()) / len(batches)
            # exactness of the routed accumulation against the per-term restriction
            for p in allp:
                p.grad = None
            TR.step_accumulate(models, views, prefs, G, A_, "exclusive")
            routed = {id(p): (p.grad.clone() if p.grad is not None else torch.zeros_like(p)) for p in allp}
            expv = {id(p): torch.zeros_like(p) for p in allp}
            for lam in prefs:
                tt, _ = TR.objective_terms(enc_v, enc_t, heads, cv, ct, views[0], views[2], views[1], views[3], lam, lc, 0.1, False)
                for t, g in zip(tt, ("R", "U1", "U2")):
                    gs = torch.autograd.grad(t / len(prefs), G[g], retain_graph=True, allow_unused=True)
                    for p, x in zip(G[g], gs):
                        if x is not None:
                            expv[id(p)] += x
            worst = max(worst, max(float((routed[k] - expv[k]).abs().max()) for k in expv))
            for p in allp:
                p.grad = None
        reach[nm] = acc; exact[nm] = worst
    res["reach_unrouted_grad_norm"] = reach; res["routed_minus_expected_maxabs"] = exact
    # r is detached inside CLUB, so the SHARED HEADS must receive exactly nothing from it. The R ADAPTERS do receive CLUB
    # (and L_U contrastive) gradient through the encoder whenever lambda_R > 0 -- that is the cross-objective adapter
    # gradient exclusive routing removes; it is reported in reach_unrouted_grad_norm and blocked per `permitted`.
    res["club_on_R_heads"] = {nm: max(reach[nm][t][f] for t in ("L_U1_club", "L_U2_club") for f in ("head_v_r", "head_t_r")) for nm in reach}
    # ---- 5. same-objective gradients across preferences, own adapter family
    own = {"L_R": ("v_R", "t_R"), "L_U1_con": ("v_U",), "L_U2_con": ("t_U",)}
    coef = {"L_R": 0, "L_U1_con": 1, "L_U2_con": 2}
    vert = {"L_R": C.VERTICES["R"], "L_U1_con": C.VERTICES["U1"], "L_U2_con": C.VERTICES["U2"]}
    S = {}
    for t, fams in own.items():
        ps = [p for f in fams for p in Fm[f]]
        g_at = {}
        for lam in C.GRID15 + [C.CENTROID]:
            if lam[coef[t]] == 0:
                continue                                  # inactive preference: excluded, not counted as zero
            g = None
            for views in batches:
                val = terms(models, views, lam, lc)[t]
                x = flat(torch.autograd.grad(val, ps, allow_unused=True), ps)
                g = x if g is None else g + x
            g_at[lam] = g / len(batches)                  # weighted (as trained)
        gv = g_at[vert[t]]
        cosf = lambda x, y: float(x @ y / (x.norm() * y.norm() + 1e-30))   # noqa: E731
        agg = sum(g_at[l] for l in C.GRID15 if l in g_at)
        S[t] = dict(points=[list(l) for l in g_at], cos_to_vertex=[cosf(g_at[l], gv) for l in g_at],
                    norm_weighted=[float(g_at[l].norm()) for l in g_at],
                    norm_unweighted=[float(g_at[l].norm() / l[coef[t]]) for l in g_at],
                    cos_aggregate_to_vertex=cosf(agg, gv))
    res["same_objective"] = S
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{a.dataset}__{a.model}__s{a.seed}.json")
    json.dump(res, open(fp, "w"), indent=1)
    print(f"{a.dataset} {a.model} s{a.seed}: params in exactly one group {res['optimiser']['n_in_exactly_one_group']}/{res['optimiser']['n_trainable']}; "
          f"lr by family {res['optimiser']['lr_by_family']}; routed-expected max {max(exact.values()):.1e}; "
          f"CLUB->R heads max {max(res['club_on_R_heads'].values()):.1e} -> {fp}", flush=True)


if __name__ == "__main__":
    main()
