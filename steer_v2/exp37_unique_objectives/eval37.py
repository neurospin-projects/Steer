"""Experiment 37, sections 27-28, for ONE trained model (MultiBench or Trifeature):
  objectives  unweighted, on validation views with a fixed seed, at every grid preference (conditional) or at the pinned
              preference (specialist / matched): L_R, the unique contrastive L_U1 / L_U2 (common diagnostic), the residual
              loss to the TRUE residual targets L_res1 / L_res2 (common diagnostic), and L_cov1 / L_cov2 (asym, own r heads).
              Values of different formulations are never compared numerically, only their preference dependence.
  gradients   on 2 training batches, at R / U1 / U2 / centroid / the three heavy points: the routed gradient of each term
              the model was TRAINED with (R; U_k own unique objective; U_k covariance part if any) per parameter group
              (each LoRA layer's base W / R adapter / U adapter, other base, heads): norms, the share reaching base vs
              adapters vs heads, cos(U_k term, R term) on the shared base groups, and cos(aggregate over the 15-point grid,
              centroid gradient). Specialist-gradient alignment is not computed (Exp36: independently trained networks have
              no corresponding parameter directions); optimiser states are not saved, so no update is reconstructed.
    python3 steer_v2/exp37_unique_objectives/eval37.py --dataset avmnist --model V2_res --seed 42 --targets <prep dir> --out <dir>
    python3 steer_v2/exp37_unique_objectives/eval37.py --dataset trifeature --run exp37_cond_res_s42 --targets <prep dir> --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp31_real_world"), os.path.join(HERE, "..", "exp33_real_world_audit"),
                os.path.join(HERE, "..", "exp34_real_specialists"), os.path.join(HERE, "..", "exp36_critic_annealing")]
import objectives37 as O37                                      # noqa: E402

GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)]
PTS = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0), "C": (1 / 3, 1 / 3, 1 / 3),
       "R-heavy": (0.5, 0.25, 0.25), "U1-heavy": (0.25, 0.5, 0.25), "U2-heavy": (0.25, 0.25, 0.5)}


def kind_of(g):
    return "head" if g.startswith("head") or g.startswith("proj") else ("adapter" if "adapter" in g else "base")


def cos(x, y):
    nx, ny = float(x.norm()), float(y.norm())
    return None if nx < 1e-20 or ny < 1e-20 else float(x @ y / (nx * ny))


def flat(gs, ps):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(ps, gs)]).double().cpu()


# ------------------------------------------------------------------ MultiBench
def real(a):
    import train_mb_v2 as TR
    import common33 as C
    from gradients34 import load_v2, param_groups
    d = C.registry(a.dataset)[a.model][0].format(seed=a.seed)
    if not os.path.exists(os.path.join(d, "enc_v.pth")):
        print(f"[missing checkpoint] {d}"); return None
    meta = json.load(open(os.path.join(d, "train_meta.json"))); sv = meta["steer_v2"]; e37 = sv.get("exp37") or {}
    ev, et, heads, _, _ = load_v2(d, a.dataset, a.device)
    cond = sv.get("mode") == "cond"; pin = tuple(sv.get("fixed_lam") or (1 / 3,) * 3)
    z = np.load(os.path.join(a.targets, f"targets_{a.dataset}_true.npz"))
    RT = {sp: (torch.tensor(z[f"{sp}_v"], device=a.device), torch.tensor(z[f"{sp}_t"], device=a.device)) for sp in ("train", "valid")}
    own_res = e37.get("u_objective") == "residual"
    if own_res:
        zo = np.load(e37["res_targets"]) if os.path.exists(e37["res_targets"]) else z
        RTo = {sp: (torch.tensor(zo[f"{sp}_v"], device=a.device), torch.tensor(zo[f"{sp}_t"], device=a.device)) for sp in ("train", "valid")}
    gamma = float(e37.get("cov_gamma") or 0.0)
    # ---- objectives
    vl = TR.indexed(TR.ssl_val_loader(a.dataset, 128), shuffle=False)
    torch.manual_seed(12345); np.random.seed(12345)
    batches = []
    for i, ((a1, a2), idx) in enumerate(vl):
        if i == a.val_batches:
            break
        batches.append(([x.float().to(a.device) for x in (a1[0], a1[1], a2[0], a2[1])], idx.to(a.device)))
    obj = {}
    with torch.no_grad():
        for lam in (GRID + [PTS['C']] if cond else [pin]):
            acc = np.zeros(7)
            for (v_a, t_a, v_b, t_b), idx in batches:
                hv_a, hv_b = TR.fwd(ev, v_a, lam[0], lam[1]), TR.fwd(ev, v_b, lam[0], lam[1])
                ht_a, ht_b = TR.fwd(et, t_a, lam[0], lam[2]), TR.fwd(et, t_b, lam[0], lam[2])
                zvr, zvu, ztr, ztu = heads["v_r"](hv_a), heads["v_u"](hv_a), heads["t_r"](ht_a), heads["t_u"](ht_a)
                zvu_b, ztu_b = heads["v_u"](hv_b), heads["t_u"](ht_b)
                acc += np.array([float(TR.MB.infonce_cross(zvr, ztr, temperature=0.1)), float(TR.MB.nt_xent(zvu, zvu_b, temperature=0.1)),
                                 float(TR.MB.nt_xent(ztu, ztu_b, temperature=0.1)), float(O37.residual_loss(zvu, zvu_b, RT["valid"][0][idx])),
                                 float(O37.residual_loss(ztu, ztu_b, RT["valid"][1][idx])), float(O37.cov_loss(zvr, zvu)), float(O37.cov_loss(ztr, ztu))]) / len(batches)
            obj[str(tuple(round(x, 4) for x in lam))] = dict(zip(("L_R", "L_U1_con", "L_U2_con", "L_res1", "L_res2", "L_cov1", "L_cov2"), acc.tolist()))
    # ---- gradients
    G = param_groups(ev, et, heads); RG = TR.groups(ev, et, heads)
    allowed = {(fam, g): all(any(p is q for q in RG[fam]) for p in ps) for fam in ("R", "U1", "U2") for g, ps in G.items()}
    tl = TR.indexed(TR.MB._ssl_loader(a.dataset, 64, num_workers=0), shuffle=True)
    torch.manual_seed(0)
    tb = []
    for i, ((a1, a2), idx) in enumerate(tl):
        if i == 2:
            break
        tb.append(([x.float().to(a.device) for x in (a1[0], a1[1], a2[0], a2[1])], idx.to(a.device)))

    def terms(lam, b):
        (v_a, t_a, v_b, t_b), idx = b
        hv_a, hv_b = TR.fwd(ev, v_a, lam[0], lam[1]), TR.fwd(ev, v_b, lam[0], lam[1])
        ht_a, ht_b = TR.fwd(et, t_a, lam[0], lam[2]), TR.fwd(et, t_b, lam[0], lam[2])
        zvr, zvu, ztr, ztu = heads["v_r"](hv_a), heads["v_u"](hv_a), heads["t_r"](ht_a), heads["t_u"](ht_a)
        zvu_b, ztu_b = heads["v_u"](hv_b), heads["t_u"](ht_b)
        if own_res:
            u1 = O37.residual_loss(zvu, zvu_b, RTo["train"][0][idx]); u2 = O37.residual_loss(ztu, ztu_b, RTo["train"][1][idx])
        else:
            u1 = TR.MB.nt_xent(zvu, zvu_b, temperature=0.1); u2 = TR.MB.nt_xent(ztu, ztu_b, temperature=0.1)
        t = {"R": (lam[0] * TR.MB.infonce_cross(zvr, ztr, temperature=0.1), "R"), "U1": (lam[1] * u1, "U1"), "U2": (lam[2] * u2, "U2")}
        if gamma > 0:
            t["cov1"] = (lam[1] * gamma * O37.cov_loss(zvr, zvu), "U1"); t["cov2"] = (lam[2] * gamma * O37.cov_loss(ztr, ztu), "U2")
        return t

    def grads(lam):
        acc = {}
        for b in tb:
            T_ = terms(lam, b)
            for name, (v, fam) in T_.items():
                for g, ps in G.items():
                    if not allowed[(fam, g)]:
                        continue
                    f = flat(torch.autograd.grad(v, ps, retain_graph=True, allow_unused=True), ps) / len(tb)
                    acc[(name, g)] = f if (name, g) not in acc else acc[(name, g)] + f
        return acc
    gres = {}
    cache = {}
    for pn, lam in PTS.items():
        acc = cache.setdefault(pn, grads(lam))
        rows = {}
        for name in ("R", "U1", "U2", "cov1", "cov2"):
            gs = {g: acc[(name, g)] for g in G if (name, g) in acc}
            if not gs:
                continue
            tot = sum(float(v.norm()) ** 2 for v in gs.values())
            share = {kd: (sum(float(v.norm()) ** 2 for g, v in gs.items() if kind_of(g) == kd) / tot if tot > 0 else None) for kd in ("base", "adapter", "head")}
            rows[name] = dict(norm=tot ** 0.5, share=share, per_group={g: float(v.norm()) for g, v in gs.items()})
        conflict = {}
        for k in ("U1", "U2"):
            cs = [cos(acc[(k, g)], acc[("R", g)]) for g in G if kind_of(g) == "base" and (k, g) in acc and ("R", g) in acc]
            conflict[k] = float(np.median([c for c in cs if c is not None])) if any(c is not None for c in cs) else None
        gres[pn] = dict(terms=rows, cos_U_vs_R_on_base=conflict)
    if cond:                                          # aggregate of the final-schedule grid vs the centroid update
        aggs, cen = {}, cache["C"]
        for lam in GRID:
            acc = grads(lam)
            for k_, v in acc.items():
                aggs[k_] = v / len(GRID) if k_ not in aggs else aggs[k_] + v / len(GRID)
        tot_agg = {g: sum((aggs[(n, g)] for n in ("R", "U1", "U2", "cov1", "cov2") if (n, g) in aggs), torch.zeros(1, dtype=torch.float64)) for g in G}
        tot_cen = {g: sum((cen[(n, g)] for n in ("R", "U1", "U2", "cov1", "cov2") if (n, g) in cen), torch.zeros(1, dtype=torch.float64)) for g in G}
        cs = [cos(tot_agg[g], tot_cen[g]) for g in G if tot_agg[g].numel() > 1 and tot_cen[g].numel() > 1]
        gres["aggregate_vs_centroid_median_cos"] = float(np.median([c for c in cs if c is not None]))
    return dict(dataset=a.dataset, model=a.model, seed=a.seed, ckpt=d, cond=cond, pin=list(pin), exp37=e37, objectives=obj, gradients=gres)


# ------------------------------------------------------------------ Trifeature
def trif(a):
    import critic36 as C36
    P = C36.Trif(argparse.Namespace(device=a.device, run=a.run))
    T, PG = P.PG.T, P.PG
    cfg = P.cfg
    cond = cfg["arm"] == "cond"
    from common import PREFS
    pin = tuple(cfg.get("train_lam") or PREFS["C"])
    z = np.load(os.path.join(a.targets, "targets_trifeature_true.npz"))
    RT_true = tuple(torch.tensor(np.concatenate([z[f"train_{k}"], z[f"valid_{k}"]]), device=a.device) for k in ("v", "t"))
    own_res = cfg.get("u_objective") == "residual"
    RT_own = RT_true
    if own_res and cfg.get("res_targets") and os.path.exists(cfg["res_targets"]):
        zo = np.load(cfg["res_targets"]); RT_own = tuple(torch.tensor(np.concatenate([zo[f"train_{k}"], zo[f"valid_{k}"]]), device=a.device) for k in ("v", "t"))
    gamma = float(cfg.get("cov_gamma") or 0.0)
    T.CLUB_OFF, T.LAM_CLUB, T.LAM_CLUB_U1 = True, 0.0, 0.0
    from train import EvalViews
    from pareto_ssl.datasets import N_TRAIN
    val = EvalViews(cfg["data"] if os.path.exists(cfg.get("data", "")) else P.PG.C.DATA, N_TRAIN, N_TRAIN + 200)
    obj = {}
    with torch.no_grad():
        for lam in (GRID + [PTS['C']] if cond else [pin]):
            out = {}
            for setting, (uo, rt, g) in {"con": ("contrastive", None, 1e-12), "res": ("residual", RT_true, 0.0)}.items():
                T.U_OBJ, T.RES_T, T.COV_G = uo, rt, g
                torch.manual_seed(0); acc, n = {}, 0
                for bi, views in enumerate(torch.utils.data.DataLoader(val, batch_size=100, shuffle=False, num_workers=4)):
                    T.RES_IDX = np.arange(9600 + bi * 100, 9600 + bi * 100 + len(views[0][0]))
                    _, p = T.objective(P.m, views, [lam], False, a.device, comps=True)
                    for k_, v in p.items():
                        acc[k_] = acc.get(k_, 0.0) + v
                    n += 1
                acc = {k_: v / n for k_, v in acc.items()}
                if setting == "con":
                    out.update(L_R=acc["L_R"], L_U1_con=acc["L_U1"] - 1e-12 * acc.get("L_cov1", 0), L_U2_con=acc["L_U2"] - 1e-12 * acc.get("L_cov2", 0),
                               L_cov1=acc.get("L_cov1"), L_cov2=acc.get("L_cov2"))
                else:
                    out.update(L_res1=acc["L_U1"], L_res2=acc["L_U2"])
            obj[str(tuple(round(x, 4) for x in lam))] = out
    T.U_OBJ, T.RES_T, T.COV_G, T.RES_IDX = "contrastive", None, 0.0, None
    # gradients with the model's own training objective (mined unified U1 for contrastive models)
    gres = {}
    b = P.batch()
    views, bidx, xp, pidx = P.mined
    for pn, lam in PTS.items():
        T.U_OBJ, T.RES_T, T.RES_IDX, T.COV_G = ("residual" if own_res else "contrastive"), (RT_own if own_res else None), bidx.numpy(), gamma
        T.U1_SHAPE_SIM = torch.zeros(1, device=a.device); T.MINED_P = (xp.to(a.device), (pidx >= 0).to(a.device)); T.MINED_IDX = (bidx, pidx, None)
        tt = PG.terms(P.m, views, P.PG.C.mix(lam), a.device, club=False)
        T.U1_SHAPE_SIM = None; T.MINED_P = None; T.MINED_IDX = None
        rows, accs = {}, {}
        for name, k, fam in (("R", 0, "R"), ("U1", 1, "U1"), ("U2", 2, "U2")):
            if lam[k] == 0:
                continue
            gs = {}
            for g, ps in P.G.items():
                mod = g.split(":")[0]
                ok = (fam == "R" and "Uadapter" not in g and g not in ("proj_u1", "proj_u2")) or \
                     (fam != "R" and ((mod == ("M1" if fam == "U1" else "M2") and "Radapter" not in g) or g == ("proj_u1" if fam == "U1" else "proj_u2")))
                if ok:
                    gs[g] = flat(torch.autograd.grad(lam[k] * tt[k], ps, retain_graph=True, allow_unused=True), ps)
            accs[name] = gs
            tot = sum(float(v.norm()) ** 2 for v in gs.values())
            rows[name] = dict(norm=tot ** 0.5, share={kd: sum(float(v.norm()) ** 2 for g, v in gs.items() if kind_of(g) == kd) / tot if tot > 0 else None
                                                      for kd in ("base", "adapter", "head")})
        conflict = {}
        for k in ("U1", "U2"):
            if k in accs and "R" in accs:
                cs = [cos(accs[k][g], accs["R"][g]) for g in accs[k] if kind_of(g) == "base" and g in accs["R"]]
                conflict[k] = float(np.median([c for c in cs if c is not None])) if any(c is not None for c in cs) else None
        gres[pn] = dict(terms=rows, cos_U_vs_R_on_base=conflict)
        del tt
    T.U_OBJ, T.RES_T, T.COV_G, T.RES_IDX = "contrastive", None, 0.0, None
    return dict(dataset="trifeature", model=a.run, run=a.run, cond=cond, pin=list(pin),
                exp37=dict(u_objective=cfg.get("u_objective"), cov_gamma=gamma, cov_ref=cfg.get("cov_ref"), lam_club=cfg.get("lam_club")),
                objectives=obj, gradients=gres)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--model"); ap.add_argument("--seed", type=int); ap.add_argument("--run")
    ap.add_argument("--targets", required=True, help="prep37 output dir (targets_<dataset>_true.npz)"); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--val-batches", type=int, default=8)
    a = ap.parse_args()
    r = trif(a) if a.dataset == "trifeature" else real(a)
    if r is None:
        return
    os.makedirs(a.out, exist_ok=True)
    tag = a.run if a.dataset == "trifeature" else f"{a.dataset}__{a.model}__s{a.seed}"
    json.dump(r, open(os.path.join(a.out, f"{tag}.json"), "w"))
    print("->", os.path.join(a.out, f"{tag}.json"), flush=True)


if __name__ == "__main__":
    main()
