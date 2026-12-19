"""Experiment 36, Phase E (sections 22-23): annealing schedules and their gradient-level consequences on FROZEN checkpoints.

Schedules (the exact preference vectors supplied each step; 15 grid preferences per update, PrefCycle with M = 15):
  v1      anneal_simplex(grid, tau = step/(steps-1), q = 1, power)        (STEER V1; the Exp31-35 real-data trainer)
  palora  anneal_simplex(grid, t = (step+1)/steps, q = 1/5, power)        (synthetic STEER V2.0; exponent 5 t)
  none    the raw grid
Gradients: for a checkpoint taken at training fraction f (10 % / 50 % snapshots, final = 100 %), on 2 fixed training batches,
the routed (exclusive) gradient of the full STEER objective (lambda-weighted SSL + beta CLUB, critic = the run's own critic if
saved, else re-fitted on frozen features) at every preference; the aggregate update = mean over the 15 preferences the
schedule supplies at f. Per parameter group (each LoRA layer's W / R adapter / U adapter, other base, heads):
  cos(aggregate, centroid gradient), cos(aggregate, each vertex gradient), norms;
  per objective k: the aggregate of objective k's own routed gradient vs its vertex gradient and vs the Exp34 matched
  specialist k's own-objective gradient (same architecture -> corresponding parameters; different weights: direction only)
    python3 steer_v2/exp36_critic_annealing/anneal36.py --schedules-only --out <dir>
    python3 steer_v2/exp36_critic_annealing/anneal36.py --dataset avmnist --model "V2_exclusive_lc0.5@e010" --frac 0.1 --seed 42 --out <dir>
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp31_real_world"), os.path.join(HERE, "..", "exp33_real_world_audit"), os.path.join(HERE, "..", "exp34_real_specialists")]
import train_mb_v2 as TR                                       # noqa: E402
MB = TR.MB
RUNS = {"mosei_multitask": (127, 200), "avmnist": (429, 100), "trifeature_v2": (18, 200)}


def schedule(name, grid, step, total):
    if name == "v1":
        return MB.anneal_simplex(grid, min(1.0, step / max(1, total - 1)), 1.0, mode="power")
    if name == "palora":
        return MB.anneal_simplex(grid, min(1.0, (step + 1) / total), 1.0 / 5.0, mode="power")
    return list(grid)


def schedules_only(out):
    grid = MB.simplex_grid(5); res = {}
    for ds, (bpe, ep) in RUNS.items():
        total = bpe * ep; res[ds] = {}
        for nm in ("v1", "palora", "none"):
            rows = []
            for e in range(ep):
                P = np.array([p for s in range(e * bpe, (e + 1) * bpe, max(1, bpe // 8)) for p in schedule(nm, grid, s, total)])
                mx = P.max(1); sq = P ** 2
                rows.append(dict(epoch=e + 1, vertex=float((mx >= 0.999).mean()), near_vertex_09=float((mx >= 0.9).mean()), near_vertex_075=float((mx >= 0.75).mean()),
                                 centroidlike=float((mx <= 0.4).mean()), mean_max_coord=float(mx.mean()), mean_lambda_sq=sq.mean(0).round(4).tolist(),
                                 u1_vertex_share=float(sq[P[:, 1] >= 0.999, 1].sum() / max(sq[:, 1].sum(), 1e-12))))
            res[ds][nm] = rows
            print(f"{ds:15s} {nm:6s} mean max coordinate: start {rows[0]['mean_max_coord']:.3f} mid {rows[len(rows)//2]['mean_max_coord']:.3f} end {rows[-1]['mean_max_coord']:.3f} | "
                  f"near-vertex(0.9): {rows[0]['near_vertex_09']:.2f} -> {rows[-1]['near_vertex_09']:.2f} | U1-vertex share of U1 signal {rows[-1]['u1_vertex_share']:.3f}")
    os.makedirs(out, exist_ok=True); json.dump(res, open(os.path.join(out, "annealing_schedules.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedules-only", action="store_true"); ap.add_argument("--dataset"); ap.add_argument("--model"); ap.add_argument("--seed", type=int)
    ap.add_argument("--frac", type=float, default=1.0, help="training fraction of the checkpoint (0.1 / 0.5 / 1.0)")
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--n-batches", type=int, default=2)
    a = ap.parse_args()
    if a.schedules_only:
        schedules_only(a.out); return
    import common33 as C
    from gradients34 import load_v2, param_groups
    from encoder_diag import cache_views, fit_club, head_feats
    from routing_audit import terms as five_terms
    reg = C.registry(a.dataset); d = reg[a.model][0].format(seed=a.seed)
    if not os.path.exists(os.path.join(d, "enc_v.pth")):
        print(f"[missing checkpoint] {d}"); return
    meta = json.load(open(os.path.join(d, "train_meta.json"))); beta = float(meta["lam_club"])
    models = load_v2(d, a.dataset, a.device); ev, et, heads, cv, ct = models
    critic_src = "original"
    if os.path.exists(os.path.join(d, "club_v.pth")):
        cv.load_state_dict(torch.load(os.path.join(d, "club_v.pth"), map_location=a.device)); ct.load_state_dict(torch.load(os.path.join(d, "club_t.pth"), map_location=a.device))
    else:
        critic_src = "re-fitted (original not saved)"
        Mx = dict(enc_v=ev, enc_t=et, heads=(heads["v_r"], heads["t_r"], heads["v_u"], heads["t_u"]), cond=True)
        tv = cache_views(MB._ssl_loader(a.dataset, 128, num_workers=0), 8, seed=54321)
        cf, ctf = fit_club(head_feats(Mx, tv, C.CENTROID, "full", a.device), a.device); cv.load_state_dict(cf.state_dict()); ct.load_state_dict(ctf.state_dict())
    for p in list(cv.parameters()) + list(ct.parameters()):
        p.requires_grad_(False)
    torch.manual_seed(0)
    batches = []
    for i, (a1, a2) in enumerate(MB._ssl_loader(a.dataset, 32, num_workers=0)):
        if i == a.n_batches:
            break
        batches.append(tuple(x.float().to(a.device) for x in (a1[0], a1[1], a2[0], a2[1])))
    G = param_groups(ev, et, heads); RG = TR.groups(ev, et, heads)
    fam = {"L_R": "R", "L_U1_con": "U1", "L_U1_club": "U1", "L_U2_con": "U2", "L_U2_club": "U2"}
    obj = {"L_R": "R", "L_U1_con": "U1", "L_U1_club": "U1", "L_U2_con": "U2", "L_U2_club": "U2"}
    allowed = {(t, g): all(any(p is q for q in RG[fam[t]]) for p in ps) for t in fam for g, ps in G.items()}
    cache = {}
    def grad_at(lam):                         # routed gradient per group and per objective (R / U1 / U2) at one preference
        key = tuple(round(x, 6) for x in lam)
        if key in cache:
            return cache[key]
        acc = {}
        for b in batches:
            T5 = five_terms(models, b, lam, beta)
            for t, v in T5.items():
                if not v.requires_grad:
                    continue
                for g, ps in G.items():
                    if not allowed[(t, g)]:
                        continue
                    f = torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1) for p, x in zip(ps, torch.autograd.grad(v, ps, retain_graph=True, allow_unused=True))]).double().cpu() / len(batches)
                    acc[(obj[t], g)] = f if (obj[t], g) not in acc else acc[(obj[t], g)] + f
        cache[key] = acc; return acc
    def tot(acc, g, objs=("R", "U1", "U2")):
        n = sum(p.numel() for p in G[g]); z = torch.zeros(n, dtype=torch.float64)
        return sum((acc.get((o, g), z) for o in objs), z)
    cosv = lambda x, y: None if float(x.norm()) < 1e-20 or float(y.norm()) < 1e-20 else float(x @ y / (x.norm() * y.norm()))     # noqa: E731
    grid = MB.simplex_grid(5); bpe, ep = RUNS[a.dataset]; total = bpe * ep; step = int(a.frac * (total - 1))
    V = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0)}; Cn = (1 / 3, 1 / 3, 1 / 3)
    spec = {}
    for k in ("R", "U1", "U2"):                # Exp34 matched specialists (same seed), own objective, routed
        sd = reg.get(f"B2_matched_{k}", (None,))[0]
        sd = sd.format(seed=a.seed) if sd else None
        if sd and os.path.exists(os.path.join(sd, "enc_v.pth")):
            sm = load_v2(sd, a.dataset, a.device); sm[3].load_state_dict(cv.state_dict()); sm[4].load_state_dict(ct.state_dict())
            for p in list(sm[3].parameters()) + list(sm[4].parameters()):
                p.requires_grad_(False)
            SG = param_groups(sm[0], sm[1], sm[2]); sacc = {}
            for b in batches:
                T5 = five_terms(sm, b, V[k], beta)
                for t, v in T5.items():
                    if obj[t] != k or not v.requires_grad:
                        continue
                    for g, ps in SG.items():
                        f = torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1) for p, x in zip(ps, torch.autograd.grad(v, ps, retain_graph=True, allow_unused=True))]).double().cpu() / len(batches)
                        sacc[g] = f if g not in sacc else sacc[g] + f
            spec[k] = sacc
    res = dict(dataset=a.dataset, model=a.model, seed=a.seed, frac=a.frac, step=step, beta=beta, critic=critic_src, schedules={})
    gc, gv = grad_at(Cn), {k: grad_at(v) for k, v in V.items()}
    for nm in ("v1", "palora", "none"):
        prefs = schedule(nm, grid, step, total)
        per = [grad_at(p) for p in prefs]
        rows = {}
        for g in G:
            agg = sum(tot(x, g) for x in per) / len(per)
            r = dict(norm_aggregate=float(agg.norm()), cos_centroid=cosv(agg, tot(gc, g)), cos_vertex={k: cosv(agg, tot(gv[k], g)) for k in V})
            for k in ("R", "U1", "U2"):        # objective-specific: aggregate of objective k vs its own vertex / specialist
                ak = sum(tot(x, g, (k,)) for x in per) / len(per)
                if float(ak.norm()) > 0:
                    r[f"obj_{k}"] = dict(norm=float(ak.norm()), cos_vertex=cosv(ak, tot(gv[k], g, (k,))), cos_centroid=cosv(ak, tot(gc, g, (k,))),
                                         cos_specialist=(cosv(ak, spec[k][g]) if k in spec and g in spec[k] else None))
            rows[g] = r
        res["schedules"][nm] = dict(prefs=[list(map(float, p)) for p in prefs], groups=rows)
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{a.dataset}__{a.model.replace('@', '_at_')}__s{a.seed}.json"); json.dump(res, open(fp, "w"))
    print("->", fp, flush=True)


if __name__ == "__main__":
    main()
