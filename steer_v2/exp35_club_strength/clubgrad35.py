"""Experiment 35, Phase B (sections 7-10) on MultiBench checkpoints: effective strength and direction of the CLUB gradient.

Raw gradients on 4 fixed real training batches of 32 (dropout off); no optimiser step (AdamW states were not saved, so no
update magnitude is claimed). The CLUB critic is re-fitted on frozen features (the trained critics were not saved).
Terms per preference lambda (exactly STEER V2's objective_terms):
  SSL : g_R = lam_R grad L_R,  g_U1 = lam_U1 grad NT-Xent(u1),  g_U2 = lam_U2 grad NT-Xent(u2)
  CLUB: c_k = lam_Uk grad max(0, CLUB(u_k, r_k.detach()))  (unweighted by beta); the trained term is beta * c_k
Routing: the checkpoint's own rule (exclusive: train_mb_v2.groups; none: everything) is applied to every term.
Per parameter group (each LoRA layer's base W, R adapter, U adapter; other base parameters; each head):
  norm / RMS of every term (routed), gamma_k = ||beta c_k|| / ||routed SSL gradient of the group|| (None if the
  denominator is < 1e-12), CLUB share of the combined routed gradient, cos(c_k, g_R), cos(c_k, g_Uk), cos(c_k, SSL total),
  cos between SSL terms, fraction of the group's tensors with a non-zero routed CLUB gradient.
Also: the critic's own learning-loss gradient norm and the CLUB estimate at each preference.

    python3 steer_v2/exp35_club_strength/clubgrad35.py --dataset avmnist --model V2_exclusive --seed 42 --out <dir>
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp33_real_world_audit"), os.path.join(HERE, "..", "exp34_real_specialists"),
                os.path.join(HERE, "..", "exp31_real_world")]
import common33 as C                                          # noqa: E402
import train_mb_v2 as TR                                      # noqa: E402
from encoder_diag import cache_views, fit_club, head_feats   # noqa: E402
from gradients34 import load_v2, param_groups                # noqa: E402
from routing_audit import terms as five_terms                # noqa: E402

PTS = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0), "C": (1 / 3, 1 / 3, 1 / 3),
       "R-heavy": (0.5, 0.25, 0.25), "U1-heavy": (0.25, 0.5, 0.25), "U2-heavy": (0.25, 0.25, 0.5)}


def flat(gs, ps):
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(ps, gs)]).double().cpu()


def tensor_frac(ps, vec):
    """share of the group's tensors whose slice of the (routed) CLUB gradient is non-zero"""
    out, o = [], 0
    for p in ps:
        out.append(float(vec[o:o + p.numel()].abs().max()) > 0); o += p.numel()
    return float(np.mean(out))


def cos(x, y):
    nx, ny = float(x.norm()), float(y.norm())
    return None if nx < 1e-20 or ny < 1e-20 else float(x @ y / (nx * ny))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--model", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--n-batches", type=int, default=4)
    ap.add_argument("--critic", choices=["refit", "original"], default="refit", help="Exp36: 'original' = the run's own saved critic (club_v/club_t.pth)")
    a = ap.parse_args()
    reg = C.registry(a.dataset)
    if a.model not in reg:
        print(f"[missing] {a.model}"); return
    d = reg[a.model][0].format(seed=a.seed)
    if not os.path.exists(os.path.join(d, "enc_v.pth")):
        print(f"[missing checkpoint] {d}"); return
    meta = json.load(open(os.path.join(d, "train_meta.json")))
    beta = float(meta["lam_club"]); routing = meta["steer_v2"]["routing"]; fixed = meta["steer_v2"].get("fixed_lam")
    models = load_v2(d, a.dataset, a.device)
    ev, et, heads, cv, ct = models
    Mx = dict(enc_v=ev, enc_t=et, heads=(heads["v_r"], heads["t_r"], heads["v_u"], heads["t_u"]), cond=True)
    tv = cache_views(TR.MB._ssl_loader(a.dataset, 128, num_workers=0), 8, seed=54321)
    if a.critic == "original":
        if not os.path.exists(os.path.join(d, "club_v.pth")):
            print(f"[no saved critic] {d}"); return
        cv.load_state_dict(torch.load(os.path.join(d, "club_v.pth"), map_location=a.device)); ct.load_state_dict(torch.load(os.path.join(d, "club_t.pth"), map_location=a.device))
    else:
        cf, ctf = fit_club(head_feats(Mx, tv, C.CENTROID, "full", a.device), a.device)
        cv.load_state_dict(cf.state_dict()); ct.load_state_dict(ctf.state_dict())
    torch.manual_seed(0)
    batches = []
    for i, (a1, a2) in enumerate(TR.MB._ssl_loader(a.dataset, 32, num_workers=0)):
        if i == a.n_batches:
            break
        batches.append(tuple(x.float().to(a.device) for x in (a1[0], a1[1], a2[0], a2[1])))
    G = param_groups(ev, et, heads)
    RG = TR.groups(ev, et, heads)
    fam = {"g_R": "R", "g_U1": "U1", "g_U2": "U2", "c_1": "U1", "c_2": "U2"}
    allowed = {(t, g): (routing == "none") or all(any(p is q for q in RG[fam[t]]) for p in ps) for t in fam for g, ps in G.items()}
    pts = PTS if fixed is None else {"pinned": tuple(fixed)}
    res = dict(dataset=a.dataset, model=a.model, seed=a.seed, beta=beta, routing=routing, ckpt=d, critic=a.critic, epoch=(meta.get("steer_v2") or {}).get("epoch"),
               groups={g: int(sum(p.numel() for p in ps)) for g, ps in G.items()}, points={})
    for pn, lam in pts.items():
        acc, crit_g, est = {}, [], []
        for views in batches:
            T5 = five_terms(models, views, lam, 1.0)          # CLUB terms with coefficient 1 = unweighted by beta
            T = {"g_R": T5["L_R"], "g_U1": T5["L_U1_con"], "g_U2": T5["L_U2_con"], "c_1": T5["L_U1_club"], "c_2": T5["L_U2_club"]}
            for t, v in T.items():
                if not v.requires_grad:
                    continue
                for g, ps in G.items():
                    f = flat(torch.autograd.grad(v, ps, retain_graph=True, allow_unused=True), ps) / len(batches)
                    acc[(t, g)] = f if (t, g) not in acc else acc[(t, g)] + f
            with torch.no_grad():                              # CLUB estimate at this preference (critic quality is real35's job)
                hv = TR.fwd(ev, views[0], lam[0], lam[1]); ht = TR.fwd(et, views[1], lam[0], lam[2])
                est.append((float(cv(heads["v_u"](hv), heads["v_r"](hv))), float(ct(heads["t_u"](ht), heads["t_r"](ht)))))
            hv = TR.fwd(ev, views[0], lam[0], lam[1]).detach(); ht = TR.fwd(et, views[1], lam[0], lam[2]).detach()
            cl = cv.learning_loss(heads["v_u"](hv).detach(), heads["v_r"](hv).detach()) + ct.learning_loss(heads["t_u"](ht).detach(), heads["t_r"](ht).detach())
            gc = torch.autograd.grad(cl, list(cv.parameters()) + list(ct.parameters()))
            crit_g.append(float(torch.cat([x.reshape(-1) for x in gc]).norm()))
        rows = {}
        for g, ps in G.items():
            z = torch.zeros(sum(p.numel() for p in ps), dtype=torch.float64)
            v = {t: (acc.get((t, g), z) if allowed[(t, g)] else z) for t in fam}
            ssl = v["g_R"] + v["g_U1"] + v["g_U2"]
            club_w = beta * (v["c_1"] + v["c_2"])
            tot = ssl + club_w
            n = {t: float(x.norm()) for t, x in v.items()}
            ns = float(ssl.norm())
            row = dict(norm=n, rms={t: n[t] / math.sqrt(len(z)) for t in n}, ssl_norm=ns,
                       gamma={k: (beta * n[c] / ns if ns > 1e-12 else None) for k, c in (("U1", "c_1"), ("U2", "c_2"))},
                       gamma_total=(float(club_w.norm()) / ns if ns > 1e-12 else None),
                       club_share=(float(club_w.norm()) / float(tot.norm()) if float(tot.norm()) > 1e-12 else None),
                       cos={"c1~gR": cos(v["c_1"], v["g_R"]), "c1~gU1": cos(v["c_1"], v["g_U1"]), "c1~ssl": cos(v["c_1"], ssl),
                            "c2~gR": cos(v["c_2"], v["g_R"]), "c2~gU2": cos(v["c_2"], v["g_U2"]), "c2~ssl": cos(v["c_2"], ssl),
                            "gR~gU1": cos(v["g_R"], v["g_U1"]), "gR~gU2": cos(v["g_R"], v["g_U2"]), "gU1~gU2": cos(v["g_U1"], v["g_U2"])},
                       club_nonzero_tensor_frac=tensor_frac(ps, v["c_1"] + v["c_2"]),
                       routed_away={t: (float(acc.get((t, g), z).norm()) if not allowed[(t, g)] else 0.0) for t in fam})
            rows[g] = row
        res["points"][pn] = dict(lam=list(lam), groups=rows, critic_grad_norm=float(np.mean(crit_g)),
                                 club_estimate={"v": float(np.mean([e[0] for e in est])), "t": float(np.mean([e[1] for e in est]))})
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{a.dataset}__{a.model.replace('@', '_at_')}__s{a.seed}{'' if a.critic == 'refit' else '__originalcritic'}.json")
    json.dump(res, open(fp, "w"))
    print("->", fp, flush=True)


if __name__ == "__main__":
    main()
