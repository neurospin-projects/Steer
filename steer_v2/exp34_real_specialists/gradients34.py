"""Experiment 34, section 11 -- layer-wise gradient interactions on SAVED checkpoints (raw gradients; no optimiser step;
AdamW states were not saved, so no update magnitudes are claimed).

Conditional checkpoint (V2 exclusive or unrestricted), at R / U1 / U2 / centroid / the three mixed points, on 4 fixed real
training batches of 32 (dropout off). Terms, weighted as trained: L_R, L_U1 (contrastive + CLUB), L_U2 (contrastive + CLUB);
the CLUB critic is re-fitted on frozen features (the trained critics were never saved). Parameter groups: for every LoRA
layer of each encoder, the base weight W, the R adapter (A_r, B_r) and the U adapter (A_u, B_u); the remaining encoder
parameters; each head. Per point and group:
  norm of each term's gradient, pairwise cos between terms, share of the summed norm,
  cos(term at this point, same term at the centroid),
  routing: whether exclusive routing lets the term reach the group (train_mb_v2.groups) -> the norm routing removes,
and, at each vertex k, cos(conditional own-term gradient, own-term gradient of the B2 matched specialist k of the same
seed) per group -- same architecture, so parameters correspond; the weights differ, so read it as direction agreement.

    python3 steer_v2/exp34_real_specialists/gradients34.py --dataset mosei_multitask --model V2_exclusive --seed 42 --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp33_real_world_audit"), os.path.join(HERE, "..", "exp31_real_world")]
import common33 as C                                          # noqa: E402
import train_mb_v2 as TR                                      # noqa: E402
from encoder_diag import cache_views, fit_club, head_feats   # noqa: E402
from routing_audit import terms as five_terms                # noqa: E402

LK = ("A_r", "B_r", "A_u", "B_u")


def load_v2(d, ds, device):
    models = TR.build(ds, device)
    ev, et, heads, cv, ct = models
    for m, f in ((ev, "enc_v"), (et, "enc_t")):
        m.load_state_dict(torch.load(os.path.join(d, f + ".pth"), map_location=device))
    for k, h in heads.items():
        h.load_state_dict(torch.load(os.path.join(d, f"proj_{k}.pth"), map_location=device))
    for m in (ev, et, *heads.values()):
        m.eval()
    return models


def param_groups(ev, et, heads):
    G = {}
    for tag, e in (("M1", ev), ("M2", et)):
        lora_ids = set()
        for name, mod in C.lora_layers(e):
            G[f"{tag}:{name}:W"] = [mod.linear.weight] + ([mod.linear.bias] if mod.linear.bias is not None else [])
            G[f"{tag}:{name}:Radapter"] = [mod.A_r, mod.B_r]; G[f"{tag}:{name}:Uadapter"] = [mod.A_u, mod.B_u]
            lora_ids |= {id(p) for p in mod.parameters()}
        rest = [p for p in e.parameters() if p.requires_grad and id(p) not in lora_ids]
        if rest:
            G[f"{tag}:other_base"] = rest
    for k, h in heads.items():
        G[f"head_{k}"] = list(h.parameters())
    return G


def term3(models, views, lam, lc):
    t = five_terms(models, views, lam, lc)
    return {"L_R": t["L_R"], "L_U1": t["L_U1_con"] + t["L_U1_club"], "L_U2": t["L_U2_con"] + t["L_U2_club"]}


def grads(models, batches, lam, lc, G):
    acc = {}
    for views in batches:
        T = term3(models, views, lam, lc)
        for t, v in T.items():
            if not v.requires_grad:
                continue
            for g, ps in G.items():
                gs = torch.autograd.grad(v, ps, retain_graph=True, allow_unused=True)
                f = torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1) for p, x in zip(ps, gs)]).double().cpu() / len(batches)
                acc[(t, g)] = f if (t, g) not in acc else acc[(t, g)] + f
    return acc


def cos(x, y):
    if x is None or y is None or float(x.norm()) == 0 or float(y.norm()) == 0:
        return None
    return float(x @ y / (x.norm() * y.norm()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--model", required=True, choices=["V2_exclusive", "V2_unrestricted"])
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-batches", type=int, default=4)
    a = ap.parse_args()
    reg = C.registry(a.dataset)
    d = reg[a.model][0].format(seed=a.seed)
    meta = json.load(open(os.path.join(d, "train_meta.json"))); lc = float(meta["lam_club"])
    models = load_v2(d, a.dataset, a.device)
    ev, et, heads, cv, ct = models
    Mx = dict(enc_v=ev, enc_t=et, heads=(heads["v_r"], heads["t_r"], heads["v_u"], heads["t_u"]), cond=True)
    tv = cache_views(TR.MB._ssl_loader(a.dataset, 128, num_workers=0), 8, seed=54321)
    cf, ctf = fit_club(head_feats(Mx, tv, C.CENTROID, "full", a.device), a.device)
    cv.load_state_dict(cf.state_dict()); ct.load_state_dict(ctf.state_dict())
    for p in list(cv.parameters()) + list(ct.parameters()):
        p.requires_grad_(False)
    torch.manual_seed(0)
    batches = []
    for i, (a1, a2) in enumerate(TR.MB._ssl_loader(a.dataset, 32, num_workers=0)):
        if i == a.n_batches:
            break
        batches.append(tuple(x.float().to(a.device) for x in (a1[0], a1[1], a2[0], a2[1])))
    G = param_groups(ev, et, heads)
    RG = TR.groups(ev, et, heads); perm = {"L_R": "R", "L_U1": "U1", "L_U2": "U2"}
    allowed = {(t, g): all(any(p is q for q in RG[perm[t]]) for p in ps) for t in perm for g, ps in G.items()}
    pts = {"R": C.VERTICES["R"], "U1": C.VERTICES["U1"], "U2": C.VERTICES["U2"], "C": C.CENTROID, **C.MIXED}
    GR = {k: grads(models, batches, lam, lc, G) for k, lam in pts.items()}
    res = dict(dataset=a.dataset, model=a.model, seed=a.seed, routing=meta["steer_v2"]["routing"], groups=list(G), points={})
    for k, acc in GR.items():
        rows = {}
        for g in G:
            v = {t: acc.get((t, g)) for t in perm}
            n = {t: (float(x.norm()) if x is not None else 0.0) for t, x in v.items()}
            tot = sum(n.values()) or 1e-30
            rows[g] = dict(norm=n, share={t: n[t] / tot for t in n},
                           cos={"R~U1": cos(v["L_R"], v["L_U1"]), "R~U2": cos(v["L_R"], v["L_U2"]), "U1~U2": cos(v["L_U1"], v["L_U2"])},
                           cos_to_centroid={t: cos(v[t], GR["C"].get((t, g))) for t in perm},
                           routed_away_norm={t: (n[t] if not allowed[(t, g)] else 0.0) for t in perm})
        res["points"][k] = dict(lam=list(pts[k]), groups=rows)
    # alignment with the matched vertex specialists of the same seed (Exp34 B2), own objective, per group
    res["specialist_alignment"] = {}
    for vk, own in (("R", "L_R"), ("U1", "L_U1"), ("U2", "L_U2")):
        sd = reg[f"B2_matched_{vk}"][0].format(seed=a.seed)
        if not os.path.exists(os.path.join(sd, "enc_v.pth")):
            res["specialist_alignment"][vk] = "missing specialist"; continue
        sm = load_v2(sd, a.dataset, a.device)
        sm[3].load_state_dict(cv.state_dict()); sm[4].load_state_dict(ct.state_dict())
        for p in list(sm[3].parameters()) + list(sm[4].parameters()):
            p.requires_grad_(False)
        SG = param_groups(sm[0], sm[1], sm[2])
        sacc = grads(sm, batches, C.VERTICES[vk], lc, SG)
        res["specialist_alignment"][vk] = {g: cos(GR[vk].get((own, g)), sacc.get((own, g))) for g in G if g in SG}
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{a.dataset}__{a.model}__s{a.seed}.json")
    json.dump(res, open(fp, "w"))
    print("->", fp, flush=True)


if __name__ == "__main__":
    main()
