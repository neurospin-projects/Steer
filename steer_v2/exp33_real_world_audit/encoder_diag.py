"""Experiment 33 -- encoder-level diagnostics on FROZEN checkpoints (sections 8, 9-data, 10, 12-encoder, 13).

Section 8 -- unweighted validation SSL objectives at every preference of a dense simplex grid (side 8, 45 points; it
contains the 15-point grid and every path between vertices) plus the centroid:
    L_R   = infonce_cross(r1, r2)          L_U1 = nt_xent(u1, u1')          L_U2 = nt_xent(u2, u2')
    CLUB_v, CLUB_t = the CLUB upper bound of the trained objective, reported raw and clamped at 0 (as in training)
Fixed evaluation set: the validation SSL views are drawn ONCE (fixed seed, training augmentations, batch 128 = training
batch, drop_last) and cached, so every preference sees exactly the same positives and negatives; eval mode, no updates.
CLUB: the trained critics were never saved (V1 and V2 save encoders + heads only), so at each preference a FRESH critic
(V1's CLUBInfoNCECritic, 512 hidden, 1 layer) is fitted on frozen TRAIN-view features (fixed seed, 300 Adam steps,
lr 3e-4) and evaluated on the cached validation views. It is labelled "CLUB (re-fitted critic)" everywhere.

Section 10 -- representation sensitivity on 1000 fixed test samples at the 15 grid points + centroid: intermediate
encoder layers (last token after each transformer layer; AV-MNIST: the lambda-blind backbone and the adapter output),
final encoder outputs, the four heads, fused R, the fixed fused representation. Per pair of preferences: linear CKA,
mean cosine, normalised distance, pairwise-distance correlation, 10-NN overlap; per point: effective rank, normalised
singular spectrum, mean feature variance.

Section 12 -- adapters off / R only / U only (coefficients never renormalised) at vertices, centroid and mixed points:
unweighted objectives + representation change relative to the full model.

Section 13 -- per adapted layer: rank, scale, ||W||, ||dW_R||, ||dW_U||, ratios, cos(dW_R, dW_U); and FUNCTIONAL
influence on real inputs: mean ||base output||, ||adapter output|| (total / R part / U part), relative size.

    python3 steer_v2/exp33_real_world_audit/encoder_diag.py --dataset mosei --model V2_exclusive --seed 42 --out <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp31_real_world")]
import common33 as C                                          # noqa: E402
import train_mb_v2 as TR                                      # noqa: E402
MB = TR.MB


def cache_views(loader, n_batches, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    out = []
    for i, (a1, a2) in enumerate(loader):
        if i == n_batches:
            break
        out.append((a1[0].float(), a1[1].float(), a2[0].float(), a2[1].float()))
    return out


@torch.no_grad()
def head_feats(M, views, lam, ablation, device):
    """per batch: (zvr, ztr, zvu, ztu, zvu_b, ztu_b) at an encoder preference / ablation."""
    (vr, vu), (tr, tu) = C.coeffs(lam, ablation)
    pvr, ptr, pvu, ptu = M["heads"]
    out = []
    for v_a, t_a, v_b, t_b in views:
        v_a, t_a, v_b, t_b = (x.to(device) for x in (v_a, t_a, v_b, t_b))
        hv_a, hv_b = C.enc_fwd(M["enc_v"], v_a, vr, vu, M["cond"]), C.enc_fwd(M["enc_v"], v_b, vr, vu, M["cond"])
        ht_a, ht_b = C.enc_fwd(M["enc_t"], t_a, tr, tu, M["cond"]), C.enc_fwd(M["enc_t"], t_b, tr, tu, M["cond"])
        out.append((pvr(hv_a), ptr(ht_a), pvu(hv_a), ptu(ht_a), pvu(hv_b), ptu(ht_b)))
    return out


def fit_club(feats_tr, device, steps=300, seed=0):
    torch.manual_seed(seed)
    cv = MB.CLUBInfoNCECritic(64, 64, 512, 1, "relu").to(device); ct = MB.CLUBInfoNCECritic(64, 64, 512, 1, "relu").to(device)
    opt = torch.optim.Adam(list(cv.parameters()) + list(ct.parameters()), lr=3e-4)
    for s in range(steps):
        zvr, ztr, zvu, ztu, _, _ = feats_tr[s % len(feats_tr)]
        opt.zero_grad()
        (cv.learning_loss(zvu, zvr) + ct.learning_loss(ztu, ztr)).backward()
        opt.step()
    return cv.eval(), ct.eval()


def objectives(feats_va, club=None):
    LR, LU1, LU2, CV, CT = [], [], [], [], []
    with torch.no_grad():
        for zvr, ztr, zvu, ztu, zvu_b, ztu_b in feats_va:
            LR.append(float(MB.infonce_cross(zvr, ztr, temperature=0.1)))
            LU1.append(float(MB.nt_xent(zvu, zvu_b, temperature=0.1))); LU2.append(float(MB.nt_xent(ztu, ztu_b, temperature=0.1)))
            if club:
                CV.append(float(club[0](zvu, zvr))); CT.append(float(club[1](ztu, ztr)))
    o = dict(L_R=float(np.mean(LR)), L_U1=float(np.mean(LU1)), L_U2=float(np.mean(LU2)),
             L_R_sd=float(np.std(LR)), L_U1_sd=float(np.std(LU1)), L_U2_sd=float(np.std(LU2)))
    if club:
        o.update(CLUB_v_raw=float(np.mean(CV)), CLUB_t_raw=float(np.mean(CT)),
                 CLUB_v=float(np.mean(np.maximum(CV, 0))), CLUB_t=float(np.mean(np.maximum(CT, 0))))
    return o


def layer_taps(e):
    """instance-level wrappers on each transformer layer's forward_mix (forward_mix calls layer.forward_mix directly, so
    module hooks would never fire). Returns (store, restore)."""
    store, undo = {}, []
    layers = getattr(e, "layers", None)
    if layers is not None:
        for i, layer in enumerate(layers):
            if hasattr(layer, "forward_mix"):
                orig = layer.forward_mix

                def wrap(h, wr, wu, orig=orig, i=i):
                    o = orig(h, wr, wu); store.setdefault(f"layer{i}", []).append(o[:, -1].detach().cpu()); return o
                layer.forward_mix = wrap; undo.append((layer, "forward_mix"))
    elif hasattr(e, "backbone"):
        h = e.backbone.register_forward_hook(lambda m, i, o: store.setdefault("backbone", []).append(o.detach().cpu()))
        undo.append(h)
    def restore():
        for u in undo:
            if isinstance(u, tuple):
                delattr(u[0], u[1])
            else:
                u.remove()
    return store, restore


@torch.no_grad()
def rep_set(M, ds, lam, device, n, ablation="full"):
    sv, rv = layer_taps(M["enc_v"]); stt, rt = layer_taps(M["enc_t"])
    try:
        hv, ht, _ = C.extract(M, ds, "test", lam, device, ablation=ablation, max_n=n)
    finally:
        rv(); rt()
    B = C.blocks(M, hv, ht, device)
    comp = C.components(hv, ht, B)
    reps = {f"M1_{k}": torch.cat(v)[:n].numpy() for k, v in sv.items()}
    reps.update({f"M2_{k}": torch.cat(v)[:n].numpy() for k, v in stt.items()})
    reps.update({"M1_final": hv[:n].numpy(), "M2_final": ht[:n].numpy(), "r1": comp["r1"][:n], "r2": comp["r2"][:n], "u1": comp["u1"][:n],
                 "u2": comp["u2"][:n], "R_fused": comp["R_fused"][:n], "fused_fixed": comp["fused_fixed"][:n]})
    return reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=C.DATASETS); ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--val-batches", type=int, default=12); ap.add_argument("--train-batches", type=int, default=12)
    ap.add_argument("--n-rep", type=int, default=1000); ap.add_argument("--side", type=int, default=8)
    a = ap.parse_args()
    reg = C.registry(a.dataset)
    if a.model not in reg:
        print(f"[missing] {a.model} not defined for {a.dataset}"); return
    tmpl, _, family, kind = reg[a.model]
    d = tmpl.format(seed=a.seed)
    if not os.path.exists(os.path.join(d, "train_meta.json")):
        print(f"[missing checkpoint] {d}"); return
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"{a.dataset}__{a.model}__s{a.seed}.json")
    t0 = time.time()
    M = C.load(d, a.dataset, a.device)
    if P_task := (C.P.usable_tasks(a.dataset)[0] if C.P.is_multitask_dataset(a.dataset) else None):
        C.P._MT_TASK[0] = P_task                     # inputs are task-independent; the label is never used here
    conditioned = M["cond"] and kind == "conditioned"
    res = dict(dataset=a.dataset, model=a.model, seed=a.seed, family=family, kind=kind, ckpt=d, cond=M["cond"])
    vviews = cache_views(TR.ssl_val_loader(a.dataset, 128), a.val_batches, seed=12345)
    tviews = cache_views(MB._ssl_loader(a.dataset, 128, num_workers=0), a.train_batches, seed=54321)
    res["n_val_views"] = sum(len(v[0]) for v in vviews)
    PIN = C.pin(M) if kind in ("pinned", "pinned_centroid") else C.CENTROID     # pinned models: their own training preference
    res["pinned_at"] = list(PIN)
    pts = (C.dense_grid(a.side) + [C.CENTROID]) if conditioned else [PIN]
    # ---- section 8: objective landscape
    obj = []
    for p in pts:
        club = fit_club(head_feats(M, tviews, p, "full", a.device), a.device)
        obj.append(dict(lam=list(p), **objectives(head_feats(M, vviews, p, "full", a.device), club)))
    res["objectives"] = obj
    print(f"  objectives at {len(pts)} points ({(time.time() - t0) / 60:.1f} min)", flush=True)
    # ---- section 12: ablations (objectives + representation change)
    abl_pts = (list(C.VERTICES.values()) + [C.CENTROID] + list(C.MIXED.values())) if conditioned else [PIN]
    if M["cond"]:          # conditioned models at 7 points; the matched (centroid-pinned) model at its one trained point
        AB = []
        for p in abl_pts:
            full = rep_set(M, a.dataset, p, a.device, a.n_rep)
            for ab in ("off", "r_only", "u_only"):
                club = fit_club(head_feats(M, tviews, p, ab, a.device), a.device)
                o = objectives(head_feats(M, vviews, p, ab, a.device), club)
                r = rep_set(M, a.dataset, p, a.device, a.n_rep, ablation=ab)
                o["vs_full"] = {k: C.pair_stats(r[k], full[k]) for k in ("M1_final", "M2_final", "R_fused", "u1", "u2", "fused_fixed")}
                AB.append(dict(lam=list(p), ablation=ab, **o))
        res["ablations"] = AB
    # ---- section 10: representation sensitivity
    rp = (C.GRID15 + [C.CENTROID]) if conditioned else [PIN]
    reps = {p: rep_set(M, a.dataset, p, a.device, a.n_rep) for p in rp}
    names = list(reps[rp[0]])
    res["rep_points"] = [list(p) for p in rp]; res["rep_names"] = names
    res["rep_single"] = {n: [dict(zip(("erank", "spectrum"), C.erank(reps[p][n])), var=float(reps[p][n].var(0).mean())) for p in rp] for n in names}
    if conditioned:
        res["rep_pairs"] = {n: [[C.pair_stats(reps[p][n], reps[q][n]) if i < j else None for j, q in enumerate(rp)] for i, p in enumerate(rp)]
                            for n in names}
    print(f"  representations ({(time.time() - t0) / 60:.1f} min)", flush=True)
    # ---- section 13: weights and functional influence
    res["weights"] = {"M1": C.weight_stats(M["enc_v"]), "M2": C.weight_stats(M["enc_t"])}
    if M["cond"]:
        F = []
        names_v = [n for n, _ in C.lora_layers(M["enc_v"])]; names_t = [n for n, _ in C.lora_layers(M["enc_t"])]
        idv = {id(m): n for n, m in C.lora_layers(M["enc_v"])}; idt = {id(m): n for n, m in C.lora_layers(M["enc_t"])}
        for p in abl_pts:
            with C.recording() as rows:
                C.extract(M, a.dataset, "test", p, a.device, max_n=512)
            for k, v in rows.items():
                mod, nm = ("M1", idv[k]) if k in idv else ("M2", idt.get(k, "?"))
                F.append(dict(lam=list(p), modality=mod, layer=nm, **{f: float(np.mean([x[f] for x in v])) for f in v[0]}))
        res["functional"] = F; res["layer_order"] = {"M1": names_v, "M2": names_t}
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(fp, "w"))
    print(f"-> {fp} ({res['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
