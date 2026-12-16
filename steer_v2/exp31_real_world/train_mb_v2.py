"""Exp31 (Phase 3): STEER V2 on the MultiBench datasets of the ICLR paper (MOSEI, MOSEI-multitask, UR-FUNNY, MOSI).

Starting point = the reported V1 method on these datasets, `simplex_enc_decomp_R` approach 5 (pareto_ssl/multibench,
read-only, imported unchanged): the same two modality encoders (CoMM Transformer, width 40) with 2-branch LoRA on the input
projection and all five FFN layers (already multi-layer; attention shared), rank 4, alpha unset (scale 1.0), four plain
heads (64-d), the same SSL loader / augmentations ("drop+noise"), losses (cross-modal InfoNCE for R, per-modality NT-Xent
for U_vision / U_text, temperature 0.1), CLUB critics (hidden 512, Adam, clip 1.0), the side-5 simplex, PrefCycle and
power annealing, AdamW (wd 1e-4, encoder lr, heads lr x head_lr_mult = 1), cosine schedules, total-gradient clip 1.0.

STEER V2 changes ONLY the update rule and the preferences per step:
  * EXCLUSIVE objective-specific adapter gradient routing (--routing exclusive):
        L_R      -> base vision + base text + R adapters (both encoders) + heads v_r, t_r
        L_Uvis   -> base vision + U adapters (vision encoder) + head v_u      (CLUB term included)
        L_Utext  -> base text   + U adapters (text encoder)   + head t_u      (CLUB term included)
    the forward adapter mixture is unchanged (vision sees (l_R, l_U1), text sees (l_R, l_U2)); bases fully trainable.
    --routing none = the same per-preference accumulation without routing (unrestricted control).
  * 15 preferences per optimiser update (the full grid; the reported V1 MultiBench arm used 5).
  * per-preference gradient accumulation (one graph per preference, exact; memory-efficient), one optimiser step.
Two modalities per dataset, so the synthetic two-modality formulation applies unchanged (U1 = vision, U2 = text).
No synthetic mining, no new loss, no supervision. Checkpoints are written in the V1 layout (enc_v.pth, enc_t.pth,
proj_{v,t}_{r,u}.pth, train_meta.json with film_mode simplex_enc_decomp_R) so pareto_ssl/multibench/probe.py evaluates them
unchanged: --readout none = STEER V2's fixed representation; --readout dim = the adaptive read-out CONTROL.

    python3 steer_v2/exp31_real_world/train_mb_v2.py --dataset mosei --seed 42 --routing exclusive
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference")]
import common  # noqa: E402,F401  (V1 root on sys.path)
from lib.paths import PHASES  # noqa: E402
import pareto_ssl.multibench.benchmark_multibench as MB  # noqa: E402

EPOCHS = {"mosei": 200, "mosei_multitask": 200, "humor": 100, "avmnist": 100, "mosi": 100}   # the reported V1 budgets (reported_config.py)
# AV-MNIST keeps the V1 image encoders (MultiBench LeNets) with LoRA on their output adapter only (V1's placement); adding
# conv-layer LoRA would change the architecture the V1 probe rebuilds -- documented, not changed.
LORA_KEYS = ("A_r", "B_r", "A_u", "B_u")


def build(ds, device, proj_dim=64, rank=4, plain=False):
    enc_v, enc_t = MB._make_encoders(5, ds, 40, device, MB.enc_film_mode_for(MB.DECOMP_R, 5, enc_cond=False if plain else None),
                                     lora_branches=2, lora_rank=rank, lora_rank_m=None, freeze_vgg=True, enc_alpha=None, plain_encoder=plain)
    adim = MB._actual_enc_dim(5, 40)
    heads = {k: MB.ProjectionHead(adim, proj_dim).to(device) for k in ("v_r", "t_r", "v_u", "t_u")}
    club_v = MB.CLUBInfoNCECritic(proj_dim, proj_dim, 512, 1, "relu").to(device)
    club_t = MB.CLUBInfoNCECritic(proj_dim, proj_dim, 512, 1, "relu").to(device)
    return enc_v, enc_t, heads, club_v, club_t


def groups(enc_v, enc_t, heads):
    base = lambda e: [p for n, p in e.named_parameters() if p.requires_grad and not any(k in n for k in LORA_KEYS)]   # noqa: E731
    fam = lambda e, ks: [p for n, p in e.named_parameters() if p.requires_grad and any(k in n for k in ks)]        # noqa: E731
    return {"R": base(enc_v) + base(enc_t) + fam(enc_v, ("A_r", "B_r")) + fam(enc_t, ("A_r", "B_r")) + list(heads["v_r"].parameters()) + list(heads["t_r"].parameters()),
            "U1": base(enc_v) + fam(enc_v, ("A_u", "B_u")) + list(heads["v_u"].parameters()),
            "U2": base(enc_t) + fam(enc_t, ("A_u", "B_u")) + list(heads["t_u"].parameters())}


def fwd(e, x, w_r, w_u):
    """preference-conditioned encoder: forward_mix; plain (preference-independent) encoder: lambda ignored."""
    conditioned = hasattr(e, "forward_mix") and getattr(e, "lora", True)   # V1 image encoders define forward_mix even when lora=False
    return e.forward_mix(x, w_r, w_u) if conditioned else e(x)


def objective_terms(enc_v, enc_t, heads, club_v, club_t, v_a, v_b, t_a, t_b, lam, lam_club, temperature, uniform):
    w_r, w_u1, w_u2 = lam
    hv_a, hv_b = fwd(enc_v, v_a, w_r, w_u1), fwd(enc_v, v_b, w_r, w_u1)
    ht_a, ht_b = fwd(enc_t, t_a, w_r, w_u2), fwd(enc_t, t_b, w_r, w_u2)
    zvr, zvu, ztr, ztu = heads["v_r"](hv_a), heads["v_u"](hv_a), heads["t_r"](ht_a), heads["t_u"](ht_a)
    zvu_b, ztu_b = heads["v_u"](hv_b), heads["t_u"](ht_b)
    L_R = MB.infonce_cross(zvr, ztr, temperature=temperature)
    L_U1 = MB.nt_xent(zvu, zvu_b, temperature=temperature) + lam_club * torch.clamp(club_v(zvu, zvr.detach()), min=0.0)
    L_U2 = MB.nt_xent(ztu, ztu_b, temperature=temperature) + lam_club * torch.clamp(club_t(ztu, ztr.detach()), min=0.0)
    w = (1 / 3, 1 / 3, 1 / 3) if uniform else (w_r, w_u1, w_u2)
    return (w[0] * L_R, w[1] * L_U1, w[2] * L_U2), (float(L_R), float(L_U1), float(L_U2))


def step_accumulate(models, views, prefs, G, args, routing):
    """per-preference accumulation into .grad; exclusive: each objective term only into its permitted group."""
    enc_v, enc_t, heads, club_v, club_t = models
    v_a, t_a, v_b, t_b = views
    tot, comps = 0.0, np.zeros(3)
    for lam in prefs:
        terms, c = objective_terms(enc_v, enc_t, heads, club_v, club_t, v_a, v_b, t_a, t_b, lam, args.lam_club, 0.1, args.loss_weight == "uniform")
        comps += np.array(c) / len(prefs)
        if routing == "none":
            (sum(terms) / len(prefs)).backward()
        else:
            for t, g in zip(terms, ("R", "U1", "U2")):
                gs = torch.autograd.grad(t / len(prefs), G[g], retain_graph=g != "U2", allow_unused=True)
                for p, x in zip(G[g], gs):
                    if x is not None:
                        p.grad = x.clone() if p.grad is None else p.grad + x
        tot += float(sum(terms)) / len(prefs)
        del terms
    return tot, comps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(EPOCHS), required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--routing", choices=["exclusive", "none"], default="exclusive")
    ap.add_argument("--mode", choices=["cond", "fixedC", "plain"], default="cond",
                    help="cond = STEER (conditioned encoder, 15 annealed preferences); fixedC = matched-capacity preference-independent "
                         "control (same LoRA encoder, preference fixed at the centroid, exclusive routing); plain = preference-independent "
                         "encoder without adapters, uniform loss (= lambda at the centroid)")
    ap.add_argument("--loss-weight", choices=["pref", "uniform"], default="pref")
    ap.add_argument("--lam-club", type=float, default=0.25, help="reported MultiBench arms: 0.25 (lc025)")
    ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--batch-size", type=int, default=128); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--anneal-q", type=float, default=1.0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--prefs-per-update", type=int, default=15,
                    help="cond: preferences per update drawn by V1's balanced PrefCycle (the paper's _m5 arms used 5); default 15 = full grid")
    ap.add_argument("--max-batches", type=int, default=None, help="dry run only"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    a.epochs = a.epochs or EPOCHS[a.dataset]
    import random
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    assert a.mode != "plain" or a.routing == "none", "a plain encoder has no adapters to route"
    mtag = f"_m{a.prefs_per_update}" if a.prefs_per_update != 15 else ""
    name = (f"steerv2_{a.routing}_{a.loss_weight}" if a.mode == "cond" else f"steerv2_{a.mode}") + f"_lc{a.lam_club:g}{mtag}{a.tag}_seed{a.seed}"
    out = PHASES["exp31"] / "checkpoints" / a.dataset / name
    os.makedirs(out, exist_ok=True)
    models = build(a.dataset, a.device, plain=a.mode == "plain")
    enc_v, enc_t, heads, club_v, club_t = models
    G = groups(enc_v, enc_t, heads)
    enc_params = [p for e in (enc_v, enc_t) for p in e.parameters() if p.requires_grad]
    head_params = [p for h in heads.values() for p in h.parameters()]
    trainable = enc_params + head_params
    opt = torch.optim.AdamW([{"params": enc_params, "lr": a.lr}, {"params": head_params, "lr": a.lr}], weight_decay=1e-4)
    opt_c = torch.optim.Adam(list(club_v.parameters()) + list(club_t.parameters()), lr=a.lr)
    sch, sch_c = (torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=a.epochs) for o in (opt, opt_c))
    loader = MB._ssl_loader(a.dataset, a.batch_size)
    grid = MB.simplex_grid(5)
    cycle = MB.PrefCycle(len(grid), a.prefs_per_update, seed=a.seed + 991)      # V1's balanced cycle (as the paper's m-arms)
    steps = a.epochs * (len(loader) if a.max_batches is None else min(len(loader), a.max_batches))
    log, step, t0 = [], 0, time.time()
    for ep in range(1, a.epochs + 1):
        for v in (*heads.values(), enc_v, enc_t, club_v, club_t):
            v.train()
        run, comps, crit, nb = 0.0, np.zeros(3), 0.0, 0
        for bi, (aug1, aug2) in enumerate(loader):
            if a.max_batches is not None and bi == a.max_batches:
                break
            v_a, t_a = aug1[0].float().to(a.device), aug1[1].float().to(a.device)
            v_b, t_b = aug2[0].float().to(a.device), aug2[1].float().to(a.device)
            tau = min(1.0, step / max(1, steps - 1)); step += 1
            prefs = (MB.anneal_simplex([grid[i] for i in cycle.next()], tau, a.anneal_q, mode="power") if a.mode == "cond"
                     else [(1 / 3, 1 / 3, 1 / 3)])
            with torch.no_grad():                                   # critic step on detached head outputs (as V1)
                cu_v, cr_v, cu_t, cr_t = [], [], [], []
                for w_r, w_u1, w_u2 in prefs:
                    hv, ht = fwd(enc_v, v_a, w_r, w_u1), fwd(enc_t, t_a, w_r, w_u2)
                    cu_v.append(heads["v_u"](hv)); cr_v.append(heads["v_r"](hv)); cu_t.append(heads["t_u"](ht)); cr_t.append(heads["t_r"](ht))
            opt_c.zero_grad()
            cl = club_v.learning_loss(torch.cat(cu_v), torch.cat(cr_v)) + club_t.learning_loss(torch.cat(cu_t), torch.cat(cr_t))
            cl.backward(); torch.nn.utils.clip_grad_norm_(list(club_v.parameters()) + list(club_t.parameters()), 1.0); opt_c.step()
            opt.zero_grad()
            l, c = step_accumulate(models, (v_a, t_a, v_b, t_b), prefs, G, a, a.routing)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            run += l; comps += c; crit += float(cl); nb += 1
        sch.step(); sch_c.step()
        log.append(dict(epoch=ep, loss=run / nb, L_R=comps[0] / nb, L_U1=comps[1] / nb, L_U2=comps[2] / nb, critic=crit / nb, minutes=(time.time() - t0) / 60))
        if ep % 10 == 0 or ep == 1:
            print(f"{a.dataset} {name} ep{ep:3d} loss {run / nb:.4f} L_R {comps[0] / nb:.3f} L_U1 {comps[1] / nb:.3f} L_U2 {comps[2] / nb:.3f} {time.time() - t0:.0f}s", flush=True)
        json.dump(log, open(out / "train_log.json", "w"))
    torch.save(enc_v.state_dict(), out / "enc_v.pth"); torch.save(enc_t.state_dict(), out / "enc_t.pth")
    for k, h in heads.items():
        torch.save(h.state_dict(), out / f"proj_{k}.pth")
    json.dump(dict(approach=5, method="simclr_single_per_batch", dataset=a.dataset, enc_dim=40, proj_dim=64, epochs=a.epochs, seed=a.seed,
                   film_mode=MB.DECOMP_R, prefs_per_batch=0 if a.prefs_per_update == 15 else a.prefs_per_update, anneal_mode="power", preference_schedule="annealed", annealing_temperature=a.anneal_q,
                   lora_branches=2, lora_rank=4, lora_rank_m=4, lora_alpha=None, lora_lr_mult=1.0, head_lr_mult=1.0, lam_club=a.lam_club,
                   simplex_side=4 if a.mode == "fixedC" else 5,     # side 4 contains the centroid exactly (probe --fixed_lam)
                   ablation="full" if a.mode != "plain" else "neither", decomp_R_sites=[] if a.mode == "plain" else ["enc"],
                   steer_v2=dict(mode=a.mode, routing=a.routing, loss_weight=a.loss_weight, prefs_per_update=a.prefs_per_update if a.mode == "cond" else 1, minutes=(time.time() - t0) / 60,
                                 optimiser_updates=step, n_params={"enc_v": sum(p.numel() for p in enc_v.parameters()),
                                                                   "enc_t": sum(p.numel() for p in enc_t.parameters()),
                                                                   "heads": sum(p.numel() for p in head_params),
                                                                   "adapters": sum(p.numel() for e in (enc_v, enc_t) for n, p in e.named_parameters() if any(k in n for k in LORA_KEYS))},
                                 dry_run=a.max_batches is not None)),
              open(out / "train_meta.json", "w"), indent=1)
    print("->", out)


if __name__ == "__main__":
    main()
