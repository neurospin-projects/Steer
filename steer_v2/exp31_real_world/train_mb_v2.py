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
import random
import sys
import time

import numpy as np
from pathlib import Path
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


def critic_backward(crit, x, y, chunk):
    """EXACT memory-bounded equivalent of crit.learning_loss(x, y).backward() for V1's CLUBInfoNCECritic.
    learning_loss = -mean_i T0_i + mean_i logsumexp_j T1[i, j] - log N, with T1[i, j] = f([y_i, x_j]): a sum over rows i, so it
    is evaluated and back-propagated row-block by row-block; the gradients accumulate to the same total (only the floating-point
    summation order differs). Peak memory ~ chunk*N*hidden instead of N*N*hidden (N = 15 preferences x 128 = 1920 -> 7 GiB per
    activation, which does not fit a 32 GB V100). x, y are detached head outputs (no gradient reaches the encoder).
    chunk <= 0 -> the original unchunked call. Returns the loss value."""
    if chunk <= 0:
        cl = crit.learning_loss(x, y); cl.backward(); return float(cl)
    N = y.shape[0]
    l0 = -crit._f(torch.cat([y, x], dim=-1)).mean(); l0.backward(); total = float(l0)
    for s0 in range(0, N, chunk):
        yc = y[s0:s0 + chunk]
        t1 = crit._f(torch.cat([yc.unsqueeze(1).expand(-1, N, -1), x.unsqueeze(0).expand(yc.shape[0], -1, -1)], dim=-1))
        l1 = t1.logsumexp(dim=1).sum() / N; l1.backward(); total += float(l1)
    return total - float(np.log(N))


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
    ap.add_argument("--ckpt-every", type=int, default=10, help="epochs between resumable bundles (resume.pt) and the last/ checkpoint")
    ap.add_argument("--no-resume", action="store_true", help="ignore an existing resume.pt")
    ap.add_argument("--fixed-lam", default=None, help="Exp34 fixed-preference specialists: 'a,b,c' for --mode plain|fixedC (default = the centroid, "
                    "i.e. the Exp31 runs). One preference throughout training and inference: no sampling, no annealing.")
    ap.add_argument("--critic-steps", type=int, default=1, help="Exp36: critic updates per encoder step, each on the SAME pooled detached "
                    "representations of the step (default 1 = STEER V2 / V1)")
    ap.add_argument("--anneal-schedule", choices=["v1", "palora", "none"], default="v1",
                    help="Exp36: v1 = power annealing with tau = step/(steps-1) and q = --anneal-q (STEER V1 and the Exp31-35 real-data runs); "
                         "palora = the synthetic STEER V2.0 schedule, exponent 5 t with t = (step+1)/steps; none = the raw grid at every step")
    ap.add_argument("--epoch-diag", action="store_true", help="Exp36: per-epoch critic / CLUB / dependence / gradient-ratio diagnostics in train_log")
    ap.add_argument("--snapshot-epochs", default="", help="comma list of epochs at which a frozen V1-layout copy is kept (snap_eNNN/)")
    ap.add_argument("--ckpt-root", default=None, help="checkpoint root (default: the Exp31 tree); Exp34 writes to its own tree")
    ap.add_argument("--critic-chunk", type=int, default=128, help="rows per block in the exact chunked CLUB-critic step (0 = original unchunked call)")
    ap.add_argument("--stop-after-epoch", type=int, default=None, help="TEST ONLY: exit after this epoch (simulates an interruption)")
    a = ap.parse_args()
    a.epochs = a.epochs or EPOCHS[a.dataset]
    FIX = a.fix = (1 / 3, 1 / 3, 1 / 3) if a.fixed_lam is None else tuple(float(x) for x in a.fixed_lam.split(","))
    assert a.fixed_lam is None or (a.mode != "cond" and abs(sum(FIX) - 1) < 1e-6), "--fixed-lam is for plain/fixedC and must sum to 1"
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    assert a.mode != "plain" or a.routing == "none", "a plain encoder has no adapters to route"
    mtag = f"_m{a.prefs_per_update}" if a.prefs_per_update != 15 else ""
    ftag = "" if a.fixed_lam is None else "_fl" + "-".join(f"{x:g}" for x in FIX)          # Exp34 specialists; Exp31 names unchanged
    name = (f"steerv2_{a.routing}_{a.loss_weight}" if a.mode == "cond" else f"steerv2_{a.mode}") + f"{ftag}_lc{a.lam_club:g}{mtag}{a.tag}_seed{a.seed}"
    out = (Path(a.ckpt_root) if a.ckpt_root else PHASES["exp31"] / "checkpoints") / a.dataset / name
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
    val_loader = ssl_val_loader(a.dataset, a.batch_size)
    own = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)] if a.mode == "cond" else [FIX] * 3
    log, step, t0, ep0 = [], 0, time.time(), 1
    cw_hist, cw_min, cw_ep = [[], [], []], [float("inf")] * 3, 0
    bundle = out / "resume.pt"
    if bundle.exists() and not a.no_resume:                     # resume an interrupted run exactly where its last bundle left it
        B = torch.load(bundle, map_location=a.device, weights_only=False)
        for mod, k in ((enc_v, "enc_v"), (enc_t, "enc_t"), (club_v, "club_v"), (club_t, "club_t")):
            mod.load_state_dict(B[k])
        for k, h in heads.items():
            h.load_state_dict(B["heads"][k])
        opt.load_state_dict(B["opt"]); opt_c.load_state_dict(B["opt_c"]); sch.load_state_dict(B["sch"]); sch_c.load_state_dict(B["sch_c"])
        cycle.rng.bit_generator.state = B["cycle"]["rng"]; cycle.order, cycle.pos = B["cycle"]["order"], B["cycle"]["pos"]
        cycle.counts = np.array(B["cycle"]["counts"])
        log, step, ep0 = B["log"], B["step"], B["epoch"] + 1
        cw_hist, cw_min, cw_ep = B["cw_hist"], B["cw_min"], B["cw_ep"]
        random.setstate(B["rng_py"]); np.random.set_state(B["rng_np"]); torch.set_rng_state(B["rng_torch"].cpu())
        if torch.cuda.is_available() and B.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in B["rng_cuda"]])
        print(f"resumed from epoch {B['epoch']} (step {step})", flush=True)
    for ep in range(ep0, a.epochs + 1):
        for v in (*heads.values(), enc_v, enc_t, club_v, club_t):
            v.train()
        run, comps, crit, nb, cgn_sum, prefs_first = 0.0, np.zeros(3), 0.0, 0, 0.0, None
        for bi, (aug1, aug2) in enumerate(loader):
            if a.max_batches is not None and bi == a.max_batches:
                break
            v_a, t_a = aug1[0].float().to(a.device), aug1[1].float().to(a.device)
            v_b, t_b = aug2[0].float().to(a.device), aug2[1].float().to(a.device)
            tau = min(1.0, step / max(1, steps - 1)); t_pal = min(1.0, (step + 1) / steps); step += 1
            if a.mode != "cond":
                prefs = [FIX]
            else:
                sel = [grid[i] for i in cycle.next()]
                prefs = (MB.anneal_simplex(sel, tau, a.anneal_q, mode="power") if a.anneal_schedule == "v1" else
                         MB.anneal_simplex(sel, t_pal, 1.0 / 5.0, mode="power") if a.anneal_schedule == "palora" else sel)
            if bi == 0:
                prefs_first = [list(map(float, p)) for p in prefs]
            with torch.no_grad():                                   # critic step on detached head outputs (as V1)
                cu_v, cr_v, cu_t, cr_t = [], [], [], []
                for w_r, w_u1, w_u2 in prefs:
                    hv, ht = fwd(enc_v, v_a, w_r, w_u1), fwd(enc_t, t_a, w_r, w_u2)
                    cu_v.append(heads["v_u"](hv)); cr_v.append(heads["v_r"](hv)); cu_t.append(heads["t_u"](ht)); cr_t.append(heads["t_r"](ht))
            cu_v, cr_v, cu_t, cr_t = torch.cat(cu_v), torch.cat(cr_v), torch.cat(cu_t), torch.cat(cr_t)
            for _k in range(a.critic_steps):                        # K updates on the same detached representations (Exp36; K = 1 as before)
                opt_c.zero_grad()
                cl = critic_backward(club_v, cu_v, cr_v, a.critic_chunk) + critic_backward(club_t, cu_t, cr_t, a.critic_chunk)
                cgn = float(torch.nn.utils.clip_grad_norm_(list(club_v.parameters()) + list(club_t.parameters()), 1.0)); opt_c.step()
            cgn_sum += cgn
            opt.zero_grad()
            l, c = step_accumulate(models, (v_a, t_a, v_b, t_b), prefs, G, a, a.routing)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            run += l; comps += c; crit += float(cl); nb += 1
        sch.step(); sch_c.step()
        val = val_components(models, val_loader, own, a)           # label-free: each SSL objective at its own vertex
        row = dict(epoch=ep, loss=run / nb, L_R=comps[0] / nb, L_U1=comps[1] / nb, L_U2=comps[2] / nb, critic=crit / nb,
                   val_L_R=val[0], val_L_U1=val[1], val_L_U2=val[2], minutes=(time.time() - t0) / 60)
        improved = False                                            # component-wise early-stopping checkpoint (the cwes rule of STEER V2)
        for i in range(3):
            cw_hist[i].append(val[i]); sm = float(np.mean(cw_hist[i][-5:]))
            if sm < cw_min[i] * (1 - 0.002):
                cw_min[i], improved = sm, True
        if improved:
            cw_ep = ep
            save_v1_layout(out / "cwes", models, meta(a, step, t0, enc_v, enc_t, head_params, extra=dict(checkpoint="cwes", epoch=ep)))
        row["cwes_epoch"] = cw_ep
        row["critic_grad_norm"] = cgn_sum / max(nb, 1); row["prefs_first_batch"] = prefs_first
        if a.epoch_diag:
            row.update(epoch_diag(models, val_loader, G, a))
        if str(ep) in [x.strip() for x in a.snapshot_epochs.split(",") if x.strip()]:      # training-trajectory snapshots (Exp35)
            save_v1_layout(out / f"snap_e{ep:03d}", models, meta(a, step, t0, enc_v, enc_t, head_params, extra=dict(checkpoint="snapshot", epoch=ep)), opt_c)
        log.append(row)
        if ep % 10 == 0 or ep == 1:
            print(f"{a.dataset} {name} ep{ep:3d} loss {run / nb:.4f} L_R {comps[0] / nb:.3f} L_U1 {comps[1] / nb:.3f} L_U2 {comps[2] / nb:.3f} "
                  f"| val {val[0]:.3f} {val[1]:.3f} {val[2]:.3f} cwes@{cw_ep} {time.time() - t0:.0f}s", flush=True)
        json.dump(log, open(out / "train_log.json", "w"))
        if ep % a.ckpt_every == 0 and ep < a.epochs:              # resumable bundle (weights, optimisers, schedules, cycle, RNG)
            torch.save(dict(epoch=ep, step=step, log=log, cw_hist=cw_hist, cw_min=cw_min, cw_ep=cw_ep,
                            enc_v=enc_v.state_dict(), enc_t=enc_t.state_dict(), club_v=club_v.state_dict(), club_t=club_t.state_dict(),
                            heads={k: h.state_dict() for k, h in heads.items()}, opt=opt.state_dict(), opt_c=opt_c.state_dict(),
                            sch=sch.state_dict(), sch_c=sch_c.state_dict(),
                            cycle=dict(rng=cycle.rng.bit_generator.state, order=list(cycle.order), pos=cycle.pos, counts=cycle.counts.tolist()),
                            rng_py=random.getstate(), rng_np=np.random.get_state(), rng_torch=torch.get_rng_state(),
                            rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), str(bundle) + ".tmp")
            os.replace(str(bundle) + ".tmp", bundle)
            save_v1_layout(out / "last", models, meta(a, step, t0, enc_v, enc_t, head_params, extra=dict(checkpoint="last", epoch=ep)))
        if a.stop_after_epoch is not None and ep == a.stop_after_epoch:
            print(f"stopping after epoch {ep} (test)", flush=True); return
    save_v1_layout(out, models, meta(a, step, t0, enc_v, enc_t, head_params, extra=dict(checkpoint="final", epoch=a.epochs, cwes_epoch=cw_ep)), opt_c)
    if bundle.exists():
        bundle.unlink()                                             # finished: the resume bundle is no longer needed
    print("->", out)


def ssl_val_loader(ds, batch_size):
    """SSL views of the VALIDATION split (same augmentations as training; labels unused)."""
    if MB.is_multitask_dataset(ds):
        from pareto_ssl.multibench.mosei_multitask import MoseiMultitask, collate_ssl
        d = MoseiMultitask(MB._image_root(ds), "valid", ssl=True, modalities=MB.MODALITIES); col = collate_ssl
    elif MB.is_image_dataset(ds):
        from pareto_ssl.multibench.image_backends import _build_dataset, _collate_ssl
        d = _build_dataset(ds, MB._image_root(ds), "valid", ssl=True); col = _collate_ssl
    else:
        d = MB.AffectSSLDataset(MB._affect_path(ds), ds, split="valid", modalities=MB.MODALITIES, task="classification", augmentations="drop+noise")
        col = MB.collate_affect_ssl
    return torch.utils.data.DataLoader(d, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=True, collate_fn=col)


@torch.no_grad()
def val_components(models, loader, own, a):
    """unweighted L_R / L_U1 / L_U2 (with CLUB), each at its own vertex (cond) or at the training preference; fixed seed."""
    enc_v, enc_t, heads, club_v, club_t = models
    for v in (*heads.values(), enc_v, enc_t, club_v, club_t):
        v.eval()
    rs = (torch.get_rng_state(), np.random.get_state())
    torch.manual_seed(12345); np.random.seed(12345)
    tot, n = np.zeros(3), 0
    for aug1, aug2 in loader:
        v_a, t_a = aug1[0].float().to(a.device), aug1[1].float().to(a.device)
        v_b, t_b = aug2[0].float().to(a.device), aug2[1].float().to(a.device)
        for i, lam in enumerate(own):
            _, c = objective_terms(enc_v, enc_t, heads, club_v, club_t, v_a, v_b, t_a, t_b, lam, a.lam_club, 0.1, False)
            tot[i] += c[i]
        n += 1
    torch.set_rng_state(rs[0]); np.random.set_state(rs[1])
    return (tot / max(n, 1)).tolist()


def epoch_diag(models, val_loader, G, a, n_val=4):
    """Exp36 per-epoch diagnostics at the centroid (the trained objects only; no optimiser step):
    critic validation InfoNCE loss and CLUB estimate per modality, linear CKA(u_k, r_k), effective rank and mean norm of the heads
    on validation views; and on one validation batch the CLUB-to-SSL gradient ratio and cosine in each modality's routed U group."""
    enc_v, enc_t, heads, club_v, club_t = models
    for v in (*heads.values(), enc_v, enc_t, club_v, club_t):
        v.eval()
    c = (1 / 3, 1 / 3, 1 / 3)
    def cka(X, Y):
        X = X - X.mean(0); Y = Y - Y.mean(0)
        return float((X.T @ Y).norm() ** 2 / ((X.T @ X).norm() * (Y.T @ Y).norm() + 1e-12))
    def erank(X):
        sv = torch.linalg.svdvals(X - X.mean(0)); p = sv / sv.sum()
        return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    Z = {k: [] for k in ("v_r", "v_u", "t_r", "t_u")}; out = {}
    first = None
    with torch.no_grad():
        for i, (a1, a2) in enumerate(val_loader):
            if i == n_val:
                break
            v_a, t_a = a1[0].float().to(a.device), a1[1].float().to(a.device)
            first = first or (v_a, t_a, a2[0].float().to(a.device), a2[1].float().to(a.device))
            hv, ht = fwd(enc_v, v_a, c[0], c[1]), fwd(enc_t, t_a, c[0], c[2])
            for k, h in (("v_r", hv), ("v_u", hv), ("t_r", ht), ("t_u", ht)):
                Z[k].append(heads[k](h))
    Z = {k: torch.cat(v) for k, v in Z.items()}
    with torch.no_grad():
        for mod, cr in (("v", club_v), ("t", club_t)):
            u, r = Z[f"{mod}_u"][:128], Z[f"{mod}_r"][:128]
            out[f"critic_val_loss_{mod}"] = float(cr.learning_loss(u, r)); out[f"club_val_{mod}"] = float(cr(u, r))
            out[f"cka_u_r_{mod}"] = cka(Z[f"{mod}_u"], Z[f"{mod}_r"])
        for k, v in Z.items():
            out[f"erank_{k}"] = erank(v); out[f"norm_{k}"] = float(v.norm(dim=-1).mean())
    v_a, t_a, v_b, t_b = first
    with torch.enable_grad():
        for mod, enc, x, xb, hu, hr, cr, k in (("v", enc_v, v_a, v_b, "v_u", "v_r", club_v, "U1"), ("t", enc_t, t_a, t_b, "t_u", "t_r", club_t, "U2")):
            h, hb = fwd(enc, x, c[0], c[1 if mod == "v" else 2]), fwd(enc, xb, c[0], c[1 if mod == "v" else 2])
            u, ub, r = heads[hu](h), heads[hu](hb), heads[hr](h)
            ssl = c[1] * MB.nt_xent(u, ub, temperature=0.1); club = c[1] * torch.clamp(cr(u, r.detach()), min=0.0)
            ps = [p for p in G[k] if p.requires_grad]
            gs = torch.autograd.grad(ssl, ps, retain_graph=True, allow_unused=True); gc = torch.autograd.grad(club, ps, allow_unused=True)
            fs = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(ps, gs)])
            fc = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(ps, gc)])
            out[f"club_grad_unweighted_{mod}"] = float(fc.norm()); out[f"ssl_grad_{mod}"] = float(fs.norm())
            out[f"club_ssl_ratio_{mod}"] = float(a.lam_club * fc.norm() / (fs.norm() + 1e-12))
            out[f"cos_club_ssl_{mod}"] = float(fc @ fs / (fc.norm() * fs.norm() + 1e-12))
    return out


def meta(a, step, t0, enc_v, enc_t, head_params, extra):
    return dict(approach=5, method="simclr_single_per_batch", dataset=a.dataset, enc_dim=40, proj_dim=64, epochs=a.epochs, seed=a.seed,
                film_mode=MB.DECOMP_R, prefs_per_batch=0 if a.prefs_per_update == 15 else a.prefs_per_update, anneal_mode="power",
                preference_schedule="annealed", annealing_temperature=a.anneal_q, lora_branches=2, lora_rank=4, lora_rank_m=4, lora_alpha=None,
                lora_lr_mult=1.0, head_lr_mult=1.0, lam_club=a.lam_club,
                simplex_side=4 if a.mode == "fixedC" else 5,     # side 4 contains the centroid exactly (probe --fixed_lam)
                ablation="full" if a.mode != "plain" else "neither", decomp_R_sites=[] if a.mode == "plain" else ["enc"],
                steer_v2=dict(mode=a.mode, routing=a.routing, critic_chunk=a.critic_chunk, critic_steps=a.critic_steps, anneal_schedule=a.anneal_schedule, fixed_lam=list(a.fix) if a.mode != "cond" else None, loss_weight=a.loss_weight, prefs_per_update=a.prefs_per_update if a.mode == "cond" else 1,
                              minutes=(time.time() - t0) / 60, optimiser_updates=step, **extra,
                              n_params={"enc_v": sum(p.numel() for p in enc_v.parameters()), "enc_t": sum(p.numel() for p in enc_t.parameters()),
                                        "heads": sum(p.numel() for p in head_params),
                                        "adapters": sum(p.numel() for e in (enc_v, enc_t) for n, p in e.named_parameters() if any(k in n for k in LORA_KEYS))},
                              dry_run=a.max_batches is not None))


def save_v1_layout(d, models, m, opt_c=None):
    """the V1 probe layout: enc_v / enc_t / proj_{v,t}_{r,u} + train_meta.json (written last, so a complete meta marks a complete set).
    Exp36: the CLUB critics (club_v / club_t) and, when given, the critic optimiser state are saved too (the probe ignores them)."""
    enc_v, enc_t, heads, club_v, club_t = models
    os.makedirs(d, exist_ok=True)
    torch.save(club_v.state_dict(), os.path.join(d, "club_v.pth")); torch.save(club_t.state_dict(), os.path.join(d, "club_t.pth"))
    if opt_c is not None:
        torch.save(opt_c.state_dict(), os.path.join(d, "opt_c.pth"))
    torch.save(enc_v.state_dict(), os.path.join(d, "enc_v.pth")); torch.save(enc_t.state_dict(), os.path.join(d, "enc_t.pth"))
    for k, h in heads.items():
        torch.save(h.state_dict(), os.path.join(d, f"proj_{k}.pth"))
    json.dump(m, open(os.path.join(d, "train_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
