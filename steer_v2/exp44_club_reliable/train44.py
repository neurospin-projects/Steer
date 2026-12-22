"""Exp44: reliability-gated cross-modal CLUB on the FROZEN Exp27 STEER V2.0 checkpoint (seed 42), preference fixed at the centroid.

Trainable: proj_u1, proj_u2 (and the Exp44 CLUB critics, only in their own fitting phases). Frozen: both encoders (base + every
LoRA adapter), proj_r1, proj_r2, the Exp27 own-modal critics (unused). Checked every block (drift = 0 or the run aborts).
Unique objectives (unchanged Exp27, centroid): L_U1 = unified mined U1 (train.unified_u1, "unified", alpha 1); L_U2 = NT-Xent.
Cross-modal CLUB (critic = factorcl.CLUBInfoNCECritic, Adam 1e-4 constant):  C12 = CLUB(u1, sg r2),  C21 = CLUB(u2, sg r1);
penalty = clamp(C, min=0) (Exp27 convention), signed estimate logged.
  control : g = g_SSL                                      (critics still fitted and gated: diagnostic only)
  club    : g = g_SSL + alpha g_CLUB,  alpha = min(beta, 0.5 ||g_SSL|| / (||g_CLUB|| + delta)),  beta = 0.5   (per unique head, Exp39 cap)
Schedule: initial critic fit (main + 2 independent reference critics per direction, until the gate passes), then blocks of
`block` head updates; after each block the critic inputs are recomputed at the current heads, the references are warm-refitted to
convergence, and the main critic is refreshed until the gate passes (or the prespecified budget is exhausted -> stop + report).
Every `fresh_every` refreshes a reference critic is refitted from scratch and its agreement with the warm references logged.
Gate: A) held-out InfoNCE loss of the main critic within 0.1 nats of the best converged reference; B) gradient agreement with
EVERY reference (cos >= 0.7 on d/du and on the induced unique-head parameter gradient; norm ratios in [0.5, 2]).
The references must agree with each other (same thresholds); otherwise: critic-reliability failure (stop + report).
No factor label is read by this script.
    python3 train44.py --arm club --extra-train <dir> --tb <dir>
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp43_disentangle")]
import train as T8                                   # noqa: E402
from common import load, trunk, head, mix, reference_embeddings   # noqa: E402
from pareto_ssl.losses import nt_xent                # noqa: E402
from pareto_ssl.benchmark import set_seed            # noqa: E402
from lib.paths import run_dir                        # noqa: E402
import tb43 as T                                     # noqa: E402
import diag43 as D                                   # noqa: E402
from stage_b import forward                          # noqa: E402  (frozen part without graph, unique heads with graph; centroid)
import critic44 as K                                 # noqa: E402

C = (1 / 3, 1 / 3, 1 / 3)
FROZEN = ("enc_m1", "enc_m2", "proj_r1", "proj_r2", "club_1", "club_2")
HEADS = {"U1": ("proj_u1", "12", "L_U1"), "U2": ("proj_u2", "21", "L_U2")}
LAYOUT = {"Critic reliability": {
    "val loss main vs reference (12)": ["Multiline", ["critic12/val_loss_main", "critic12/val_loss_ref_best"]],
    "val loss main vs reference (21)": ["Multiline", ["critic21/val_loss_main", "critic21/val_loss_ref_best"]],
    "gradient cosine (param)": ["Multiline", ["critic12/cos_param", "critic21/cos_param"]],
    "gradient norm ratio (param)": ["Multiline", ["critic12/ratio_param", "critic21/ratio_param"]],
    "gate": ["Multiline", ["critic12/gate", "critic21/gate"]],
    "updates per refresh": ["Multiline", ["critic12/updates_this_refresh", "critic21/updates_this_refresh"]]},
    "CLUB optimisation": {
    "signed CLUB (training batch)": ["Multiline", ["club/C12_signed", "club/C21_signed"]],
    "effective alpha vs beta": ["Multiline", ["club/alpha_U1", "club/alpha_U2", "club/beta"]],
    "CLUB/SSL grad ratio before cap": ["Multiline", ["grads/ratio_before_cap_U1", "grads/ratio_before_cap_U2"]],
    "CLUB/SSL grad ratio after cap": ["Multiline", ["grads/ratio_after_cap_U1", "grads/ratio_after_cap_U2"]],
    "cos(g_SSL, g_CLUB)": ["Multiline", ["grads/cos_ssl_club_U1", "grads/cos_ssl_club_U2"]]},
    "Losses": {"SSL": ["Multiline", ["losses/L_U1", "losses/L_U2"]]}}


@torch.no_grad()
def build_pool(m, ds, device, passes, val_pairs, batch, seed):
    """Frozen h and r on `passes` augmented passes over the 9,600 training pairs (view a of each modality), own RNG."""
    g = torch.Generator().manual_seed(seed * 1000 + 441)
    (a, b), (c, d) = mix(C)
    H1, H2, R1, R2, I = [], [], [], [], []
    for _ in range(passes):
        dl = DataLoader(ds, batch_size=256, shuffle=True, num_workers=6, generator=g)
        for batch_ in dl:
            views, bidx = batch_[0], batch_[1]
            h1 = head(m["enc_m1"], trunk(m["enc_m1"], views[0][0].to(device)), a, b)
            h2 = head(m["enc_m2"], trunk(m["enc_m2"], views[1][0].to(device)), c, d)
            H1.append(h1); H2.append(h2); R1.append(m["proj_r1"](h1)); R2.append(m["proj_r2"](h2)); I.append(bidx.to(device))
    return K.Pool(torch.cat(H1), torch.cat(H2), torch.cat(R1), torch.cat(R2), torch.cat(I), val_pairs, batch, seed * 1000 + 442)


class CriticSet:
    """Main critic + 2 independent reference critics for one direction."""
    def __init__(self, d, dim, seed, device):
        self.d = d
        self.main, self.opt = K.new_critic(dim, dim, seed * 100 + 1, device)
        self.refs = [K.new_critic(dim, dim, seed * 100 + 2 + j, device) for j in range(2)]
        self.n_fresh = 0
        self.seed, self.dim, self.device = seed, dim, device


def fit_refs(cs, m, pool, max_updates):
    out = []
    for c, o in cs.refs:
        conv, n, best, _ = K.fit_converged(c, o, pool, cs.d, max_updates)
        out.append((conv, n, best))
    agree = K.agreement(cs.refs[0][0], cs.refs[1][0], m, pool, cs.d)
    return out, agree


def refresh_main(cs, m, pool, max_updates, chunk):
    n = 0
    ok, g = K.gate(cs.main, [r for r, _ in cs.refs], m, pool, cs.d)
    while not ok and n < max_updates:
        for _ in range(chunk):
            K.critic_update(cs.main, cs.opt, pool, cs.d)
        n += chunk
        ok, g = K.gate(cs.main, [r for r, _ in cs.refs], m, pool, cs.d)
    return ok, n, g


def critic_phase(crit, m, pool, tb, step, a, initial, refresh_idx, status):
    """Refit references (warm) to convergence, check their mutual agreement, refresh the main critic until the gate passes."""
    sc, t0 = {}, time.time()
    pool.refresh_u(m)
    ok_all = True
    for d, cs in crit.items():
        p = f"critic{d}/"
        refs, ag = fit_refs(cs, m, pool, a.ref_budget_init if initial else a.ref_budget)
        sc.update({p + "ref_converged": float(all(r[0] for r in refs)), p + "ref_updates": float(sum(r[1] for r in refs)),
                   p + "ref_agreement_cos_u": ag["cos_u"], p + "ref_agreement_cos_param": ag["cos_param"],
                   p + "ref_agreement_ratio_param": ag["ratio_param"], p + "ref_agreement_ok": float(K.agree_ok(ag)),
                   p + "ref_near_zero_batches": float(ag["n_near_zero"])})
        if not K.agree_ok(ag):
            status["failure"] = f"references disagree, direction {d}, refresh {refresh_idx}: {ag}"
            ok_all = False
        if a.fresh_every and not initial and refresh_idx % a.fresh_every == 0:      # periodic fresh refit of a reference
            cs.n_fresh += 1
            fc, fo = K.new_critic(cs.dim, cs.dim, cs.seed * 100 + 50 + cs.n_fresh, cs.device)
            conv, nf, best, _ = K.fit_converged(fc, fo, pool, d, a.ref_budget_init)
            fa = [K.agreement(fc, r, m, pool, d) for r, _ in cs.refs]
            sc.update({p + "fresh_ref_converged": float(conv), p + "fresh_ref_updates": float(nf),
                       p + "fresh_vs_warm_cos_param": float(np.mean([x["cos_param"] for x in fa])),
                       p + "fresh_vs_warm_ok": float(all(K.agree_ok(x) for x in fa)),
                       p + "fresh_ref_val_loss": best})
            if not all(K.agree_ok(x) for x in fa):       # warm references drifted: replace the worse-agreeing one by the fresh refit
                j = int(np.argmin([x["cos_param"] for x in fa])); cs.refs[j] = (fc, fo)
                status["fresh_replacements"] = status.get("fresh_replacements", 0) + 1
        ok, n, g = refresh_main(cs, m, pool, a.main_budget_init if initial else a.main_budget, a.critic_chunk)
        sc.update({p + "gate": float(ok), p + "updates_this_refresh": float(n), p + "val_loss_main": g["val_main"],
                   p + "val_loss_ref_best": g["val_ref_best"], p + "val_loss_gap": g["val_gap"], p + "criterion_A": g["A"],
                   p + "criterion_B": g["B"], p + "cos_u": g["cos_u"], p + "cos_param": g["cos_param"], p + "ratio_u": g["ratio_u"],
                   p + "ratio_param": g["ratio_param"], p + "near_zero_batches": float(g["n_near_zero"]),
                   p + "infonce_floor_reference": K.nats_floor(pool.batch)})
        cv, neg = K.club_val(cs.main, pool, d)
        sc.update({p + "club_signed_val_main": cv, p + "club_negative_batch_frac": neg,
                   p + "club_signed_val_ref": float(np.mean([K.club_val(r, pool, d)[0] for r, _ in cs.refs])),
                   p + "auc_main_diagnostic": K.auc(cs.main, pool, d)})
        status.setdefault("updates", {}).setdefault(d, []).append(n)
        if not ok:
            ok_all = False
            status["failure"] = status.get("failure") or f"main critic gate not recovered within budget, direction {d}, refresh {refresh_idx}: {g}"
    sc["compute/critic_phase_time_s"] = time.time() - t0
    sc["compute/initial_critic_fit_time_s" if initial else "compute/critic_refresh_time_s"] = time.time() - t0
    tb.scalars(sc, step)
    return ok_all, sc


def snapshot(m):
    return {k: {n: t.detach().clone() for n, t in list(m[k].named_parameters()) + list(m[k].named_buffers())} for k in FROZEN}


def frozen_drift(m, snap):
    return {k: max((float((dict(list(m[k].named_parameters()) + list(m[k].named_buffers()))[n].detach() - t).abs().max())
                    for n, t in snap[k].items()), default=0.0) for k in FROZEN}


def save(m, crit, ck, prefix):
    for k, v in m.items():
        torch.save(v.state_dict(), ck / f"{prefix}{k}.pth")
    for d, cs in crit.items():
        torch.save(cs.main.state_dict(), ck / f"{prefix}critic44_main_{d}.pth")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="exp27_cond_d9600unifullexcl_s42", help="Exp27 STEER V2.0 checkpoint (seed 42)")
    ap.add_argument("--arm", choices=["control", "club"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=300, help="unique-head updates (pilot 300)")
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--beta", type=float, default=0.5); ap.add_argument("--cap", type=float, default=0.5); ap.add_argument("--delta", type=float, default=1e-8)
    ap.add_argument("--lr", type=float, default=3e-4, help="unique heads: AdamW, constant (identical in both arms)")
    ap.add_argument("--pool-passes", type=int, default=2); ap.add_argument("--val-pairs", type=int, default=1280)
    ap.add_argument("--ref-budget-init", type=int, default=30000); ap.add_argument("--main-budget-init", type=int, default=30000)
    ap.add_argument("--ref-budget", type=int, default=3000); ap.add_argument("--main-budget", type=int, default=3000)
    ap.add_argument("--critic-chunk", type=int, default=25); ap.add_argument("--fresh-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=30); ap.add_argument("--snap-steps", default="30,90,150")
    ap.add_argument("--batch-size", type=int, default=128); ap.add_argument("--samples-per-epoch", type=int, default=2400)
    ap.add_argument("--extra-train", required=True); ap.add_argument("--tb", required=True); ap.add_argument("--tag", default="")
    ap.add_argument("--small-pool", type=int, default=0, help="TEST ONLY: truncate the dataset for the critic pool")
    ap.add_argument("--test-thresholds", default="", help="TEST ONLY: cos_min,ratio_lo,ratio_hi,loss_tol (never in Jean-Zay runs)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.test_thresholds:
        K.COS_MIN, K.RATIO_LO, K.RATIO_HI, K.LOSS_TOL = (float(x) for x in a.test_thresholds.split(","))
    dev, t_start = a.device, time.time()
    set_seed(a.seed)
    m, cfg = load(str(run_dir("checkpoints", a.start)), "final", dev)
    assert cfg["arm"] == "cond" and cfg["routing"] == "exclusive" and cfg["u1_form"] == "unified" and cfg["lam_club"] == 0.5 \
        and cfg["seed"] == a.seed, "Exp44 starts from the Exp27 STEER V2.0 conditional checkpoint (unified U1, exclusive, CLUB 0.5)"
    for k, v in m.items():
        v.eval()
        for p in v.parameters():
            p.requires_grad_(k in ("proj_u1", "proj_u2"))
    train_p = {k: list(m[h].parameters()) for k, (h, _, _) in HEADS.items()}
    assert {id(p) for v in m.values() for p in v.parameters() if p.requires_grad} == {id(p) for v in train_p.values() for p in v}
    name = f"exp44_{a.arm}{a.tag}_s{a.seed}"
    ck = run_dir("checkpoints", name)
    mine_part = np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]
    ds = T8.MinedExpanded(T8.DATA, a.extra_train, mine_part)
    assert len(ds) == 9600
    val_ds = T8.EvalViews(T8.DATA, T8.N_TRAIN, T8.N_TRAIN + 200)
    tb = T.TB(a.tb, LAYOUT)
    tb.text("config", json.dumps(vars(a), indent=1).replace("\n", "  \n"))
    snap = snapshot(m)
    # ---- critic pool (label-free; held-out pairs for critic validation), identical in both arms
    gv = torch.Generator().manual_seed(a.seed * 1000 + 440)
    val_pairs = torch.randperm(9600, generator=gv)[:a.val_pairs]
    pds = torch.utils.data.Subset(ds, list(range(a.small_pool))) if a.small_pool else ds
    t0 = time.time()
    pool = build_pool(m, pds, dev, a.pool_passes, val_pairs, a.batch_size, a.seed)
    t_pool = time.time() - t0
    crit = {d: CriticSet(d, cfg.get("proj_dim", 256), a.seed, dev) for d in K.DIRS}
    status = {}
    save(m, crit, ck, "s000_")
    ok, sc0 = critic_phase(crit, m, pool, tb, 0, a, True, 0, status)
    for d in crit:                                     # initial reliability report (real Exp27 representations)
        p_ = f"critic{d}/"
        print(f"INITIAL {d}: ref val {sc0[p_ + 'val_loss_ref_best']:.4f} (refs converged {sc0[p_ + 'ref_converged']:.0f}, {sc0[p_ + 'ref_updates']:.0f} upd) | "
              f"ref-vs-ref cos_u(tan) {sc0[p_ + 'ref_agreement_cos_u']:.3f} cos_param {sc0[p_ + 'ref_agreement_cos_param']:.3f} "
              f"ratio_param {sc0[p_ + 'ref_agreement_ratio_param']:.3f} ok {sc0[p_ + 'ref_agreement_ok']:.0f} | main val {sc0[p_ + 'val_loss_main']:.4f} "
              f"cos_u {sc0[p_ + 'cos_u']:.3f} cos_param {sc0[p_ + 'cos_param']:.3f} ratio_u {sc0[p_ + 'ratio_u']:.3f} ratio_param {sc0[p_ + 'ratio_param']:.3f} "
              f"gate {sc0[p_ + 'gate']:.0f} after {sc0[p_ + 'updates_this_refresh']:.0f} upd | signed CLUB {sc0[p_ + 'club_signed_val_main']:.3f} AUC {sc0[p_ + 'auc_main_diagnostic']:.3f}", flush=True)
    print(f"INITIAL GATE {'PASS' if ok else 'FAIL'}: {status.get('failure', '')}", flush=True)
    tb.scalars({"compute/pool_build_time_s": t_pool, "compute/pool_rows": float(len(pool.tr) + sum(len(b) for b in pool.val_batches)),
                "compute/critic_val_batches": float(len(pool.val_batches))}, 0)
    for d, cs in crit.items():
        for c, o in cs.refs:
            for p in c.parameters():
                p.requires_grad_(False)
    # ---- unique-head data: own generators (identical batches / augmentations in both arms, independent of critic work)
    gs, gl = torch.Generator().manual_seed(a.seed * 1000 + 443), torch.Generator().manual_seed(a.seed * 1000 + 444)
    sampler = torch.utils.data.RandomSampler(ds, replacement=False, num_samples=a.samples_per_epoch, generator=gs)
    loader = DataLoader(ds, batch_size=a.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True, generator=gl)
    opt = torch.optim.AdamW([p for v in train_p.values() for p in v], lr=a.lr, weight_decay=1e-4)
    recs = json.load(open(os.path.join(T8.DATA, "metadata.json")))[T8.N_TRAIN:T8.N_TRAIN + 16]
    from PIL import Image
    x1 = torch.stack([T8._EVAL(Image.open(os.path.join(T8.DATA, r["M1_path"])).convert("RGB")) for r in recs]).to(dev)
    x2 = torch.stack([T8._EVAL(Image.open(os.path.join(T8.DATA, r["M2_path"])).convert("RGB")) for r in recs]).to(dev)
    snaps = {int(s) for s in a.snap_steps.split(",") if s}
    log, step, refresh, t_head, t_val = [], 0, 0, 0.0, 0.0

    def evaluate(step_):
        nonlocal t_val
        tv = time.time()
        R = D.represent(m, val_ds, dev, C)
        vs, spectra = D.rep_diagnostics(R)
        with torch.no_grad():
            vs["val/L_U1_instance_ntxent"] = float(nt_xent(R["u1_a"], R["u1_b"])); vs["val/L_U2"] = float(nt_xent(R["u2_a"], R["u2_b"]))
            for k in ("u1", "u2"):
                vs[f"health_{k}/per_dim_variance_min"] = float(R[f"{k}_a"].var(0).min())
                vs[f"health_{k}/per_dim_variance_median"] = float(R[f"{k}_a"].var(0).median())
        t_val += time.time() - tv
        vs["compute/validation_time_s_total"] = t_val
        tb.scalars(vs, step_)
        for k_, s_ in spectra.items():
            tb.hist(f"spectrum/{k_}", s_, step_)
        log.append(dict(step=step_, **vs))
        json.dump(dict(log=log, status=status), open(ck / "train44_log.json", "w"))

    evaluate(0)
    done = not ok and a.arm == "club"                  # club arm: no information removal without a passed gate
    if not ok:
        status["stopped_at_step"] = 0
    while not done:
        for batch in loader:
            ts = time.time()
            views, bidx, xpart, pidx = batch[:4]
            has = (pidx >= 0).to(dev)
            o = forward(m, views, xpart, dev)
            L = {"L_U1": T8.unified_u1(o["u1"], o["u1b"], o["u1p"], has, bidx, pidx, "unified", 1.0, None, parts=True)[0],
                 "L_U2": nt_xent(o["u2"], o["u2b"])}
            for cs in crit.values():
                for p in cs.main.parameters():
                    p.requires_grad_(False)
            cl = {"U1": crit["12"].main(o["u1"], o["r2"].detach()), "U2": crit["21"].main(o["u2"], o["r1"].detach())}
            sc = {}
            for k, (h, d, lk) in HEADS.items():
                ps = train_p[k]
                gS = torch.autograd.grad(L[lk], ps, retain_graph=True)
                pen = torch.clamp(cl[k], min=0.0)
                gC = torch.autograd.grad(pen, ps, retain_graph=True, allow_unused=True)
                gC = [torch.zeros_like(p) if g is None else g for g, p in zip(gC, ps)]
                nS, nC = T.flat_norm(gS), T.flat_norm(gC)
                alpha = min(a.beta, a.cap * nS / (nC + a.delta)) if a.arm == "club" else 0.0
                for p, x, y in zip(ps, gS, gC):
                    p.grad = x + alpha * y
                sc.update({f"club/C{d}_signed": float(cl[k]), f"club/C{d}_penalty_clamped": float(pen),
                           f"club/C{d}_is_clamped": float(float(cl[k]) < 0), f"club/alpha_{k}": alpha,
                           f"grads/ssl_norm_{k}": nS, f"grads/club_norm_raw_{k}": nC, f"grads/club_norm_weighted_{k}": alpha * nC,
                           f"grads/ratio_before_cap_{k}": a.beta * nC / max(nS, 1e-20), f"grads/ratio_after_cap_{k}": alpha * nC / max(nS, 1e-20),
                           f"grads/cos_ssl_club_{k}": T.flat_cos(gS, gC) if nC > 0 else None, f"grads/cap_active_{k}": float(a.arm == "club" and alpha < a.beta)})
            prev = [p.detach().clone() for v in train_p.values() for p in v]
            opt.step(); opt.zero_grad(set_to_none=True)
            upd = [p.detach() - q for p, q in zip([p for v in train_p.values() for p in v], prev)]
            n1 = len(train_p["U1"])
            sc.update({"updates/param_update_norm_U1": T.flat_norm(upd[:n1]), "updates/param_update_norm_U2": T.flat_norm(upd[n1:]),
                       "losses/L_U1": float(L["L_U1"]), "losses/L_U2": float(L["L_U2"]), "club/beta": a.beta if a.arm == "club" else 0.0,
                       "mining/coverage": float(has.float().mean()), "opt/lr": opt.param_groups[0]["lr"]})
            hu1, _ = T.health(o["u1_pre"], o["u1"], o["u1b"]); hu2, _ = T.health(o["u2_pre"], o["u2"], o["u2b"])
            sc.update({f"health_train_u1/{k}": v for k, v in hu1.items()}); sc.update({f"health_train_u2/{k}": v for k, v in hu2.items()})
            t_head += time.time() - ts
            sc["compute/head_update_time_s"] = time.time() - ts; sc["compute/head_update_time_s_total"] = t_head
            sc["compute/wall_time_min"] = (time.time() - t_start) / 60
            sc.update(T.gpu_stats(dev))
            T.finite_or_raise({k: v for k, v in sc.items() if k.startswith(("losses/", "club/", "grads/")) and v is not None}, f"step {step}")
            step += 1
            tb.scalars(sc, step)
            if step % a.block == 0:                    # block end: freeze heads, frozen checks, critic refresh
                dr = frozen_drift(m, snap)
                tb.scalars({f"routing/frozen_maxabs_change_{k}": v for k, v in dr.items()} |
                           {"routing/max_unintended_grad": max(float(p.grad.abs().max()) if p.grad is not None else 0.0
                                                                for k in FROZEN for p in m[k].parameters())}, step)
                if max(dr.values()) > 0:
                    raise RuntimeError(f"frozen component changed at step {step}: {dr}")
                refresh += 1
                for cs in crit.values():
                    for p in cs.main.parameters():
                        p.requires_grad_(True)
                    for c_, _ in cs.refs:
                        for p in c_.parameters():
                            p.requires_grad_(True)
                ok, _ = critic_phase(crit, m, pool, tb, step, a, False, refresh, status)
                for cs in crit.values():
                    for c_, _ in cs.refs:
                        for p in c_.parameters():
                            p.requires_grad_(False)
                if not ok and a.arm == "club":
                    status["stopped_at_step"] = step
                    done = True
            if step % a.eval_every == 0 or step == a.steps or done:
                evaluate(step)
            if step in snaps:
                save(m, crit, ck, f"s{step:03d}_")
            if step >= a.steps or done:
                done = True
                break
        tb.w.flush()
    save(m, crit, ck, "")
    torch.save(reference_embeddings(m, x1, x2), ck / "ref_final.pt")
    upd = status.get("updates", {})
    c2 = copy.deepcopy(cfg)
    c2.update(name=name, exp44=dict(vars(a), steps_done=step, refreshes=refresh, status={k: v for k, v in status.items() if k != "updates"},
                                    critic_updates_per_refresh={d: dict(initial=v[0], mean=float(np.mean(v[1:])) if len(v) > 1 else None,
                                                                        max=int(max(v[1:])) if len(v) > 1 else None, all=v) for d, v in upd.items()},
                                    minutes=dict(total=(time.time() - t_start) / 60, pool=t_pool / 60, head_updates=t_head / 60, validation=t_val / 60)),
              exp44_start=a.start, command=" ".join(sys.argv))
    json.dump(c2, open(ck / "config.json", "w"), indent=2)
    json.dump(dict(log=log, status=status), open(ck / "train44_log.json", "w"))
    tb.close()
    print(f"{name}: {step} head updates, {refresh} refreshes, status {status.get('failure', 'ok')}, {(time.time() - t_start) / 60:.1f} min -> {ck}")


if __name__ == "__main__":
    main()
