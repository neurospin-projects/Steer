"""Exp43 Stage B: disentangle the unique heads on a FROZEN Stage A model (Trifeature V2, fixed centroid preference).

Trainable: proj_u1, proj_u2 only. Frozen: both encoders (base + every LoRA adapter), proj_r1, proj_r2, every buffer.
Objectives (per step, batch B = 128, the Stage A data pipeline: 9,600 pairs, 2,400 per epoch, mined full-set U1 partners):
  L_U1 = the Exp26/27 unified mined U1 objective (train.unified_u1, form "unified", alpha 1)  on u1 = proj_u1(h1(C))
  L_U2 = SimCLR NT-Xent(u2(a), u2(b))
  D1   = nHSIC(u1(a), sg r2(a)),  D2 = nHSIC(u2(a), sg r1(a))        Gaussian kernels, bandwidths fixed at calibration
  control : L = L_U1 + L_U2                     (D1, D2 logged, never optimised)
  hsic    : L = L_U1 + beta1 (D1 - eps1) + L_U2 + beta2 (D2 - eps2)
            beta_k <- max(0, beta_k + eta_beta (D_k - eps_k)) after every optimiser step (projected dual ascent)
Calibration (label-free, identical in both arms, own RNG stream; at the Stage A weights): n_cal training batches
  sigma_x = median pairwise distance of x over the pooled calibration rows (u1, u2, r1, r2 separately)
  eps_k   = 95th percentile of D_k over shuffled-pair controls (r rows permuted within the batch; n_perm per batch)
Optimiser: AdamW(lr, weight decay 1e-4) on the two unique heads, cosine over the Stage B epochs (the Stage A family).
Both arms: same checkpoint, data order, augmentations, mining, optimiser, schedule, seed and number of updates.
    python3 stage_b.py --stage-a exp29_fixed_exp43A_C_s42 --arm hsic --tb <dir>
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp08_steer_preference"))
import train as T8                                   # noqa: E402  (data classes, unified_u1; module import runs no training)
from common import load, trunk, head, mix, reference_embeddings   # noqa: E402
from pareto_ssl.losses import nt_xent                # noqa: E402
from pareto_ssl.benchmark import set_seed            # noqa: E402
from lib.paths import run_dir                        # noqa: E402
import tb43 as T                                     # noqa: E402
import diag43 as D                                   # noqa: E402

C = (1 / 3, 1 / 3, 1 / 3)
FROZEN = ("enc_m1", "enc_m2", "proj_r1", "proj_r2")


def forward(m, views, xpart, device):
    """Frozen part without graph; unique heads with graph. Returns dict of tensors."""
    (a, b), (c, d) = mix(C)
    with torch.no_grad():
        f1a, f1b, f2a, f2b = (trunk(m[e], v.to(device)) for e, v in
                              (("enc_m1", views[0][0]), ("enc_m1", views[0][1]), ("enc_m2", views[1][0]), ("enc_m2", views[1][1])))
        h1a, h1b, h2a, h2b = head(m["enc_m1"], f1a, a, b), head(m["enc_m1"], f1b, a, b), head(m["enc_m2"], f2a, c, d), head(m["enc_m2"], f2b, c, d)
        hp = head(m["enc_m1"], trunk(m["enc_m1"], xpart.to(device)), a, b) if xpart is not None else None
        r1, r2 = m["proj_r1"](h1a), m["proj_r2"](h2a)
    o = {"h1a": h1a, "h2a": h2a, "r1": r1, "r2": r2,
         "u1_pre": m["proj_u1"].net(h1a), "u1": m["proj_u1"](h1a), "u1b": m["proj_u1"](h1b),
         "u2_pre": m["proj_u2"].net(h2a), "u2": m["proj_u2"](h2a), "u2b": m["proj_u2"](h2b)}
    if hp is not None:
        o["u1p"] = m["proj_u1"](hp)
    return o


def losses(o, has, bidx, pidx, sig):
    l1, ti, tm = T8.unified_u1(o["u1"], o["u1b"], o["u1p"], has, bidx, pidx, "unified", 1.0, None, parts=True)
    l2 = nt_xent(o["u2"], o["u2b"])
    raw1, d1, k1 = T.hsic_terms(o["u1"], o["r2"], sig["u1"], sig["r2"])
    raw2, d2, k2 = T.hsic_terms(o["u2"], o["r1"], sig["u2"], sig["r1"])
    return dict(L_U1=l1, L_U2=l2, D1=d1, D2=d2, raw1=raw1, raw2=raw2, t_inst=ti, t_mined=tm, k1=k1, k2=k2)


@torch.no_grad()
def calibrate(m, ds, device, n_cal, n_perm, seed):
    g = torch.Generator().manual_seed(seed * 1000 + 43)
    dl = DataLoader(ds, batch_size=128, shuffle=True, num_workers=4, drop_last=True, generator=g)
    rows, gp = {k: [] for k in ("u1", "u2", "r1", "r2")}, torch.Generator(device="cpu").manual_seed(seed * 1000 + 44)
    batches = []
    for i, batch in enumerate(dl):
        if i == n_cal:
            break
        views, bidx, xpart, pidx = batch[:4]
        o = forward(m, views, None, device)
        batches.append({k: o[k].detach() for k in ("u1", "u2", "r1", "r2")})
        for k in rows:
            rows[k].append(o[k].detach())
    sig = {k: T.median_sigma(torch.cat(v)) for k, v in rows.items()}
    obs, null = {"U1": [], "U2": []}, {"U1": [], "U2": []}
    for bt in batches:
        for name, (u, r) in (("U1", ("u1", "r2")), ("U2", ("u2", "r1"))):
            obs[name].append(float(T.nhsic(bt[u], bt[r], sig[u], sig[r])))
            for _ in range(n_perm):
                null[name].append(float(T.nhsic(bt[u], bt[r][torch.randperm(len(bt[r]), generator=gp).to(device)], sig[u], sig[r])))
    eps = {k: float(np.percentile(null[k], 95)) for k in null}
    return sig, eps, {"observed_mean": {k: float(np.mean(v)) for k, v in obs.items()}, "observed_sd": {k: float(np.std(v)) for k, v in obs.items()},
                      "null_mean": {k: float(np.mean(v)) for k, v in null.items()}, "null_sd": {k: float(np.std(v)) for k, v in null.items()},
                      "null_q95": eps, "n_cal_batches": len(batches), "n_perm": n_perm, "sigma": sig}


def snapshot(m):
    return {k: {n: t.detach().clone() for n, t in list(m[k].named_parameters()) + list(m[k].named_buffers())} for k in FROZEN}


def frozen_drift(m, snap):
    out = {}
    for k in FROZEN:
        cur = dict(list(m[k].named_parameters()) + list(m[k].named_buffers()))
        out[k] = max((float((cur[n].detach() - t).abs().max()) for n, t in snap[k].items()), default=0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", required=True, help="Stage A run name (checkpoints/<name>)")
    ap.add_argument("--which", default="final")
    ap.add_argument("--arm", choices=["control", "hsic"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eta-beta", type=float, default=0.5)
    ap.add_argument("--n-cal", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=5)
    ap.add_argument("--diag-every", type=int, default=20, help="gradient diagnostics / frozen checks interval (steps)")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--samples-per-epoch", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--extra-train", required=True)
    ap.add_argument("--tb", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-steps", type=int, default=0, help="TEST ONLY: stop after N steps")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device
    set_seed(a.seed)
    ck_a = run_dir("checkpoints", a.stage_a)
    m, cfg = load(str(ck_a), a.which, dev)
    assert cfg["arm"] == "fixed" and tuple(cfg["train_lam"]) == C and cfg["lam_club"] == 0 and cfg["routing"] == "exclusive", "Stage A must be fixed-centroid, CLUB off, exclusive"
    for k, v in m.items():
        v.eval()                                       # no dropout / BatchNorm in this model; eval() also pins any future buffer
        for p in v.parameters():
            p.requires_grad_(k in ("proj_u1", "proj_u2"))
    train_p = [p for k in ("proj_u1", "proj_u2") for p in m[k].parameters()]
    assert {id(p) for v in m.values() for p in v.parameters() if p.requires_grad} == {id(p) for p in train_p}
    name = f"exp43_B{a.arm}{a.tag}_s{a.seed}"
    ck = run_dir("checkpoints", name)
    mine_part = np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]
    ds = T8.MinedExpanded(T8.DATA, a.extra_train, mine_part)
    assert len(ds) == 9600
    val_ds = T8.EvalViews(T8.DATA, T8.N_TRAIN, T8.N_TRAIN + 200)
    sig, eps, cal = calibrate(m, ds, dev, a.n_cal, a.n_perm, a.seed)
    sampler = torch.utils.data.RandomSampler(ds, replacement=False, num_samples=a.samples_per_epoch)
    loader = DataLoader(ds, batch_size=a.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(train_p, lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    tb = T.TB(a.tb, T.LAYOUT_B)
    tb.text("config", json.dumps(dict(vars(a), calibration=cal), indent=1).replace("\n", "  \n"))
    snap = snapshot(m)
    recs = json.load(open(os.path.join(T8.DATA, "metadata.json")))[T8.N_TRAIN:T8.N_TRAIN + 16]
    from PIL import Image
    x1 = torch.stack([T8._EVAL(Image.open(os.path.join(T8.DATA, r["M1_path"])).convert("RGB")) for r in recs]).to(dev)
    x2 = torch.stack([T8._EVAL(Image.open(os.path.join(T8.DATA, r["M2_path"])).convert("RGB")) for r in recs]).to(dev)
    (ra, rb), (rc, rd) = mix(C)
    with torch.no_grad():
        ref0 = (m["proj_r1"](head(m["enc_m1"], trunk(m["enc_m1"], x1), ra, rb)), m["proj_r2"](head(m["enc_m2"], trunk(m["enc_m2"], x2), rc, rd)))
    beta = {"U1": 0.0, "U2": 0.0}
    total = a.epochs * len(loader)
    milestones = {int(round(f * a.epochs)) for f in (0.1, 0.3, 0.5)}
    for k, v in m.items():
        torch.save(v.state_dict(), ck / f"ep000_{k}.pth")
    hist, step, t0, log, sat = [], 0, time.time(), [], {"U1": [], "U2": []}
    stop = False
    for ep in range(1, a.epochs + 1):
        te = time.time()
        for batch in loader:
            ts = time.time()
            views, bidx, xpart, pidx = batch[:4]
            has = (pidx >= 0).to(dev)
            o = forward(m, views, xpart, dev)
            L = losses(o, has, bidx, pidx, sig)
            obj = L["L_U1"] + L["L_U2"]
            if a.arm == "hsic":
                obj = obj + beta["U1"] * (L["D1"] - eps["U1"]) + beta["U2"] * (L["D2"] - eps["U2"])
            sc = {}
            diag = step % a.diag_every == 0
            if diag:                                     # individual objective gradients before accumulation
                prev = [p.detach().clone() for p in train_p]
                for k, lk, dk in (("U1", "L_U1", "D1"), ("U2", "L_U2", "D2")):
                    ps = list(m[f"proj_{k.lower()}"].parameters())
                    gL = torch.autograd.grad(L[lk], ps, retain_graph=True)
                    gD = torch.autograd.grad(L[dk], ps, retain_graph=True)
                    bw = beta[k] if a.arm == "hsic" else 0.0
                    comb = [x + bw * y for x, y in zip(gL, gD)]
                    sc.update({f"grads/contrastive_norm_{k}": T.flat_norm(gL), f"grads/hsic_norm_unweighted_{k}": T.flat_norm(gD),
                               f"grads/hsic_norm_weighted_{k}": bw * T.flat_norm(gD), f"grads/combined_norm_{k}": T.flat_norm(comb),
                               f"grads/rho_{k}": bw * T.flat_norm(gD) / max(T.flat_norm(gL), 1e-20), f"grads/cos_LU_D_{k}": T.flat_cos(gL, gD)})
                    hist.append((k, gL, gD))
            opt.zero_grad(set_to_none=True)
            obj.backward()
            opt.step()
            for k, dk in (("U1", "D1"), ("U2", "D2")):
                v = float(L[dk])
                sat[k].append(v <= eps[k])
                if a.arm == "hsic":
                    beta[k] = max(0.0, beta[k] + a.eta_beta * (v - eps[k]))
            if diag:                                     # effective optimiser update, routing / frozen checks
                upd = [p.detach() - q for p, q in zip(train_p, prev)]
                n1 = len(list(m["proj_u1"].parameters()))
                for (k, gL, gD), u in zip(hist, (upd[:n1], upd[n1:])):
                    sc[f"updates/param_update_norm_{k}"] = T.flat_norm(u)
                    sc[f"updates/cos_update_neg_grad_LU_{k}"] = -T.flat_cos(u, gL)
                    sc[f"updates/cos_update_neg_grad_D_{k}"] = -T.flat_cos(u, gD)
                hist = []
                dr = frozen_drift(m, snap)
                sc.update({f"routing/frozen_maxabs_change_{k}": v for k, v in dr.items()})
                with torch.no_grad():
                    ref = (m["proj_r1"](head(m["enc_m1"], trunk(m["enc_m1"], x1), ra, rb)), m["proj_r2"](head(m["enc_m2"], trunk(m["enc_m2"], x2), rc, rd)))
                sc["routing/shared_reference_drift_r1"] = float((ref[0] - ref0[0]).abs().max())
                sc["routing/shared_reference_drift_r2"] = float((ref[1] - ref0[1]).abs().max())
                sc["routing/max_unintended_grad"] = max(float(p.grad.abs().max()) if p.grad is not None else 0.0
                                                        for k in FROZEN for p in m[k].parameters())
                if max(dr.values()) > 0 or sc["routing/max_unintended_grad"] > 0:
                    raise RuntimeError(f"frozen component changed at step {step}: {dr}")
            if step % a.log_every == 0 or diag:
                w = 50
                sc.update({"losses/L_U1": float(L["L_U1"]), "losses/L_U2": float(L["L_U2"]), "losses/HSIC_U1": float(L["D1"]), "losses/HSIC_U2": float(L["D2"]),
                           "losses/rawHSIC_U1": float(L["raw1"]), "losses/rawHSIC_U2": float(L["raw2"]),
                           "losses/weighted_HSIC_U1": (beta["U1"] if a.arm == "hsic" else 0.0) * float(L["D1"]),
                           "losses/weighted_HSIC_U2": (beta["U2"] if a.arm == "hsic" else 0.0) * float(L["D2"]),
                           "losses/total": float(obj), "losses/contrastive_chance_reference_U1": math.log(3 * a.batch_size - 2),
                           "losses/contrastive_chance_reference_U2": math.log(2 * a.batch_size - 1),
                           "losses/U1_instance_term": float(L["t_inst"]), "losses/U1_mined_term": float(L["t_mined"]),
                           "constraints/epsilon_U1": eps["U1"], "constraints/epsilon_U2": eps["U2"],
                           "constraints/violation_U1": float(L["D1"]) - eps["U1"], "constraints/violation_U2": float(L["D2"]) - eps["U2"],
                           "constraints/beta_U1": beta["U1"], "constraints/beta_U2": beta["U2"],
                           "constraints/satisfaction_rate_U1": float(np.mean(sat["U1"][-w:])), "constraints/satisfaction_rate_U2": float(np.mean(sat["U2"][-w:])),
                           "mining/n_mined_positives": float(has.sum()), "mining/coverage": float(has.float().mean()),
                           "mining/frac_anchors_mined_objective": float(has.float().mean()),
                           "mining/pos_sim_instance": float((o["u1"] * o["u1b"]).sum(1).mean()),
                           "mining/pos_sim_mined": float((o["u1"] * o["u1p"]).sum(1)[has].mean()) if bool(has.any()) else None,
                           "opt/lr": opt.param_groups[0]["lr"], "epoch": ep, "compute/time_per_update_s": time.time() - ts,
                           "compute/samples_per_s": a.batch_size / max(time.time() - ts, 1e-9),
                           "compute/eta_min": (total - step - 1) * (time.time() - t0) / max(step + 1, 1) / 60})
                sc.update({f"kernel_train_U1/{k}": float(v) for k, v in L["k1"].items()})
                sc.update({f"kernel_train_U2/{k}": float(v) for k, v in L["k2"].items()})
                hu1, _ = T.health(o["u1_pre"], o["u1"], o["u1b"]); hu2, _ = T.health(o["u2_pre"], o["u2"], o["u2b"])
                sc.update({f"health_train_u1/{k}": v for k, v in hu1.items()}); sc.update({f"health_train_u2/{k}": v for k, v in hu2.items()})
                sc.update(T.gpu_stats(dev))
                T.finite_or_raise({k: v for k, v in sc.items() if k.startswith(("losses/", "constraints/"))}, f"step {step}")
                tb.scalars(sc, step)
            if step % 20 == 0 and bool(has.any()):
                tb.hist("mining/pos_sim_mined_hist", (o["u1"] * o["u1p"]).sum(1)[has], step)
                tb.hist("mining/pos_sim_instance_hist", (o["u1"] * o["u1b"]).sum(1), step)
            step += 1
            if a.max_steps and step >= a.max_steps:
                stop = True
                break
        sch.step()
        R = D.represent(m, val_ds, dev, C)
        vs, spectra = D.rep_diagnostics(R)                       # independent diagnostic: median-heuristic bandwidths of the data
        vf, _ = D.rep_diagnostics(R, sig=sig)                    # the training kernels
        vs.update({k.replace("dependence/", "dependence_trainkernel/"): v for k, v in vf.items() if k.startswith("dependence/nHSIC")})
        with torch.no_grad():
            vs["val/L_U1_instance_ntxent"] = float(nt_xent(R["u1_a"], R["u1_b"])); vs["val/L_U2"] = float(nt_xent(R["u2_a"], R["u2_b"]))
        vs["compute/epoch_time_s"] = time.time() - te
        tb.scalars(vs, step); tb.epoch(vs, ep)
        if ep % 5 == 0 or ep == 1:
            for k, s in spectra.items():
                tb.hist(f"spectrum/{k}", s, ep)
        tb.w.flush()
        log.append(dict(epoch=ep, step=step, beta=dict(beta), sat_last50={k: float(np.mean(v[-50:])) for k, v in sat.items()}, **{k: v for k, v in vs.items()}))
        json.dump(log, open(ck / "stageB_log.json", "w"))
        if ep in milestones:
            for k, v in m.items():
                torch.save(v.state_dict(), ck / f"ep{ep:03d}_{k}.pth")
        print(f"{name} ep{ep:3d} L_U1 {float(L['L_U1']):.3f} L_U2 {float(L['L_U2']):.3f} D1 {float(L['D1']):.4f}/{eps['U1']:.4f} "
              f"D2 {float(L['D2']):.4f}/{eps['U2']:.4f} beta {beta['U1']:.2f}/{beta['U2']:.2f}  {time.time()-t0:.0f}s", flush=True)
        if stop:
            break
    for k, v in m.items():
        torch.save(v.state_dict(), ck / f"{k}.pth")
    m_eval = {k: v for k, v in m.items()}
    torch.save(reference_embeddings(m_eval, x1, x2), ck / "ref_final.pt")
    c2 = copy.deepcopy(cfg)
    c2.update(name=name, stage_b=dict(vars(a), calibration=cal, final_beta=beta, steps=step, minutes=(time.time() - t0) / 60,
                                      satisfaction_last10pct={k: float(np.mean(v[-max(1, len(v) // 10):])) for k, v in sat.items()}),
              exp43_stage="B", exp43_stage_a=a.stage_a, command=" ".join(sys.argv))
    json.dump(c2, open(ck / "config.json", "w"), indent=2)
    tb.close()
    print(f"-> {ck}")


if __name__ == "__main__":
    main()
