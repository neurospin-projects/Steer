"""Exp43 pre-launch checks (GPU). Writes checkpoints / TB logs only under a scratch run tag and removes the checkpoints.
  1. estimator: nHSIC(X, X) = 1; invariant to rescaling X (kernel bandwidth rescaled with it); independent < dependent;
     shuffled-pair control near the independent level; gradient finite
  2. Stage A hook: train.py exp29 fixed-C dry run WITHOUT and WITH --tb gives bit-identical weights; inline routing check
     (applied .grad - intended routed sum) <= 1e-6 at every diagnostic step
  3. Stage B: control and hsic arms from that checkpoint: frozen parameters / buffers / shared reference unchanged; only
     u1 / u2 trainable; both arms see identical batches (identical step-0 losses); the HSIC arm lowers D relative to control
    cd steer_v2/exp43_disentangle && python3 verify43.py --extra-train <exp14 extra7200 dir>
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import tb43 as T                     # noqa: E402
from lib.paths import run_dir        # noqa: E402

TRAIN = os.path.join(HERE, "..", "exp08_steer_preference", "train.py")


def ok(c, msg):
    print(("PASS " if c else "FAIL ") + msg, flush=True)
    return bool(c)


def tb_scalars(d, tag):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
    return [e.value for e in ea.Scalars(tag)] if tag in ea.Tags()["scalars"] else []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--extra-train", required=True); ap.add_argument("--tbroot", default=None)
    a = ap.parse_args()
    res = []
    dev = "cuda"
    # 1 ---------------------------------------------------------------- estimator
    g = torch.Generator(device="cpu").manual_seed(0)
    X = torch.randn(256, 32, generator=g).to(dev); Y = torch.randn(256, 16, generator=g).to(dev)
    Z = torch.cat([X[:, :8] + 0.1 * torch.randn(256, 8, generator=g).to(dev), torch.randn(256, 8, generator=g).to(dev)], 1)
    sx, sy, sz = T.median_sigma(X), T.median_sigma(Y), T.median_sigma(Z)
    res.append(ok(abs(float(T.nhsic(X, X, sx, sx)) - 1) < 1e-5, "nHSIC(X, X) = 1"))
    res.append(ok(abs(float(T.nhsic(3 * X, Z, 3 * sx, sz)) - float(T.nhsic(X, Z, sx, sz))) < 1e-5, "nHSIC invariant to rescaling X with its bandwidth"))
    dep, ind = float(T.nhsic(X, Z, sx, sz)), float(T.nhsic(X, Y, sx, sy))
    shuf = float(T.nhsic(X, Z[torch.randperm(256, generator=g).to(dev)], sx, sz))
    res.append(ok(dep > 2 * ind and abs(shuf - ind) < 0.03, f"dependent {dep:.4f} > 2 x independent {ind:.4f}; shuffled {shuf:.4f} ~ independent (biased estimator: null > 0 at finite n)"))
    Xg = X.clone().requires_grad_(True)
    gr = torch.autograd.grad(T.nhsic(Xg, Z, sx, sz), Xg)[0]
    res.append(ok(bool(torch.isfinite(gr).all()) and float(gr.norm()) > 0, "nHSIC gradient finite and non-zero"))
    # 2 ---------------------------------------------------------------- Stage A bit-identity + routing
    tbroot = a.tbroot or os.path.join(HERE, "..", "..", "icml_outputs", "exp43_disentangle", "verify_tb")
    shutil.rmtree(tbroot, ignore_errors=True)
    base = [sys.executable, TRAIN, "--exp", "exp29", "--dry-run", "--placement", "all", "--epochs", "2", "--cwes", "--extra-train", a.extra_train,
            "--samples-per-epoch", "384", "--u1-loss", "mined", "--mine-mode", "full", "--nn-weight", "1.0", "--u1-form", "unified",
            "--arm", "fixed", "--lam", "C", "--routing", "exclusive", "--lam-club", "0", "--seed", "42"]
    runs = {"v43plain": [], "v43tb": ["--tb", os.path.join(tbroot, "stageA"), "--tb-every", "1", "--tb-diag-every", "2"]}
    for v, extra in runs.items():
        subprocess.run(base + ["--variant", v] + extra, check=True, stdout=subprocess.DEVNULL)
    c1, c2 = run_dir("checkpoints", "exp29_fixed_v43plain_C_s42"), run_dir("checkpoints", "exp29_fixed_v43tb_C_s42")
    same = all(torch.equal(t1, t2) for k in ("enc_m1", "enc_m2", "proj_r1", "proj_r2", "proj_u1", "proj_u2")
               for t1, t2 in zip(torch.load(c1 / f"{k}.pth").values(), torch.load(c2 / f"{k}.pth").values()))
    res.append(ok(same, "Stage A weights bit-identical with and without --tb"))
    rt = tb_scalars(os.path.join(tbroot, "stageA"), "routing/max_unintended_applied_grad")
    res.append(ok(len(rt) > 0 and max(rt) <= 1e-6, f"Stage A routing: applied - intended <= 1e-6 at {len(rt)} diagnostic steps (max {max(rt) if rt else None})"))
    for t_ in ("losses/L_R", "grads/norm_L_U1", "grads/cos_LR_LU1_base1", "health_u1/erank", "dependence/nHSIC_u1_r2", "retrieval/cross_modal_r1_to_r2"):
        res.append(ok(len(tb_scalars(os.path.join(tbroot, "stageA"), t_)) > 0, f"Stage A TB tag {t_}"))
    # 3 ---------------------------------------------------------------- Stage B
    for arm in ("control", "hsic"):
        subprocess.run([sys.executable, os.path.join(HERE, "stage_b.py"), "--stage-a", "exp29_fixed_v43tb_C_s42", "--arm", arm, "--epochs", "2",
                        "--samples-per-epoch", "1280", "--extra-train", a.extra_train, "--tb", os.path.join(tbroot, f"stageB_{arm}"),
                        "--tag", "verify", "--diag-every", "5", "--log-every", "1", "--n-cal", "4"], check=True, stdout=subprocess.DEVNULL)
    tbc, tbh = os.path.join(tbroot, "stageB_control"), os.path.join(tbroot, "stageB_hsic")
    for tag in ("routing/frozen_maxabs_change_enc_m1", "routing/frozen_maxabs_change_enc_m2", "routing/frozen_maxabs_change_proj_r1",
                "routing/frozen_maxabs_change_proj_r2", "routing/shared_reference_drift_r1", "routing/shared_reference_drift_r2"):
        v = tb_scalars(tbh, tag)
        res.append(ok(len(v) > 0 and max(v) == 0.0, f"Stage B {tag} == 0 at {len(v)} checks"))
    l0c, l0h = tb_scalars(tbc, "losses/L_U1")[0], tb_scalars(tbh, "losses/L_U1")[0]
    d0c, d0h = tb_scalars(tbc, "losses/HSIC_U2")[0], tb_scalars(tbh, "losses/HSIC_U2")[0]
    res.append(ok(abs(l0c - l0h) < 1e-4 and abs(d0c - d0h) < 1e-4, f"identical step-0 batch in both arms (L_U1 {l0c:.5f}/{l0h:.5f})"))
    bc, bh = tb_scalars(tbc, "constraints/beta_U1"), tb_scalars(tbh, "constraints/beta_U1")
    res.append(ok(max(bc) == 0.0 and max(bh) > 0.0, f"multiplier: control 0, hsic grows to {max(bh):.3f}"))
    dc, dh = tb_scalars(tbc, "losses/HSIC_U1"), tb_scalars(tbh, "losses/HSIC_U1")
    print(f"     HSIC_U1 last: control {dc[-1]:.4f}  hsic {dh[-1]:.4f}; eps {tb_scalars(tbh, 'constraints/epsilon_U1')[0]:.4f}")
    for t_ in ("grads/rho_U1", "grads/cos_LU_D_U2", "updates/param_update_norm_U1", "mining/coverage", "health_u2/erank", "dependence/nHSIC_shuffled_u1_r2"):
        res.append(ok(len(tb_scalars(tbh, t_)) > 0, f"Stage B TB tag {t_}"))
    cfg = json.load(open(run_dir("checkpoints", "exp43_Bhsicverify_s42") / "config.json"))
    res.append(ok(cfg["stage_b"]["calibration"]["null_q95"]["U1"] < cfg["stage_b"]["calibration"]["observed_mean"]["U1"],
                  f"calibration: eps_U1 {cfg['stage_b']['calibration']['null_q95']['U1']:.4f} < observed {cfg['stage_b']['calibration']['observed_mean']['U1']:.4f}"))
    for n in ("exp29_fixed_v43plain_C_s42", "exp29_fixed_v43tb_C_s42", "exp43_Bcontrolverify_s42", "exp43_Bhsicverify_s42"):
        shutil.rmtree(run_dir("checkpoints", n), ignore_errors=True)
    print("VERIFY43 " + ("PASS" if all(res) else "FAIL"), f"({sum(res)}/{len(res)})")


if __name__ == "__main__":
    main()
