"""Exp88, TriFeature: held-out losses (Exp74 definitions, no weights), raw norm and effective rank at the saved epochs. No training.
    DS=tri STD=pref|fixed|none python3 std88.py run dyn88.py --model 54E@42 --out FILE.npz      -> loss (epochs, [R U1 U2 C], [L_R L_U1 L_U2]), norm and rank (epochs, encoders, [R U1 U2 C])"""
import argparse, os, sys      # noqa: E401

import numpy as np
import torch

p_ = argparse.ArgumentParser(); p_.add_argument("--model", required=True); p_.add_argument("--out", required=True); b_ = p_.parse_args(); c_, sd_ = b_.model.split("@"); H8 = os.path.dirname(os.path.abspath(__file__)); f74 = os.path.join(H8, "..", "exp74_heldout_losses", "loss74.py"); src = open(f74).read(); cut_ = "for name in a.models:"; assert src.count(cut_) == 1
sys.argv = ["loss74.py", "--source", "tri", "--models", b_.model]; g = dict(__name__="loss74_functions", __file__=f74); exec(compile(src.split(cut_)[0], f74, "exec"), g); D, E, C, data, cut, losses, XT, BASE, dev = (g[k] for k in "D E C data cut losses XT BASE dev".split()); import train50 as T50      # noqa: E402,E702
PS = [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.), C]; R_ = os.path.join(BASE, "checkpoints", f"steer_exp50_{'lr_' if c_ == 'A1' else ''}{c_}_s{sd_}", "snapshots"); EP = [e for e in (5, 10, 20, 30, 40, 42, 50, 60, 70, 80, 100, 120, 150, 180, 200) if os.path.isdir(os.path.join(R_, f"ep{e:03d}"))]; o = {k: [] for k in ("loss", "norm", "rank")}
for e in EP:
    m, cfg = XT.W.load(os.path.join(R_, f"ep{e:03d}"), "final", dev); enc = lambda k, x, ps: torch.stack([T50.encode(m, k, x, p) for p in ps]); B = cut("test", 0); X = [data.pair("test", i, D.seed_of(74, 0, t)) for t, i in enumerate(B)]      # noqa: E731
    with torch.no_grad():
        Rs = [losses(enc, m, x, [C], None, True) for x in X[:8]]; s = (E.calibrate([r[2] for r in Rs]), E.calibrate([r[1] for r in Rs])); o["loss"].append(torch.stack([losses(enc, m, x, PS, s)[:, :, 0] for x in X]).mean(0).cpu().numpy()); nr, rk = [], []
        for k in (1, 2):
            z = torch.cat([torch.stack([m[f"enc_m{k}"].pre_norm_mix(x[k][:len(x[k]) // 2], p[0], p[k]) for p in PS]) for x in X[:16]], 1); nr.append(z.double().norm(dim=-1).mean(1).cpu().numpy()); h = torch.cat([enc(k, x[k][:len(x[k]) // 2], PS) for x in X[:16]], 1).double(); q = torch.linalg.svdvals(h - h.mean(1, keepdim=True)); q = q / q.sum(1, keepdim=True); rk.append(torch.exp(-(q * (q + 1e-12).log()).sum(1)).cpu().numpy())
    o["norm"].append(nr); o["rank"].append(rk); print(b_.model, e, o["loss"][-1].round(3).tolist(), "norm at C", [f"{v[3]:.3g}" for v in nr], flush=True)
os.makedirs(os.path.dirname(b_.out), exist_ok=True); np.savez(b_.out, epochs=EP, **{k: np.array(v) for k, v in o.items()}); print("DONE", b_.out)
