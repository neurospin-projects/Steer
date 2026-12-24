"""steer_exp50_lr: checks before training: equal starting tensors, equal outputs, routing, learning rates.    python3 steer_v2/steer_exp50_lr/verify50f.py [--seeds 42 43 44]"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train50f as Y                                               # noqa: E402

X = Y.X; dev = "cuda"; bad = []; ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, default=[42]); a = ap.parse_args()


def check(name, ok, info=""):
    print("OK   " if ok else "WRONG", name, info, flush=True); bad.extend([] if ok else [name])


named = lambda m: {f"{k}.{Y.clean(n)}": p for k in X.NETS for n, p in m[k].named_parameters()}      # noqa: E731
for s in a.seeds:
    Y.use_plain(False); M = {c: Y.models(c, s, dev) for c in Y.CONFIG}; N = {c: named(m) for c, m in M.items()}; ref = N["A10"]; base = [k for k in ref if not Y.is_ad(k)]
    check(f"seed {s}: every base and head tensor equal in the five models", set(N["P"]) == set(base) and all(torch.equal(N[c][k], ref[k]) for c in N for k in base), f"{len(base)} tensors, {sum(ref[k].numel() for k in base)} values")
    check(f"seed {s}: every adapter tensor equal in the four conditioned models", all(set(N[c]) == set(ref) and all(torch.equal(N[c][k], ref[k]) for k in ref) for c in ("N10", "A1", "N1")), f"{len(ref) - len(base)} tensors")
    torch.manual_seed(1); x = torch.randn(8, 3, 224, 224, device=dev); d = []
    with torch.no_grad():
        for lam in (X.C, (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)):
            d += [float((M["P"][f"enc_m{k}"](x) - Y.cond_encode(M["A10"], k, x, lam)).abs().max()) for k in (1, 2)]
    check(f"seed {s}: at the start the plain encoder gives the output of the conditioned one at C, R, U1, U2", max(d) < 1e-6, f"{max(d):.1e}")
n, B = 12, X.E.B; x1, x2 = (torch.randn(2 * n, 3, 224, 224, device=dev) for _ in range(2)); ctx = dict(n=n, rho=0.0, s=None); prefs = X.schedule_prefs("palora", X.GRID, 0, 3600); U, G = {}, {}
for c in Y.CONFIG:                                                  # two optimiser steps from the same start
    Y.use_plain(c == "P"); m = Y.models(c, 42, dev); routed, mult = Y.CONFIG[c]; gr = X.T.exclusive_groups(m) if routed else X.free_groups(m); P = named(m)
    want = {"R": ["enc_m1", "enc_m2", "proj_r1", "proj_r2"], "U1": ["enc_m1", "proj_u1"], "U2": ["enc_m2", "proj_u2"]}; off = {"R": ("A_u", "B_u"), "U1": ("A_r", "B_r"), "U2": ("A_r", "B_r")} if routed else {o: () for o in want}
    check(f"{c}: parameters each objective may update", all({id(q) for q in gr[o]} == {id(q) for k, q in P.items() if k.split(".")[0] in want[o] and not any(s in k for s in off[o])} for o in want), "routed" if routed else "no routing")
    opt = torch.optim.AdamW([{"params": [p for k, p in P.items() if not Y.is_ad(k)], "lr": 3e-4}] + ([] if c == "P" else [{"params": [p for k, p in P.items() if Y.is_ad(k)], "lr": 3e-4 * mult}]), weight_decay=1e-4); U[c], G[c] = [], []
    for _ in range(2):
        opt.zero_grad(set_to_none=True); X.accumulate(m, gr, [X.C] if c == "P" else prefs, x1, x2, ctx, {}, {}, False, False); old = {k: p.detach().clone() for k, p in P.items()}; G[c].append({k: p.grad.clone() for k, p in P.items() if p.grad is not None}); s_ = Y.Step(m); opt.step(); up = s_.done(); U[c].append({k: p.detach() - old[k] for k, p in P.items()})
    check(f"{c}: logged update = real update", abs(up["update/M2/conv0/base"] - float(sum((U[c][1][k] ** 2).sum() for k in U[c][1] if k.startswith("enc_m2.features.0.") and not Y.is_ad(k)) ** .5)) < 1e-5 * up["update/M2/conv0/base"] + 1e-9 and all(v == v for v in up.values()))
rel = lambda u, v, ks: max(float((u[k] - v[k]).norm() / (v[k].norm() + 1e-12)) for k in ks)      # noqa: E731
base = [k for k in U["A10"][0] if not Y.is_ad(k)]; Ar = [k for k in U["A10"][0] if "A_r" in k or "A_u" in k]
check("first step: base and heads move identically in the four conditioned models", max(rel(U[c][0], U["A10"][0], base) for c in ("N10", "A1", "N1")) < 1e-3, f"{max(rel(U[c][0], U['A10'][0], base) for c in ('N10', 'A1', 'N1')):.1e}")
check("first step: adapters move 10 times less with x1", max(max(float((10 * U[y][0][k] - U[x][0][k]).norm() / U[x][0][k].norm()) for k in Ar) for x, y in (("A10", "A1"), ("N10", "N1"))) < 1e-3)
e = [k for k in base if k.endswith("weight")]; check("first step: the plain model has the base gradient of the conditioned ones (same total weight of the three objectives)", rel(G["P"][0], G["A10"][0], e) < 1e-2, f"{rel(G['P'][0], G['A10'][0], e):.1e}")
check("second step: routing changes adapter gradients only through the other family", rel(G["N10"][1], G["A10"][1], Ar) > 1e-2)
print("VERIFY", "FAIL: " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
