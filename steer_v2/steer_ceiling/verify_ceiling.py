"""checks: starting weights of S = P; L_R reaches no encoder parameter; the gradient of every other parameter is that of P without L_R on the encoders"""
import sys

import torch

import train_ceiling as S

Y, X = S.Y, S.Y.X; dev = "cuda"; Y.use_plain(True); m = {k: v.double() for k, v in Y.models("P", 42, dev).items()}; n = 8; torch.manual_seed(0); x1, x2 = (torch.randn(2 * n, 3, 224, 224, device=dev, dtype=torch.double) for _ in range(2)); P = {f"{k}.{q}": p for k in X.NETS for q, p in m[k].named_parameters()}; ctx = dict(n=n, rho=0.0, s=None)


def grads(groups, prefs):
    for p in P.values():
        p.grad = None
    X.accumulate(m, groups, prefs, x1, x2, ctx, {}, {}, False, False); return {k: torch.zeros_like(p) if p.grad is None else p.grad.clone() for k, p in P.items()}


a, b = grads(X.free_groups(m), [X.C]), grads(S.specialists(m), [X.C]); acq = X.terms(m, x1, x2, X.C, ctx, False)[0]; bad = []
for i in (1, 2):
    q = [k for k in P if k.startswith(f"enc_m{i}")]; g = torch.autograd.grad(acq[f"U{i}"] / 3, [P[k] for k in q], retain_graph=True, allow_unused=True); d = max(float((b[k] - (0 if t is None else t)).abs().max()) for k, t in zip(q, g)); e = max(float((a[k] - b[k]).abs().max()) for k in q); print(f"encoder {i}: S - gradient of L_U{i}/3 alone {d:.1e} (0 expected); P - S {e:.1e} (not 0 expected)"); bad += [d > 1e-12, e < 1e-9]
h = max(float((a[k] - b[k]).abs().max()) for k in P if k.startswith("proj")); print(f"heads: P - S {h:.1e} (0 expected)"); bad.append(h > 1e-12); print("VERIFY", "FAIL" if any(bad) else "PASS"); sys.exit(any(bad))
