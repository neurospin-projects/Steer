"""EXP68B: probes on the representations missing from Exp67/68, same features, probe, subsets and selection.   python3 eval68b.py --model 54E_m025@42 --root <exp68 or exp67 root> --part 0/2 --out <dir>"""
import argparse
import os
import sys
import time

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--root", required=True); ap.add_argument("--part", default="0/1"); ap.add_argument("--out", required=True); a = ap.parse_args(); part, of = map(int, a.part.split("/")); sys.argv = ["eval67.py", "--model", a.model, "--root", a.root, "--track", "none"]; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp67_mmimdb"))
import eval67 as E                                                  # noqa: E402      (loads the data and the feature extraction; computes nothing with track "none")
import torch                                                        # noqa: E402

P = E.P; ALL = list(range(len(E.PREFS))); MINE = ALL[part::of]; E.PREFS = [E.PREFS[i] for i in MINE]; NEW = dict(r1=("r1",), r2=("r2",), u1=("u1",), u2=("u2",), m1=("r1", "u1"), m2=("r2", "u2")); OLD25 = dict(h1=("h1",), h2=("h2",), shared=("r1", "r2"), unique=("u1", "u2"), heads=("r1", "u1", "r2", "u2")); LOW = (.05, .10, 1.0); t0 = time.time(); standard = P.standard


def glob(A):
    """centre, then one scale for all dimensions"""
    mu = A.mean(0); s = (A - mu).pow(2).mean().sqrt().clamp(min=1e-10); return lambda z: (z - mu) / s


def pca(Z, k, d=256):
    A = torch.nn.functional.normalize(Z["train"][k].double(), dim=1); mu = A.mean(0); w, V = torch.linalg.eigh((A - mu).T @ (A - mu)); V = V[:, -d:]; return {s: (torch.nn.functional.normalize(Z[s][k].double(), dim=1) - mu) @ V for s in Z}


def rp(Z, k, d=256):
    g = torch.Generator().manual_seed(68); M = [torch.randn(768, d, generator=g, dtype=torch.double) for _ in range(2)][int(k[1]) - 1].to(E.dev) / d ** .5; return {s: torch.nn.functional.normalize(Z[s][k].double(), dim=1) @ M for s in Z}


def jobs(Z):
    """representation, matrices, budgets, standardisation"""
    J = lambda b: {s: P.join([Z[s][k] for k in b]) for s in Z}; cat = lambda *q: {s: torch.cat([x[s] for x in q], 1) for s in Z}; H = OLD25["heads"]      # noqa: E731
    for r, b in NEW.items(): yield r, J(b), tuple(P.BUDGETS), standard      # noqa: E701
    for r, b in OLD25.items(): yield r, J(b), (.25,), standard      # noqa: E701
    yield "enc_pca512", cat(pca(Z, "h1"), pca(Z, "h2")), LOW, standard; yield "enc_rp512", cat(rp(Z, "h1"), rp(Z, "h2")), LOW, standard      # noqa: E702
    yield "heads_noL2", {s: torch.cat([Z[s][k].double() for k in H], 1) for s in Z}, LOW, standard; yield "enc_global", J(("h1", "h2")), LOW, glob; yield "heads_global", J(H), LOW, glob; yield "check_enc", J(("h1", "h2")), ("check",), standard      # noqa: E702


rows, o, Y, NT = [], {}, E.Y, len(E.D.len["train"]); ix = torch.arange(len(E.C), device=E.dev)
for q_, Z in E.features():
    for r, X, bud, st in jobs(Z):
        P.standard = st
        for fr, ks in ((.05, (0,)),) if bud == ("check",) else [(f, P.BUDGETS[f]) for f in bud]:
            for k in ks:
                i = torch.as_tensor(P.subset(NT, fr, k), device=E.dev); S = P.fit(X["train"][i], Y["train"][:, i], dict(valid=X["valid"], test=X["test"]) if fr == 1 else dict(test=X["test"]), cv=None if fr == 1 else k); ys, ss = (Y["valid"], S["valid"]) if fr == 1 else (Y["train"][:, i], S["cv"]); q = P.ap(ys[:, None], ss); c = q.argmax(1); v, t = ss[ix, c], S["test"][ix, c]; th = P.best_threshold(ys, v)[:, None]; rows.append((MINE[q_], r, fr, k))
                [o.setdefault(n, []).append(z.cpu().numpy()) for n, z in dict(sel_ap=100 * q[ix, c], test_ap=100 * P.ap(Y["test"], t), sel_f1=100 * P.f1(ys, v > th), test_f1=100 * P.f1(Y["test"], t > th), test_auc=100 * P.auroc(Y["test"], t), cost=c).items()]
    print(f"{a.model} part {a.part}: {q_ + 1}/{len(MINE)}, {time.time() - t0:.0f} s", flush=True)
os.makedirs(a.out, exist_ok=True); np.savez_compressed(os.path.join(a.out, f"{a.model}.{part}of{of}.npz"), row_pref=[q[0] for q in rows], row_rep=[q[1] for q in rows], row_frac=[q[2] for q in rows], row_subset=[q[3] for q in rows], classes=E.C, **{k: np.stack(v) for k, v in o.items()}); print("DONE", a.model, a.part, flush=True)
