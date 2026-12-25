"""Exp67 secondary tolerance of the protocol: one standard error of the paired AP difference to the best preference (bootstrap over validation films), all labels, joined encoders.   python3 tolerance67.py -> tables/tolerance.md, tolerance.json"""
import collections
import json
import os

import numpy as np
import torch

import regional67 as G

H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, "..", "..", "icml_outputs", "exp67"); J = json.load(open(os.path.join(H, "tables", "exp67.json"))); C = J["classes"]; PF = [tuple(p) for p in J["prefs"]]; S = ("42", "43", "44"); dev = "cuda" if torch.cuda.is_available() else "cpu"; Y = torch.as_tensor(np.load(os.path.join(X, "data", "clean_valid_pooled.npz"))["y"].T.astype(np.float32), device=dev); n = Y.shape[1]; W = torch.as_tensor(np.random.default_rng(0).multinomial(n, np.ones(n) / n, 500).astype(np.float32), device=dev)


def ap(s, y):
    """scores (preferences, films) -> AP under every bootstrap weight (preferences, 501); the last column is the plain AP"""
    w = torch.cat([W, torch.ones(1, n, device=dev)]); o = s.argsort(1, descending=True); out = []
    for i in o: u = w[:, i]; p = u * y[i]; out.append((p * p.cumsum(1) / u.cumsum(1).clamp_min(1e-9)).sum(1) / p.sum(1).clamp_min(1e-9))      # noqa: E701,E702
    return 100 * torch.stack(out)


L = ["# Exp67: regional consensus with the statistical tolerance (secondary, prespecified)", "", "tau = one standard error of the paired difference to the best preference, 500 bootstrap samples of the 2608 validation films, mean over seeds and preferences. All labels.", ""]; out = {}
for m in ("A1", "54E"):
    R = J["res"][f"{m}|100 %"]; V, T = np.array(R["sel"]), np.array(R["test"]); se = np.zeros((3, 23)); err = 0
    for a, s in enumerate(S):
        q = np.load(os.path.join(X, "eval", "B", f"{m}@{s}.npz"))["valid_scores"]
        for t in range(23):
            b = ap(torch.as_tensor(q[:, t], device=dev), Y[t]); err = max(err, float(np.abs(b[:, -1].cpu().numpy() - V[a, :, t]).max())); j = int(V[a, :, t].argmax()); d = (b[j] - b)[:, :-1].std(1).cpu().numpy(); se[a, t] = np.delete(d, j).mean()
    v1 = np.array([R["info"][c]["tau"] for c in C]); st, g, near = [], np.zeros((3, 23)), []
    for t in range(23):
        cv = {s: dict(zip(PF, V[a, :, t])) for a, s in enumerate(S)}; p, i = G.regional(cv, PF, S, float(se[:, t].mean())); st.append(i["state"]); near.append(np.mean(i["near_optimal"]))
        for a, h in enumerate(S):
            o = [s for s in S if s != h]; p, _ = G.regional({s: cv[s] for s in o}, PF, o, float(se[[S.index(s) for s in o], t].mean())); g[a, t] = T[a, PF.index(tuple(p)), t] - T[a, -1, t]
    out[m] = dict(se=se.tolist(), state=st, near=near, gain=g.tolist()); L.append(f"- **{m}**: tolerance {se.mean():.2f} points on average (V1 tolerance {v1.mean():.2f}); near-optimal preferences per seed {np.mean(near):.1f} of 16; states {dict(collections.Counter(st))}; gain over the centroid on the left-out seed {g.mean():+.2f} ({', '.join(f'{x:+.2f}' for x in g.mean(1))}). Check: bootstrap AP without resampling against the stored AP, largest difference {err:.3f}.")
open(os.path.join(H, "tables", "tolerance.md"), "w").write("\n".join(L) + "\n"); json.dump(out, open(os.path.join(H, "tables", "tolerance.json"), "w")); print("\n".join(L[4:]))
