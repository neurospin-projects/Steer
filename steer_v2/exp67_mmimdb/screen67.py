"""Exp67 initial screening: frozen backbones only, fitted on train, everything reported on VALIDATION (5-fold: the films of dev choose C on four fifths, are scored on the last). The test split is not read.
    python3 screen67.py"""
import json
import os
import sys

import numpy as np
import torch

os.environ.setdefault("OFFICIAL_CODE", "/none"); import data67 as M; import probe67 as P      # noqa: E402,E702
dev = "cuda"; Q = {s: np.load(os.path.join(M.DATA, f"clean_{s}_pooled.npz")) for s in ("train", "valid")}; C = M.meta()["classes"]; Y = {s: torch.as_tensor(Q[s]["y"].T, device=dev) for s in Q}; T = {s: {k: torch.as_tensor(Q[s][k], device=dev) for k in Q[s].files if k[:4] in ("imag", "text")} for s in Q}; sh = {s: torch.as_tensor(np.random.default_rng([5, len(Q[s]["y"])]).permutation(len(Q[s]["y"])), device=dev) for s in Q}
img, txt = ("image_cls",), ("text_mean",); f = torch.as_tensor(np.random.default_rng(9).permutation(len(Q["valid"]["y"])) % 5, device=dev)


def rep(s, a, b, wrong=None):
    return P.join([T[s][k][sh[s]] if wrong == "poster" else T[s][k] for k in a] + [T[s][k][sh[s]] if wrong == "plot" else T[s][k] for k in b])


V = dict(poster=(img, (), None), plot=((), txt, None), both=(img, txt, None), plot_shuffled_poster=(img, txt, "poster"), poster_shuffled_plot=(img, txt, "plot"), poster_clip512=(("image_clip",), (), None), plot_clip512=((), ("text_clip",), None), both_clip512=(("image_clip",), ("text_clip",), None)); res, sc = {}, {}
for fr in (1.0, .10, .05):
    for n, (a, b, w) in V.items():
        if fr < 1 and "512" in n:
            continue
        r = []
        for k in P.BUDGETS[fr]:
            i = P.subset(len(Q["train"]["y"]), fr, k); A = rep("train", a, b, w); s = P.fit(A[i], Y["train"][:, i], dict(v=rep("valid", a, b, w)))["v"]; o = torch.zeros(len(C), s.shape[-1], dtype=s.dtype, device=dev)
            for j in range(5):
                c = P.ap(Y["valid"][:, None, f != j], s[..., f != j]).argmax(1); o[:, f == j] = s[torch.arange(len(C)), c][:, f == j]
            r.append(100 * P.ap(Y["valid"], o)); sc.setdefault((fr, n), []).append(o)
        res[f"{n}|{fr}"] = torch.stack(r).mean(0).cpu().tolist()
        print(fr, n, "mean AP", round(float(np.mean(res[f"{n}|{fr}"])), 1), flush=True)
W = torch.as_tensor(np.random.default_rng(1).integers(0, len(Q["valid"]["y"]), (300, len(Q["valid"]["y"]))), device=dev)      # paired bootstrap over films
for nm, a, b in (("poster_adds", "both", "plot_shuffled_poster"), ("plot_adds", "both", "poster_shuffled_plot"), ("poster_minus_plot", "poster", "plot")):
    u, v = sc[1.0, a][0], sc[1.0, b][0]; d = torch.stack([100 * (P.ap(Y["valid"][:, w], u[:, w]) - P.ap(Y["valid"][:, w], v[:, w])) for w in W]); res[nm] = (100 * (P.ap(Y["valid"], u) - P.ap(Y["valid"], v))).cpu().tolist(); res[nm + "_low"], res[nm + "_high"] = (torch.quantile(d, q, 0).cpu().tolist() for q in (.025, .975))
res["classes"], res["positives"] = C, {s: Q[s]["y"].sum(0).tolist() for s in Q}; os.makedirs(os.path.join(M.HERE, "tables"), exist_ok=True); json.dump(res, open(os.path.join(M.HERE, "tables", "screening.json"), "w")); L = ["# Exp67 screening: frozen CLIP features, average precision (%) on validation, C cross-fitted, test not read", "", "| Genre | Positives in train (validation) | Share | Poster | Plot | Both | Plot + shuffled posters | Poster + shuffled plots | Poster adds [95 %] | Plot adds [95 %] | 5 % labels: poster, plot, both |", "|" + "---|" * 11]
for j in np.argsort(-np.array(res["positives"]["train"])):
    g = lambda k, q=1.0: f"{res[f'{k}|{q}'][j]:.1f}"; e = lambda k: f"{res[k][j]:+.1f} [{res[k + '_low'][j]:+.1f}, {res[k + '_high'][j]:+.1f}]"; L.append(f"| {C[j]} | {res['positives']['train'][j]} ({res['positives']['valid'][j]}) | {100 * res['positives']['train'][j] / len(Q['train']['y']):.1f} % | {g('poster')} | {g('plot')} | {g('both')} | {g('plot_shuffled_poster')} | {g('poster_shuffled_plot')} | {e('poster_adds')} | {e('plot_adds')} | {g('poster', .05)}, {g('plot', .05)}, {g('both', .05)}{' (fewer than 20 positives)' if .05 * res['positives']['train'][j] < 20 else ''} |")      # noqa: E731
open(os.path.join(M.HERE, "tables", "screening.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L[2:]))
