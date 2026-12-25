"""Exp71 on the real datasets (MM-IMDb): the head penalties of Exp71 on TriFeature, in the trainer of the real datasets. Same formulas, same coefficients rule, same schedule.
penalty        r1, r2: within-group share W/(V+eps);  u1, u2: between-group share B/(V+eps);  each weighted by the preference weight of the objective of its head, as in C1
destination    the parameters of that head only: the penalty is computed on DETACHED encoder outputs, so neither base nor adapters can receive it
coefficient    removal.coefficient (Exp51BAL): 0.5 x median acquisition gradient / median removal gradient on the head, at most x2 per change, at most 10 x the first value; calibration, ramp and refresh at the same updates as the encoder penalty of 54E
The encoder penalty of 54E is off. Method of iso70: single expressions are replaced in memory, the program stops if one is not found exactly once."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "exp70_adapter_removal"))
from iso70 import swap      # noqa: E402

HEADS = ("r1", "r2", "u1", "u2")


def penalties(O, m, H, ix, prefs, ctx):
    """{head: sum over the active preferences of weight x share / number of preferences}"""
    o = {}
    for q in HEADS:
        k = int(q[1]); j = 0 if q[0] == "r" else k; on = [i for i in range(len(prefs)) if prefs[i][j] > 0]
        if on:
            z = m[f"proj_{q}"](H[k].detach()[torch.tensor([ix[k].index(i) for i in on], device=H[k].device)]); V, W, B = O.shares(z, k, dict(ctx, med={f"h{k}": ctx["med"][q]})); w = torch.tensor([float(prefs[i][j]) for i in on], device=V.device, dtype=V.dtype); o[q] = (w * (W if q[0] == "r" else B) / (V + O.Q.EPS)).sum() / len(prefs)
    return o


def install(O, TR):
    def step(m, G, prefs, x, ctx, gam):
        acq, w, H, ix = O.acquisition(m, x, prefs, ctx); L = [(o, G[o], (w[o] * v).sum() / len(prefs)) for o, v in acq.items()]; tot = {}
        if gam:
            L += [(f"P_{q}", list(m[f"proj_{q}"].parameters()), gam[q] * v) for q, v in penalties(O, m, H, ix, prefs, ctx).items() if gam.get(q)]
        for i, (o, ps, l_) in enumerate(L):
            O.add(ps, torch.autograd.grad(l_, ps, retain_graph=i < len(L) - 1, allow_unused=True)); tot[o] = l_.detach()
        return {o: float(v) for o, v in tot.items()}

    def measure(m, x, step_, total, ctx):
        """gradient norms on each head of the preference-weighted acquisition loss and of the penalty, over the preferences of this update"""
        prefs = [tuple(v) for v in O.S.X.schedule_prefs("palora", O.S.GRID, step_, total)]; acq, w, H, ix = O.acquisition(m, x, prefs, ctx); P = penalties(O, m, H, ix, prefs, ctx); o = {}
        for q in HEADS:
            t = "R" if q[0] == "r" else f"U{q[1]}"; ps = list(m[f"proj_{q}"].parameters()); n = lambda l_: float(O.S.gr(l_, ps).norm()); o[q] = dict(acq=n((w[t] * acq[t]).sum() / len(prefs)), rem=n(P[q]))      # noqa: E731
        return o

    O.step = step; TR.MEASURE71 = measure; TR.COEF71 = lambda ms, old, first: O.Q.coefficient([v["acq"] for v in ms], [v["rem"] for v in ms], old, first)
    swap(TR, "main", [("gm={1: [], 2: []}", "gm={q: [] for q in HEADS}"), ('st["med"] = {k: Q.median_sqdist(Z[k][sub]) for k in ("h1", "h2")}', 'st["med"] = {k: Q.median_sqdist(Z[k][sub]) for k in HEADS}'),
                      ('ends = S.endpoints(m, x[1], x[2], ctx); [st["gm"][k].append(ends[k]) for k in (1, 2)]; [st["gm"][k].__delitem__(slice(None, -50)) for k in (1, 2)]', 'ends = MEASURE71(m, x, step, total, ctx); [st["gm"][k].append(ends[k]) for k in HEADS]; [st["gm"][k].__delitem__(slice(None, -50)) for k in HEADS]'),
                      ('for k in (1, 2):\n                        st["gam"][k] = S.gamma(', 'for k in HEADS:\n                        st["gam"][k] = COEF71('), ('(S.residual(m, x[1], x[2], ctx) if gam else {})', '{}'),
                      ('info |= {f"penalty_over_acquisition_base/M{k}_{s}": gam[k] * st["gm"][k][-1][f"pen_{s}"] / (st["gm"][k][-1][f"acq_{s}"] + 1e-12) for k in (1, 2) for s in "RU"} | {f"within_share_{s}/M{k}": st["gm"][k][-1][f"within_{s}"] for k in (1, 2) for s in "RU"}', 'info |= {f"removal_over_acquisition_head/{k}": gam[k] * st["gm"][k][-1]["rem"] / (st["gm"][k][-1]["acq"] + 1e-12) for k in HEADS}')])
