"""Exp53 / Exp58 downstream evaluation of frozen models (EXP58_PROTOCOL.md): every representation x preference x task x labelled subset x C, with 5-fold cross-validation inside the labelled rows. Nothing is selected here; analyze58.py selects.
    python3 eval58.py --dataset humor --models exp58/P exp58/54E exp58/CoMM exp53/vision raw untrained length"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp53_realdata")]
import data53 as D                                                  # noqa: E402
import enc53 as N                                                   # noqa: E402
import obj53 as O                                                   # noqa: E402
import probe53 as PR                                                # noqa: E402
import base58 as BA                                                 # noqa: E402
from train53 import OUT, features                                   # noqa: E402

FRACS = (.01, .05, .1, .25, 1.); REPS = {k: (k,) for k in ("h1", "h2", "r1", "r2", "u1", "u2", "m1", "m2", "cat")} | {"enc": ("h1", "h2"), "heads": ("r1", "u1", "r2", "u2")}
PREFS = {"C": O.C, "R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.)} | {"g" + "_".join(f"{v:g}" for v in g): tuple(g) for g in O.GRID if max(g) < 1}


def representations(model, data, dev):
    """-> {preference: {split: {block: tensor}}}, trained heads"""
    S = D.SPLITS
    if model == "raw":
        q = {s: {f"m{k}": (data.X[s, k] * data.obs[s, k][..., None]).sum(1) / data.obs[s, k].sum(1, keepdim=True).clamp(min=1) for k in (1, 2)} for s in S}; return {"C": {s: v | dict(cat=torch.cat([v["m1"], v["m2"]], 1)) for s, v in q.items()}}, None
    if model == "length":
        return {"C": {s: dict(cat=torch.nn.functional.one_hot(torch.as_tensor(data.len[s], device=dev), 52).double() + 1e-3) for s in S}}, None
    if model == "untrained":
        m = N.make(data, 42, dev, True); N.mode(m, False); return {"C": {s: features(m, data, s, O.C) for s in S}}, ("h1", "h2")
    model, sd = (model.split("@") + ["42"])[:2]; f = os.path.join(OUT, model.split("/")[0], "runs", data.ds, f"{model.split('/', 1)[1]}_s{sd}")      # exp58/P@43 = seed 43
    if os.path.exists(os.path.join(f, "net.pth")):
        c = json.load(open(os.path.join(f, "config.json"))); net = BA.build(c["method"], data, 42, dev); net.load_state_dict(torch.load(os.path.join(f, "net.pth"), map_location=dev, weights_only=True)); return {"C": {s: BA.represent(c["method"], net, data, s) for s in S}}, None
    c = json.load(open(os.path.join(f, "config.json"))); m = N.load(N.make(data, 42, dev, c["plain"]), f); own = {"shared": ("r1", "r2"), "vision": ("u1",), "text": ("u2",)}.get(c["configuration"], N.HEADS); own = {"vision": ("h1",), "text": ("h2",)}.get(c["configuration"], ("h1", "h2")) + own
    return {p: {s: features(m, data, s, lam) for s in S} for p, lam in ({"C": O.C} if c["plain"] else PREFS).items()}, own


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--fracs", nargs="+", type=float, default=FRACS); a = ap.parse_args(); dev = "cuda"; data = D.Real(a.dataset, dev); Y = {s: torch.as_tensor(data.y[s].T, device=dev) for s in D.SPLITS}; g = data.group["train"]; o = os.path.join(OUT, "exp58", "cells", a.dataset); os.makedirs(o, exist_ok=True)
    for name in a.models:
        fp = os.path.join(o, name.replace("/", "__") + ".npz"); t0 = time.time()
        if os.path.exists(fp):
            continue
        R, own = representations(name, data, dev); rows, M, bits = [], {}, []
        for p, Z in R.items():
            for rep, blocks in REPS.items():
                if not set(blocks) <= set(Z["train"]) or (own and not set(blocks) <= set(own)):      # heads that were never trained are not evaluated
                    continue
                X = {s: PR.join([Z[s][b] for b in blocks]) if name != "raw" else torch.cat([Z[s][b] for b in blocks], 1).double() for s in Z}
                for fr in a.fracs:
                    for sub in range(5 if fr < 1 else 1):
                        i = PR.subset(g, fr, sub); q, s = PR.fit_eval(X["train"][i], Y["train"][:, i], {k: (X[k], Y[k]) for k in ("valid", "test")}, group=g[i], cv_seed=sub); rows.append(dict(pref=p, rep=rep, frac=fr, subset=sub, n=len(i), dim=X["train"].shape[1])); bits.append(np.packbits((s["test"] > 0).cpu().numpy(), axis=-1))
                        [M.setdefault(f"{k}_{n}", []).append(v.cpu().numpy().astype(np.float32)) for k in q for n, v in q[k].items()]
        np.savez_compressed(fp + ".tmp.npz", rows=json.dumps(rows), tasks=np.array(data.tasks), bits=np.stack(bits), y=np.packbits(data.y["test"].T.astype(bool), axis=-1), n=len(data.y["test"]), group=data.group["test"], length=data.len["test"], **{k: np.stack(v) for k, v in M.items()}); os.replace(fp + ".tmp.npz", fp); print(f"{a.dataset} {name}: {len(rows)} cells, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
