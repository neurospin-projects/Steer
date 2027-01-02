"""Exp93: do the selected preferences keep a pretrained encoder intact? For every model and preference: CKA and displacement of h against the pretrained output, effective size of the adapters, and the scores of h1, h2, each head and the four heads (files of eval93.py)
    python3 preserve93.py --name hybrid --runs hybrid_s42 ... --ckpt <pattern with {s}> --kind exp87|exp93 --out <csv prefix>"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

import net93 as X

ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", default="exp93"); ap.add_argument("--root", required=True); a = ap.parse_args(); N = X.N; R = []


def cka(a_, b):
    a_, b = (torch.as_tensor(q, dtype=torch.float64, device="cuda") for q in (a_, b)); a_, b = a_ - a_.mean(0), b - b.mean(0); return float((a_.T @ b).pow(2).sum() / ((a_.T @ a_).norm() * (b.T @ b).norm() + 1e-30))


P0 = np.load(f"{a.root}/emb/pretrained/hcp.npz")
for run in a.runs:
    z = np.load(f"{a.root}/emb/{run}/hcp.npz"); d = torch.load(a.ckpt.format(s=run.split("_s")[1]), map_location="cuda", weights_only=False)
    if a.kind == "exp87": M, m = N.build("cuda"); M.load_state_dict(d["model_state_dict"])      # noqa: E701,E702
    else: m = X.build("cuda", d["args"]["rank"], 0, d["args"]["config"] == "P"); X.load(m, d["m"])      # noqa: E701
    for j, l_ in enumerate(z["lam"]):
        v = (1 / 3,) * 3 if l_ == "centroid" else tuple(map(float, l_.split("_"))); r = dict(run=run, lam=str(l_), R=v[0], U1=v[1], U2=v[2])
        for k in (1, 2):
            h, h0 = z[f"h{k}"][j], P0[f"h{k}"][0]; r |= {f"cka{k}": cka(h, h0), f"displacement{k}": float(np.linalg.norm(h - h0) / np.linalg.norm(h0)), f"variance{k}": float(1 - (h.mean(0) ** 2).sum())}
            with torch.no_grad(): q = [(float((v[0] * (D := X.deltas(c))[0] + v[k] * D[1]).norm()), float(c.base.weight.norm())) for _, c in X.layers(m[f"enc_m{k}"])]; r[f"rho{k}"] = float(np.mean([x / y for x, y in q])); r[f"rho_max{k}"] = max(x / y for x, y in q)      # noqa: E701,E702
        for t in ("isomap", "cognition", "prematurity"):
            for p in ("heads4", "h1", "h2", "h12", "r1", "u1", "r2", "u2"):
                f = f"{a.root}/eval/{run}__{t}__{p}.npz"; r[f"{t}/{p}"] = float(np.load(f)["scores"][j]) if os.path.exists(f) else np.nan
        R.append(r)
d = pd.DataFrame(R); d.to_csv(f"{a.root}/preserve_{a.name}.csv", index=False); m = d.drop(columns="run").groupby("lam").mean(); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(m[["cka1", "cka2", "displacement1", "displacement2", "rho1", "rho2", "variance1", "variance2", "isomap/heads4", "isomap/h1", "isomap/u1", "isomap/r1", "cognition/heads4", "cognition/h2", "cognition/u2", "cognition/r2", "prematurity/heads4", "prematurity/h1"]].round(3).to_string())
for t, k in (("isomap", 1), ("cognition", 2), ("prematurity", 1), ("prematurity", 2)):
    for p in ("heads4", f"h{k}"): print(f"{t} {p}: rank correlation over the 16 preferences with cka{k}", [round(float(spearmanr(g[f"cka{k}"], g[f"{t}/{p}"])[0]), 2) for _, g in d.groupby("run")], f"with rho{k}", [round(float(spearmanr(g[f"rho{k}"], g[f"{t}/{p}"])[0]), 2) for _, g in d.groupby("run")])      # noqa: E701
