"""Exp93: embeddings of one cohort at the 15 preferences and the centroid for one or several models: h1, h2 (norm 1) and the four heads. float32, for the local machine only (HCP and ABCD never leave it)
    STEER_NEURO_COHORT=hcp|abcd|ukb python3 extract93.py --job <kind>=<checkpoint>=<out.npz> [--job ...]      kind: exp93 | base93 | exp87 (also 87b) | pretrained (checkpoint ignored)"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import net93 as X
from extract_embeddings import PairedInferenceDataset
from paired_dataset import paired_subjects

ap = argparse.ArgumentParser(); ap.add_argument("--job", action="append", required=True); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args(); N = X.N; lams = [tuple(v) for v in N.simplex_grid(4)] + [N.C]; J = []
for q in a.job:
    kind, ck, out = q.split("=", 2)
    if os.path.exists(out): print("exists", out); continue      # noqa: E701,E702
    if kind == "exp93": d = torch.load(ck, map_location="cpu", weights_only=False); m = X.build("cuda", d["args"]["rank"], 0, d["args"]["config"] == "P"); X.load(m, d["m"]); f = lambda x, m=m: X.features(m, x, lams)      # noqa: E701,E702,E731
    elif kind == "base93": import base93 as B; d = torch.load(ck, map_location="cpu", weights_only=False); net = B.Base(d["args"]["method"], 0, "cuda"); net.load_state_dict(d["net"]); net.eval(); f = lambda x, net=net: {k: v[None] for k, v in net.embed(x).items()}      # noqa: E701,E702,E731
    elif kind == "pretrained": m = X.build("cuda"); f = lambda x, m=m: {k: v for k, v in X.features(m, x, [N.C]).items() if k[0] == "h"}      # noqa: E701,E702,E731
    else:
        d = torch.load(ck, map_location="cuda", weights_only=False); M, m = N.build("cuda"); M.load_state_dict(d["model_state_dict"]); M.eval(); nm = d.get("norm", dict(kind="none", fixed={}, table=None))

        def f(x, m=m, nm=nm):
            N.NORM.update(nm); o = {}
            for k in (1, 2): h = N.encode_many(m, k, N.trunk(m[f"enc_m{k}"], x[k]), lams); o[f"h{k}"] = F.normalize(h, dim=-1); o |= {f"{r}{k}": m[f"proj_{r}{k}"](h) for r in "ru"}      # noqa: E701,E702
            return o
    J.append((f, out, {}))
ids = []
if J:
    with torch.no_grad():
        for c, l_, s in DataLoader(PairedInferenceDataset(paired_subjects(limit=a.limit)), batch_size=64, num_workers=a.workers):
            x = {1: c.cuda(), 2: l_.cuda()}; ids += [str(t).replace("sub-", "") for t in s]
            for f, _, o in J: [o.setdefault(k, []).append(v.float().cpu()) for k, v in f(x).items()]      # noqa: E701
    L = np.array(["_".join(f"{x:.2f}" for x in v) for v in lams[:-1]] + ["centroid"])
    for _, out, o in J: os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); np.savez(out + ".tmp.npz", subject=np.array(ids), lam=L, **{k: torch.cat(v, 1).numpy() for k, v in o.items()}); os.replace(out + ".tmp.npz", out); print("saved", out, len(ids), flush=True)      # noqa: E701,E702
