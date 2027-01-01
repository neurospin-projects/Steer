"""Exp87: embeddings of one cohort at the 15 preferences of V1, and at the centroid, for one checkpoint (V1 format).
v1     : the read-out of V1 ("dim": 64 values shared between R, U folding and U tractography in proportion to the preference), same function
heads4 : [r1, u1, r2, u2], the primary representation of STEER V2 (256 values), secondary here
    STEER_NEURO_COHORT=hcp|abcd python3 extract87.py --ckpt <steer_neuro_final.pt> --out <file.npz>"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import net87 as N
from extract_embeddings import PairedInferenceDataset, load_model
from paired_dataset import paired_subjects

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
q = torch.load(a.ckpt, map_location="cuda", weights_only=False)
if "norm" in q: M, m = N.build("cuda", top=q["args"]["top"]); M.load_state_dict(q["model_state_dict"]); M.eval(); N.NORM.update(q["norm"])      # noqa: E701,E702
else: M, _ = load_model(a.ckpt, "cuda"); m = N.view(M)      # noqa: E701,E702
lams = [tuple(v) for v in N.simplex_grid(4)] + [N.C]; subs = paired_subjects(limit=a.limit); Z1, Z4, ids = [], [], []
with torch.no_grad():
    for c, l_, s in DataLoader(PairedInferenceDataset(subs), batch_size=64, num_workers=a.workers):
        b = N.blocks(m, {1: N.trunk(m["enc_m1"], c.cuda()), 2: N.trunk(m["enc_m2"], l_.cuda())}, lams); r = F.normalize(.5 * (b["r1"] + b["r2"]), dim=-1); ids += list(s)
        Z1.append(torch.stack([N.dim_readout([r[j], b["u1"][j], b["u2"][j]], list(v), 64) for j, v in enumerate(lams)], 1).cpu()); Z4.append(torch.cat([b[q] for q in ("r1", "u1", "r2", "u2")], -1).transpose(0, 1).cpu())
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); np.savez(a.out, subject=np.array([s.replace("sub-", "") for s in ids]), lam=np.array(["_".join(f"{x:.2f}" for x in v) for v in lams[:-1]] + ["centroid"]), v1=torch.cat(Z1).numpy(), heads4=torch.cat(Z4).numpy()); print("saved", a.out, len(ids), flush=True)
