"""Exp92: the four heads [r1, u1, r2, u2] (256 values, Exp54E representation, key heads4) of one cohort at the 15 preferences and the centroid. Scored with ../exp87_neuro_54E/eval87.py --readout heads4
    STEER_NEURO_COHORT=hcp|abcd python3 extract92.py --ckpt <steer_neuro_final.pt> --out <file.npz>"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

import net92 as X
N = X.N
from extract_embeddings import PairedInferenceDataset
from paired_dataset import paired_subjects

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
q = torch.load(a.ckpt, map_location="cuda", weights_only=False)
g = q["args"]; M, m = X.build("cuda", g["scope"], g["rank_ratio"], g["base"]); M.load_state_dict(q["model_state_dict"]); M.eval()
lams = [tuple(v) for v in N.simplex_grid(4)] + [N.C]; subs = paired_subjects(limit=a.limit); Z4, ids = [], []
with torch.no_grad():
    for c, l_, s in DataLoader(PairedInferenceDataset(subs), batch_size=64, num_workers=a.workers):
        b = N.blocks(m, {1: N.trunk(m["enc_m1"], c.cuda()), 2: N.trunk(m["enc_m2"], l_.cuda())}, lams); ids += list(s)
        Z4.append(torch.cat([b[q] for q in ("r1", "u1", "r2", "u2")], -1).transpose(0, 1).cpu())
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); np.savez(a.out, subject=np.array([s.replace("sub-", "") for s in ids]), lam=np.array(["_".join(f"{x:.2f}" for x in v) for v in lams[:-1]] + ["centroid"]), heads4=torch.cat(Z4).numpy()); print("saved", a.out, len(ids), flush=True)
