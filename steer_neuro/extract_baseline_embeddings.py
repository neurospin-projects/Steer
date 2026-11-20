"""Extract one of the 5 baseline models' (gmc/comm/clip/cross_self/factorcl)
own embedding for a paired cohort -- mirrors extract_reference_embeddings.py's
pattern (single deterministic view, no grid -- baselines have no preference
axis to sweep, unlike extract_embeddings.py --grid for PRISM itself).

STEER_NEURO_SIDE / STEER_NEURO_COHORT (env vars, read by paired_dataset.py/
encoders.py at import time) select side/cohort -- same convention as every
other extraction script in this project; set them before running, not via a
CLI flag here.

Usage:
  python3 extract_baseline_embeddings.py --ckpt <path to baseline_final.pt> \\
    --out_dir <dir> [--limit N]
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from extract_embeddings import PairedInferenceDataset
from model_baselines import BaselineModel
from paired_dataset import paired_subjects


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    train_args = ckpt["args"]
    model = BaselineModel(
        method=train_args["method"], scope=train_args["scope"], rank=train_args["rank"],
        rank_ratio=train_args["rank_ratio"], alpha_champo=train_args["alpha_champo"],
        alpha_alma=train_args["alpha_alma"], total_dim=train_args["total_dim"],
        factorcl_head_dim=train_args["factorcl_head_dim"], club_hidden=train_args["club_hidden"],
        club_layers=train_args["club_layers"], temperature=train_args["temperature"],
        ssl_scale=train_args["ssl_scale"], clip_learned_temp=train_args["clip_learned_temp"],
        factorcl_head_norm=bool(train_args.get("factorcl_head_norm", 1)),  # absent in pre-2026-09-25 checkpoints
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, train_args


def main():
    args = parse_args()
    model, train_args = load_model(args.ckpt, args.device)
    method = train_args["method"]

    subjects = paired_subjects(limit=args.limit)
    print(f"[data] {len(subjects)} paired subjects", flush=True)
    ds = PairedInferenceDataset(subjects)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    z_list, all_subs = [], []
    with torch.no_grad():
        for champo, alma, subs in tqdm(loader, desc=f"extracting ({method})", unit="batch"):
            champo, alma = champo.to(args.device), alma.to(args.device)
            all_subs.extend(subs)
            z_list.append(model.embed(champo, alma).cpu().numpy())

    os.makedirs(args.out_dir, exist_ok=True)
    bare_subs = [s.replace("sub-", "") for s in all_subs]
    z = np.concatenate(z_list, axis=0)
    df = pd.DataFrame(z, columns=[str(i) for i in range(z.shape[1])])
    df.insert(0, "subject", bare_subs)
    out_path = os.path.join(args.out_dir, f"{method}.csv")
    df.to_csv(out_path, index=False)
    print(f"[{method}] saved {out_path} ({len(df)} subjects, {z.shape[1]} dims)", flush=True)


if __name__ == "__main__":
    main()
