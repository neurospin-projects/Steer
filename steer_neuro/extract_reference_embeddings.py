"""Extract each frozen pretrained encoder's OWN (non-PRISM) embedding for the
full paired UKB cohort -- the reference baselines PRISM-neuro's 15 grid-point
family (extract_embeddings.py --grid) gets compared against in eval_downstream.py.

Champollion's reference here is its native 256-d representation (see
encoders.py -- the latent_256 checkpoint variant this project uses). ALMA
already has a curated, residualized reference embedding precomputed
elsewhere (eval_downstream.py's ALMA_RES_DEFAULT / "ALMA_baseline") -- this
script's alma_reference_raw.csv is a raw, uncurated alternative for
completeness, not meant to replace that canonical ALMA baseline.

Deterministic: MinMax-only preprocessing, no augmentation, single view --
same convention as extract_embeddings.py.

Usage:
  python3 extract_reference_embeddings.py --out_dir results/reference_embeddings [--limit N]
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from encoders import build_alma_encoder, build_champollion_encoder
from extract_embeddings import PairedInferenceDataset
from paired_dataset import paired_subjects


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--limit", type=int, default=None, help="subject-count cap")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    enc_c, dim_c = build_champollion_encoder()
    enc_a, dim_a = build_alma_encoder()
    enc_c, enc_a = enc_c.to(args.device), enc_a.to(args.device)

    subjects = paired_subjects(limit=args.limit)
    print(f"[data] {len(subjects)} paired subjects", flush=True)
    ds = PairedInferenceDataset(subjects)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    champo_z, alma_z, all_subs = [], [], []
    with torch.no_grad():
        for champo, alma, subs in tqdm(loader, desc="extracting", unit="batch"):
            champo, alma = champo.to(args.device), alma.to(args.device)
            all_subs.extend(subs)
            champo_z.append(enc_c(champo).cpu().numpy())
            alma_z.append(enc_a(alma).cpu().numpy())

    os.makedirs(args.out_dir, exist_ok=True)
    bare_subs = [s.replace("sub-", "") for s in all_subs]
    for name, z_list in [("champollion_reference", champo_z), ("alma_reference_raw", alma_z)]:
        z = np.concatenate(z_list, axis=0)
        df = pd.DataFrame(z, columns=[str(i) for i in range(z.shape[1])])
        df.insert(0, "subject", bare_subs)
        out_path = os.path.join(args.out_dir, f"{name}.csv")
        df.to_csv(out_path, index=False)
        print(f"[{name}] saved {out_path} ({len(df)} subjects, {z.shape[1]} dims)", flush=True)


if __name__ == "__main__":
    main()
