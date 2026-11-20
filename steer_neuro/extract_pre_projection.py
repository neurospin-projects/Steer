"""Extract a frozen encoder's hidden output h(x; lambda) -- optionally passed
through one of its own projection heads (r_* or u_*), but always BEFORE
dim_readout truncates/averages anything -- at a given (w_r, w_uc, w_ua). Used
to localize WHERE in PRISM's pipeline a modality's own predictive signal gets
lost. Points on the same signal, in pipeline order:
  raw encoder (no LoRA, extract_reference_embeddings.py)
  -> h(lambda) (LoRA-conditioned, --head raw)
  -> r_*(h) or u_*(h) (this modality's own head applied, --head r|u)
  -> dim_readout's final R/U block (extract_embeddings.py -- for R, this is
     r_champo(h_c) and r_alma(h_a) AVERAGED together, not r_alma alone)
A drop between stages 1-2 isolates the LoRA conditioning; a drop 2-3 isolates
that modality's own projection head; a drop 3-4 (R only) isolates the
cross-modal averaging into the shared block.

Usage:
  python3 extract_pre_projection.py --ckpt <ckpt> --out_csv <path> \
    --modality alma --w_r 0 --w_uc 0 --w_ua 1 --head u
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from extract_embeddings import PairedInferenceDataset, load_model
from paired_dataset import paired_subjects


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--modality", choices=["champo", "alma"], required=True)
    p.add_argument("--w_r", type=float, required=True)
    p.add_argument("--w_uc", type=float, required=True)
    p.add_argument("--w_ua", type=float, required=True)
    p.add_argument("--head", choices=["raw", "r", "u"], default="raw",
                   help="raw = encoder output h only; r/u = apply this modality's own r_*/u_* "
                        "projection head to h (still no dim_readout, and for r_* this is that "
                        "single modality's head alone, not averaged with the other modality's)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    model, _ = load_model(args.ckpt, args.device)

    subjects = paired_subjects(limit=args.limit)
    print(f"[data] {len(subjects)} paired subjects", flush=True)
    ds = PairedInferenceDataset(subjects)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    w_u = args.w_uc if args.modality == "champo" else args.w_ua
    encode = model.encode_champo if args.modality == "champo" else model.encode_alma
    head = None
    if args.head == "r":
        head = model.r_champo if args.modality == "champo" else model.r_alma
    elif args.head == "u":
        head = model.u_champo if args.modality == "champo" else model.u_alma

    accum, all_subs = [], []
    with torch.no_grad():
        for champo, alma, subs in tqdm(loader, desc=f"extracting h_{args.modality} (head={args.head})", unit="batch"):
            x = champo if args.modality == "champo" else alma
            x = x.to(args.device)
            h = encode(x, args.w_r, w_u)
            if head is not None:
                h = torch.nn.functional.normalize(head(h), dim=-1)
            accum.append(h.cpu().numpy())
            all_subs.extend(subs)

    z = np.concatenate(accum, axis=0)
    bare_subs = [s.replace("sub-", "") for s in all_subs]
    df = pd.DataFrame(z, columns=[str(i) for i in range(z.shape[1])])
    df.insert(0, "subject", bare_subs)
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"saved {args.out_csv} ({len(df)} subjects, {z.shape[1]} dims, "
          f"{args.modality} head={args.head} at w_r={args.w_r} w_uc={args.w_uc} w_ua={args.w_ua})", flush=True)


if __name__ == "__main__":
    main()
