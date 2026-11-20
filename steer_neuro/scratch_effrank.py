"""Effective rank (Roy & Vetterli: exp(entropy of normalized singular values))
of the ALMA encoder's U-branch and R-branch LoRA update at the final Linear
layer (common to all 3 scopes), for every checkpoint. erank close to 1 means
the update is dominated by a single direction despite possibly-large rho;
erank close to the layer's actual LoRA rank means it's using its full
capacity -- a genuinely rewritten representation, not a runaway single mode.
"""
import os
import warnings

warnings.filterwarnings("ignore")
import pandas as pd
import torch

from extract_embeddings import load_model
from networks import LoRADualLinear
from run_full_eval import find_checkpoints


@torch.no_grad()
def effective_rank(mat: torch.Tensor) -> float:
    s = torch.linalg.svdvals(mat)
    s = s[s > 1e-12]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    entropy = -(p * p.log()).sum()
    return entropy.exp().item()


@torch.no_grad()
def final_linear_stats(enc):
    """Find the Linear layer (always LoRADualLinear regardless of scope --
    every scope wraps it) and return (rank_used, erank_R, erank_U)."""
    for child in enc.convnet.encoder._modules.values():
        if isinstance(child, LoRADualLinear):
            dR = child.scale * (child.A_r @ child.B_r)
            dU = child.scale * (child.A_u @ child.B_u)
            return child.rank, effective_rank(dR), effective_rank(dU)
    return None, None, None


def main():
    ckpts = find_checkpoints(os.path.join("results", "Output_prism_neuro"))
    rows = []
    for label, ckpt_dir, ckpt_path in ckpts:
        model, _ = load_model(ckpt_path, "cpu")
        rank, erank_R, erank_U = final_linear_stats(model.enc_alma)
        rows.append(dict(config=label, lora_rank=rank, erank_R_alma=erank_R, erank_U_alma=erank_U))
        print(f"done: {label} rank={rank} erank_R={erank_R:.2f} erank_U={erank_U:.2f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv("results/effrank.csv", index=False)


if __name__ == "__main__":
    main()
