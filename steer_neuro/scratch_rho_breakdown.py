"""One-off: break rho = ||scale*A@B||_F / ||W0||_F apart into its two raw
components (not just the ratio) for every LoRA-wrapped layer, per encoder,
per checkpoint -- to test whether ALMA's elevated rho is a small-||W0||
artifact or a genuinely large adapter update."""
import os
import warnings

warnings.filterwarnings("ignore")
import pandas as pd
import torch

from extract_embeddings import load_model
from networks import LoRADualConv3d, LoRADualLinear
from run_full_eval import find_checkpoints


@torch.no_grad()
def branch_deltas(child):
    """(dR, dU) raw tensors (already scaled), same composition each
    class's own branch_norms() uses internally."""
    if isinstance(child, LoRADualLinear):
        dR = child.scale * (child.A_r @ child.B_r)
        dU = child.scale * (child.A_u @ child.B_u)
        return dR, dU
    # LoRADualConv3d: compose the two-conv branch into one effective kernel
    def eff_weight(A, B):
        a = A.weight.view(A.weight.shape[0], A.weight.shape[1])
        b = B.weight
        return torch.einsum("or,ri...->oi...", a, b)
    dR = child.scale * eff_weight(child.A_r, child.B_r)
    dU = child.scale * eff_weight(child.A_u, child.B_u)
    return dR, dU


@torch.no_grad()
def layer_breakdown(enc):
    """[(w0_norm, dR_norm, dU_norm), ...] for every wrapped layer."""
    out = []
    for child in enc.convnet.encoder._modules.values():
        if isinstance(child, (LoRADualLinear, LoRADualConv3d)):
            w0 = child.base.weight.norm().item()
            dR, dU = branch_deltas(child)
            out.append((w0, dR.norm().item(), dU.norm().item()))
    return out


def main():
    ckpts = find_checkpoints(os.path.join("results", "Output_prism_neuro"))
    rows = []
    for label, ckpt_dir, ckpt_path in ckpts:
        model, _ = load_model(ckpt_path, "cpu")
        for enc_name, enc in (("champo", model.enc_champo), ("alma", model.enc_alma)):
            layers = layer_breakdown(enc)
            w0s = [w for w, _, _ in layers]
            dRs = [d for _, d, _ in layers]
            dUs = [d for _, _, d in layers]
            n = len(layers)
            rows.append(dict(
                config=label, encoder=enc_name, n_layers=n,
                mean_w0_norm=sum(w0s) / n, mean_dR_norm=sum(dRs) / n, mean_dU_norm=sum(dUs) / n,
                rho_R=sum(d / w for d, w in zip(dRs, w0s)) / n,
                rho_U=sum(d / w for d, w in zip(dUs, w0s)) / n,
            ))
        print(f"done: {label}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv("results/rho_breakdown.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
