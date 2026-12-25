"""Exp64: puts the unchanged Exp58 trainer (exp53_realdata/train53.py: P, A1, 54E) into an official pipeline by replacing, in memory, its data, its encoder form and its optimiser. Objectives, routing, preference schedule, conditioning, penalty and calibration are the code of Exp58.
encoder    input projection + 5 transformer layers (width 40, 5 heads, feed-forward 2048, dropout 0.1 also inside the feed-forward), no positional encoding, no mask, output = LAST position, L2-normalised (ours).  F: post-norm (MultiBench Transformer); C: pre-norm (CoMM Transformer)
optimiser  F: Adam 1e-4;  C: AdamW 1e-3, weight decay 1e-2 on matrices only.  Constant learning rate, no gradient clipping, 100 epochs, adapters at the same rate as the base
SimCLR     configuration added here: (L_U1 + L_U2)/2, plain encoders, no conditioning"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp53_realdata")]
import data64 as A                                                  # noqa: E402
import enc53 as N                                                   # noqa: E402
import train53 as TR                                                # noqa: E402

D = A.D; _Masked, _AdamW, _clip = N.MaskedEncoder, torch.optim.AdamW, torch.nn.utils.clip_grad_norm_; FAM = {"now": "C"}


class Encoder(_Masked):
    def tokens(self, x, w=(0.0, 0.0)):
        w = [q.view(-1, 1, 1) if torch.is_tensor(q) else q for q in w]

        def lin(q, z):
            o = q.linear(z)
            return o if self.plain else o + q.scale * (w[0] * F.linear(F.linear(z, q.B_r), q.A_r) + w[1] * F.linear(F.linear(z, q.B_u), q.A_u))
        h = lin(self.inp_proj, x[..., :-1]); post = FAM["now"] == "F"
        for q in self.layers:
            sa = lambda n: q.dropout(q.self_attn(n, n, n, need_weights=False)[0]); ff = lambda n: q.dropout(lin(q.ff2, q.dropout(F.relu(lin(q.ff1, n)))))      # noqa: E731
            if post:
                h = q.norm1(h + sa(h)); h = q.norm2(h + ff(h))
            else:
                h = h + sa(q.norm1(h)); h = h + ff(q.norm2(h))
        return h, None

    def forward(self, x, w=(0.0, 0.0), normalise=True):
        h = self.tokens(x, w)[0][:, -1]; return F.normalize(h, dim=-1) if normalise else h


@torch.no_grad()
def features(m, data, s, lam, idx=None, bs=None, seed=None):
    """as train53.features, but in dataset order and with the batch size of the pipeline"""
    idx = np.arange(len(data.len[s])) if idx is None else np.asarray(idx); R = {}
    for a in range(0, len(idx), data.B):
        i = idx[a:a + data.B]; X = {k: data.clean(s, k, i) for k in (1, 2)} if seed is None else data.augmented(s, i, D.seed_of(seed, a))
        for k in (1, 2):
            h = N.encode(m, k, X[k], lam); R.setdefault(f"h{k}", []).append(h); R.setdefault(f"r{k}", []).append(m[f"proj_r{k}"](h)); R.setdefault(f"u{k}", []).append(m[f"proj_u{k}"](h))
    return {k: torch.cat(v) for k, v in R.items()}


def optimiser(params, **_):
    params = list(params)
    if FAM["now"] == "F":
        return torch.optim.Adam(params, lr=1e-4)
    return _AdamW([dict(params=[p for p in params if p.ndim >= 2], weight_decay=1e-2), dict(params=[p for p in params if p.ndim < 2], weight_decay=0.0)], lr=1e-3)


def install(fam, ds, out):
    """the replacements; call before TR.main() or before building models"""
    FAM["now"] = fam; N.MaskedEncoder = Encoder; TR.features = features; D.TASKS = A.TASKS; D.EPOCHS = {k: A.EPOCHS for k in A.TASKS}; D.B = A.BATCH(fam, ds); D.batches = A.batches; D.Real = lambda d, dev="cuda", limit=0: A.Official(d, fam, dev); TR.OUT = out; TR.CONFIG["SimCLR"] = ((0., .5, .5), False, "none")
    if ds == "sarcasm":                                              # unscaled visual features up to 5e7 overflow in the fused attention kernels
        torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)


def official_optimisation():
    torch.optim.AdamW = optimiser; torch.optim.lr_scheduler.CosineAnnealingLR = lambda o, T_max: torch.optim.lr_scheduler.LambdaLR(o, _one); torch.nn.utils.clip_grad_norm_ = lambda p, _: _clip(p, float("inf"))


def _one(_): return 1.0
