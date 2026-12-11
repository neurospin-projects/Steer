"""Exp11: preference adapters in the AlexNet convolutions as well as the final linear layer.

PaLoRA (github.com/nik-dim/palora, src/callbacks/methods/ll/palora_modules.py, lorafy_model) adapts EVERY Conv2d and
Linear layer. Its conv adapter (PaConvLoRA, after loralib) factorises the kernel update as
    dW = (alpha / r) * sum_t ray_t * (B_t @ A_t).view(out, in, k, k),  B_t: (out*k, r*k), A_t: (r*k, in*k)
with A_t Kaiming-uniform(a = sqrt 5) and B_t zero (dW = 0 at start), and the LoRA parameters trained at lr x num_tasks.
Here the same conv factorisation is used with STEER's preference semantics unchanged: each modality encoder has two
branches (R and U) mixed with the coefficients (lam_R, lam_U1) for M1 and (lam_R, lam_U2) for M2 (common.mix), exactly
like the final layer's LoRADualLayer. Parameter names follow LoRADualLayer (A_* = output side, B_* = input side,
dW = A @ B), so train.py's LORA_KEYS put every adapter in the LoRA learning-rate group.

    init steer   A = 0, B ~ N(0, 0.01)            (STEER's LoRADualLayer convention; dW = 0 at start)
    init palora  A = 0, B ~ Kaiming-uniform(sqrt 5) (PaLoRA's convention, same roles; dW = 0 at start)
Placement: `final` = the original encoder (no conv adapter); `late` = conv4, conv5 + final; `all` = conv1-5 + final.
The encoder output stays the fixed-dimension, L2-normalised h; the conv trunk is shared up to the first adapted
layer, so `feat` returns the activations entering that layer and `head_mix_from_feat` runs the rest at a preference.
Adapters are created from a dedicated generator, so the base weights of a model built with placement late/all are
identical to the final-layer model built with the same seed.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CONV_IDX = {"late": (8, 10), "all": (0, 3, 6, 8, 10)}        # torchvision AlexNet.features conv indices


class LoRADualConv(nn.Module):
    def __init__(self, conv: nn.Conv2d, rank, scale, init, gen):
        super().__init__()
        self.conv = conv
        k = conv.kernel_size[0]
        o, i = conv.out_channels, conv.in_channels
        self.scale, self.rank = scale, rank
        self.A_r = nn.Parameter(torch.zeros(o * k, rank * k))
        self.A_u = nn.Parameter(torch.zeros(o * k, rank * k))
        B = [torch.empty(rank * k, i * k) for _ in range(2)]
        for b in B:
            if init == "palora":
                bound = 1.0 / math.sqrt(i * k)                    # kaiming_uniform_(a=sqrt(5)) on a (rank*k, in*k) matrix
                b.uniform_(-bound, bound, generator=gen)
            else:
                b.normal_(0.0, 0.01, generator=gen)
        self.B_r, self.B_u = nn.Parameter(B[0]), nn.Parameter(B[1])

    def delta(self, w_r, w_u):
        return (self.scale * (w_r * (self.A_r @ self.B_r) + w_u * (self.A_u @ self.B_u))).view(self.conv.weight.shape)

    def forward_mix(self, x, w_r, w_u):
        return self.conv._conv_forward(x, self.conv.weight + self.delta(w_r, w_u), self.conv.bias)


class MultiLoRAAlexNet(nn.Module):
    """Wraps a pareto_ssl LoRAAlexNetEncoder: same base modules, conv adapters added at `placement`."""
    multilayer = True

    def __init__(self, base, placement, rank, scale, init, gen):
        super().__init__()
        self.placement = placement
        idx = CONV_IDX[placement]
        self.first = idx[0]
        layers = []
        for j, mod in enumerate(base.features):
            layers.append(LoRADualConv(mod, rank, scale, init, gen) if j in idx else mod)
        self.features = nn.ModuleList(layers)
        self.avgpool = base.avgpool
        self.classifier = base.classifier                         # the final LoRADualLayer (9216 -> latent)

    def feat(self, x):
        """activations entering the first adapted layer (lambda-independent); compute once per batch."""
        for mod in self.features[:self.first]:
            x = mod(x)
        return x

    def pre_norm_mix(self, f, w_r, w_u):
        x = f
        for mod in self.features[self.first:]:
            x = mod.forward_mix(x, w_r, w_u) if isinstance(mod, LoRADualConv) else mod(x)
        x = torch.flatten(self.avgpool(x), 1)
        return self.classifier.forward_mix(x, w_r, w_u)

    def head_mix_from_feat(self, f, w_r, w_u):
        return F.normalize(self.pre_norm_mix(f, w_r, w_u), dim=-1)

    def set_scale(self, s):
        self.classifier.scale = s
        for mod in self.features:
            if isinstance(mod, LoRADualConv):
                mod.scale = s


def wrap(base, placement, rank, scale, init, seed):
    gen = torch.Generator().manual_seed(int(seed))
    return MultiLoRAAlexNet(base, placement, rank, scale, init, gen)
