"""Exp94 on neuroimaging: DeCUR and FOCALnoTemp with the loop, encoders, subjects, optimiser and budget of the other external methods of Exp93 (base93.py, unchanged). The two encoders have different widths, so DeCUR needs two projectors here. Subjects have no time order: no temporal term
    python3 neuro94.py --method DeCUR --seed 42 --split <json> --out <folder>"""
import os
import sys

import torch
import torch.nn as nn

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "exp93_neuro_full54E")]; import base93 as B      # noqa: E402,E702
import loss94 as L                                                   # noqa: E402

NEW = ("DeCUR", "FOCALnoTemp", "CrossSelf", "InfMasking")


class Base(nn.Module):
    def __init__(s, method, seed, dev):
        super().__init__(); m = B.X.build("cpu", 4, seed, True); s.method = method; d = [dict(B.X.layers(m[f"enc_m{k}"]))["Linear"].base.out_features for k in (1, 2)]; s.n = L.Net(method, [m["enc_m1"], m["enc_m2"]], d, lambda e, v, k: B.X.raw({f"enc_m{k + 1}": e, "plain": True}, k + 1, v, [B.C])[0]); s.to(dev); [e.to(memory_format=torch.channels_last_3d) for e in s.n.e]

    def train(s, mode=True): super().train(mode); [e.eval() for e in s.n.e]; return s                  # batch normalisation of the encoders: pretrained statistics, as in STEER      # noqa: E702,E704
    def loss(s, x): return s.n.loss([x[1], x[2]]), None      # noqa: E704
    def embed(s, x): return s.n.represent([x[1], x[2]])      # noqa: E704


class Inf(nn.Module):
    """InfMasking (inf94.py). The weight of the covariance grows with the epoch: a counter kept in the saved state, moved each time the loop opens its training loader"""
    def __init__(s, method, seed, dev):
        super().__init__(); import inf94 as I; m = B.X.build("cpu", 4, seed, True); s.method = method; s.n = I.neuro([m["enc_m1"], m["enc_m2"]], B.X.many); s.register_buffer("epoch", torch.zeros((), dtype=torch.long)); s.total = int(sys.argv[sys.argv.index("--epochs") + 1]); s.to(dev); [e.to(memory_format=torch.channels_last_3d) for e in s.n.e]; [p.requires_grad_(False) for e in s.n.e for n, p in e.named_parameters() if n.split(".")[-2] == "base" and "Linear" in n]; Loader.net = s

    def train(s, mode=True): super().train(mode); [e.eval() for e in s.n.e]; return s      # noqa: E702,E704

    def loss(s, x):
        q = [x[1], x[2]]; b = len(q[0]) // 2; return s.n.loss([v[:b] for v in q], [v[b:] for v in q], max(0, int(s.epoch) - 1), s.total), None

    def embed(s, x): return s.n.represent([x[1], x[2]])      # noqa: E704


class Loader(B.DataLoader):
    net = None

    def __iter__(s):
        if s.batch_size and isinstance(s.sampler, torch.utils.data.RandomSampler): Loader.net.epoch += 1      # noqa: E701
        return super().__iter__()


B.METHODS = NEW; B.Base = lambda method, *q: (Inf if method == "InfMasking" else Base)(method, *q); B.DataLoader = Loader
if __name__ == "__main__":
    B.main()
