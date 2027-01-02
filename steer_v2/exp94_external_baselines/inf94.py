"""Exp94: InfMasking (Wen et al., NeurIPS 2025, github.com/brightest66/InfMasking 3e10249) on our encoders. The fusion transformer with its token masking, the 2-D token adapter and the loss are the released classes, imported unchanged; only the encoders that give the tokens are ours.
Objective  CoMM (NT-Xent of each single-modality fusion and of the joint fusion of one view against the joint fusion of the other view) + for each view, NT-Xent between its joint fusion and K fusions of randomly masked tokens, in the closed form for infinitely many Gaussian masks (mean and covariance of the K draws), whose covariance weight grows linearly over the epochs
Used downstream: the joint fusion output (class token), as released. m1, m2: fusion of one modality alone; p: trained projection of the joint output"""
import importlib.util
import os
import sys
import types
import warnings

import torch
import torch.nn as nn

CODE = os.environ.get("INFM_CODE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "exp94", "official", "InfMasking"); W5 = (1, 1, 1, 1, 5)
# temperature, mask_lambda, mask ratio, number of masks, weights of the five terms: run_scripts of the authors. MOSEI and AV-MNIST, neuroimaging: not in the paper; MOSEI takes the values of MOSI (same source, same label), the others the defaults of the released code
HP = dict(tri=(.1, 1., .7, 6, None), mosi=(.1, .25, .8, 5, None), humor=(.05, 2., .5, 4, W5), sarcasm=(.05, 1., .5, 5, None), mmimdb=(.2, .5, .8, 4, W5)); HP["mosei_multitask"] = HP["mosei"] = HP["mosi"]; HP["avmnist"] = HP["neuro"] = (.1, 1., .5, 5, None)
_R = {}


def released():
    """the released modules, loaded without touching other packages called `models`, `losses`, `utils`"""
    if not _R:
        names = ("utils", "losses", "losses.entropy", "models", "models.mlp"); old = {k: sys.modules.get(k) for k in names}; u = types.ModuleType("utils"); u.all_gather_batch_with_grad = lambda q: q; u.pair = lambda t: t if isinstance(t, tuple) else (t, t); sys.modules.update(utils=u, losses=types.ModuleType("losses"), models=types.ModuleType("models"))

        def load(n, f): s = importlib.util.spec_from_file_location(n, os.path.join(CODE, f)); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m      # noqa: E702,E704
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); load("losses.entropy", "losses/entropy.py"); load("models.mlp", "models/mlp.py"); _R.update(loss=load("inf_loss", "losses/infmasking_loss.py").InfMaskingLoss, fusion=load("inf_fusion", "models/inffusion.py").FusionTransformer, adapter=load("inf_adapters", "models/input_adapters.py").PatchedInputAdapter)
        for k in names: sys.modules.pop(k, None) if old[k] is None else sys.modules.__setitem__(k, old[k])      # noqa: E701
    return _R


class InfNet(nn.Module):
    """tokens(k, x) -> (rows, tokens, d), mask of valid tokens or None"""
    def __init__(s, encs, d, hp, tokens, adapters=()):
        super().__init__(); R = released(); t, lam, ratio, K, w = hp; s.e, s.a, s._tok = nn.ModuleList(encs), nn.ModuleList(adapters), tokens; s.fusion = R["fusion"](d, 8, 1, K, ratio, "concat", "cls", batch_first=True); s.head = nn.Sequential(nn.Linear(d, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 256)); s.crit = R["loss"](temperature=t, mask_lambda=lam, weights=None if w is None else list(w)); s.K = K

    def encode(s, x, masks=False):
        """fusion of modality 1, of modality 2, of both; with the masked fusions of each"""
        q = [s._tok(s, k, v) for k, v in enumerate(x)]; s.fusion.num_mask = s.K if masks else 0; o = [s.fusion([q[i][0] for i in ix], key_padding_mask=None if q[0][1] is None else [~q[i][1] for i in ix]) for ix in ((0,), (1,), (0, 1))]; return o if masks else [v[0] for v in o]

    def loss(s, a, b, epoch, epochs):
        """a, b: the two augmented views, each [modality 1, modality 2]; epoch counted from 0"""
        o = [s.encode(v, True) for v in (a, b)]; z = [[s.head(t[0]) for t in v] for v in o]; m = [[[s.head(t) for t in k[1]] for k in v] for v in o]; return s.crit(dict(aug1_embed=z[0], aug2_embed=z[1], mask_out1=m[0], mask_out2=m[1], prototype=-1, epoch=epoch, max_epochs=epochs))["loss"]

    def represent(s, x): m1, m2, c = s.encode(x); return dict(m1=m1, m2=m2, cat=c, p=s.head(c))      # noqa: E704


def sequences(net, k, x): return net.e[k].tokens(x)                  # MOSEI, UR-FUNNY: tokens and padding of our sequence encoders


def maps(net, k, x): return net.a[k](net.e[k](x)), None


class LastMap(nn.Module):
    """AV-MNIST: the encoder of Exp72 up to the last convolution, before the last pooling (3 x 3 positions). Its output map is 1 x 1: a single token cannot be masked"""
    def __init__(s, e, norm): super().__init__(); s.convs, s.bns, s._n = e.convs, e.bns, norm

    def forward(s, h):
        for j, (c, b) in enumerate(zip(s.convs, s.bns)):
            h = torch.relu(s._n(b, c.linear(h))); h = h if j == len(s.convs) - 1 else nn.functional.max_pool2d(h, 2)
        return h


def build(encs, d, ds, norm=None):
    """sequence datasets and AV-MNIST (base58.py)"""
    if ds != "avmnist": return InfNet(encs, d, HP[ds], sequences)      # noqa: E701
    return InfNet([LastMap(e, norm) for e in encs], d, HP[ds], maps, [released()["adapter"](e.convs[-1].linear.out_channels, 1, 1, dim_tokens=d, image_size=3) for e in encs])


def trifeature():
    """Exp30's CoMM: released AlexNet without its last pooling, 36 tokens of 512 per image"""
    from pareto_ssl.benchmark import _import_comm
    E = _import_comm()[0]; return InfNet([E(latent_dim=512, global_pool="") for _ in range(2)], 512, HP["tri"], maps, [released()["adapter"](256, 1, 1, dim_tokens=512, image_size=6) for _ in range(2)])


class Patch3(nn.Module):
    """the released adapter in three dimensions: linear patch embedding + fixed sine-cosine positions"""
    def __init__(s, c, d, grid, patch=1):
        super().__init__(); s.p = patch; s.proj = nn.Conv3d(c, d, patch, patch); n = d // 6; w = 1. / 10000 ** (torch.arange(n) / n); g = torch.meshgrid(*[torch.arange(float(v)) for v in grid], indexing="ij"); e = torch.cat([f(q.reshape(-1, 1) * w) for q in g for f in (torch.sin, torch.cos)], 1); s.register_buffer("pos", nn.functional.pad(e, (0, d - e.shape[1]))[None])

    def forward(s, h):
        q = [(-v) % s.p for v in h.shape[-3:]]; h = nn.functional.pad(h, (0, q[2], 0, q[1], 0, q[0])); return s.proj(h).flatten(2).transpose(1, 2) + s.pos


def neuro(encs, many, d=512):
    """tokens: last convolution maps of the two pretrained encoders (5 x 5 x 7 x 128; 10 x 9 x 13 x 64 in patches of 2), all convolutions trained. The flattening and the last linear layer are not used, as the last pooling of the CNN in the released code"""
    ns = types.SimpleNamespace; cut = lambda e: ns(convnet=ns(encoder=ns(_modules={n: c for n, c in e.convnet.encoder._modules.items() if n != "Linear"}))); one = lambda x: torch.ones(1, device=x.device); shape = ((128, 5, 5, 7), (64, 10, 9, 13))      # noqa: E731

    def tok(net, k, x): q = next(net.head.parameters()); x = x.to(q.device, non_blocking=True).to(q.dtype); return net.a[k](many(cut(net.e[k]), x, one(x), one(x), True).reshape(len(x), *shape[k])), None      # noqa: E702,E704
    return InfNet(encs, d, HP["neuro"], tok, [Patch3(128, d, (5, 5, 7)), Patch3(64, d, (5, 5, 7), 2)])
