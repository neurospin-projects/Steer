"""Exp94: losses and gradients against the released classes on the same random inputs.   python3 -I check94.py <this folder> <DeCUR clone> <focal clone> <CoMM clone>"""
import importlib.util
import sys
from types import SimpleNamespace as NS

import torch

me, dc, fo, co = sys.argv[1:5]; sys.path[:0] = [me]; import loss94 as L      # noqa: E402,E702
torch.manual_seed(0); torch.set_default_dtype(torch.float64); torch.distributed.all_reduce = lambda c: c


def grads(l_, z): return torch.cat([g.flatten() for g in torch.autograd.grad(l_, z)])


def near(n, a, b, z): ga, gb = grads(a, z), grads(b, z); e = (float(abs(a - b) / abs(b)), float((ga - gb).norm() / gb.norm())); print(f"{n}: loss {float(b.detach()):.6f}, relative difference {e[0]:.1e}, of the gradient {e[1]:.1e}"); assert max(e) < 1e-9      # noqa: E702,E704


s = importlib.util.spec_from_file_location("off_decur", f"{dc}/src/pretrain/models/decur.py"); D = importlib.util.module_from_spec(s); s.loader.exec_module(D)
for B, K, c in ((32, 64, 51), (128, 200, 150)):
    o = D.DeCUR.__new__(D.DeCUR); torch.nn.Module.__init__(o); o.args = NS(batch_size=B / 4, dim_common=c, lambd=.0051); o.bn = torch.nn.BatchNorm1d(K, affine=False); z = [(torch.randn(B, K) @ torch.randn(K, K) * .1).requires_grad_() for _ in range(4)]; r = o.bt_loss_cross(z[0], z[2]); near(f"DeCUR B={B} K={K}", L.decur(*z, c), (o.bt_loss_single(z[0], z[1])[0] + o.bt_loss_single(z[2], z[3])[0] + (r[0] + r[3]) / 2) / 3, z)
ns = NS(backbone="resnet18", mode=["RGB", "D"], rda=False, projector="64-64-64", pretrained=""); import torchvision; f = torchvision.models.resnet18; torchvision.models.resnet18 = lambda **k: f(zero_init_residual=True); o = D.DeCUR(ns); print("released DeCUR: the two projectors share their weights:", all(a is b for a, b in zip(o.projector1.parameters(), o.projector2.parameters())))
sys.path[:0] = [f"{fo}/src"]; from models.loss import FOCALLoss      # noqa: E402,E702
cfg = dict(modality_names=["a", "b"], seq_len=4, FOCAL=dict(temperature=.07, inter_rank_margin=1, shared_contrastive_loss_weight=1, private_contrastive_loss_weight=1, orthogonal_loss_weight=3, rank_loss_weight=5))
for w, n in ((5, "FOCAL"), (0, "FOCAL without the temporal term")):
    cfg["FOCAL"]["rank_loss_weight"] = w; o = FOCALLoss(NS(dataset_config=cfg, device="cpu", model="x", tag="")); z = [torch.randn(32, 64, requires_grad=True) for _ in range(4)]; near(n, L.focal(*z, 4, w > 0), o(dict(a=z[0], b=z[2]), dict(a=z[1], b=z[3])), z)
cfg["seq_len"] = 1; z = [torch.randn(32, 64, requires_grad=True) for _ in range(4)]; o = FOCALLoss(NS(dataset_config=cfg, device="cpu", model="x", tag="")); i = o.forward_temporal_inter_ranking_loss; o.forward_temporal_inter_ranking_loss = lambda q: 0.; near("FOCALnoTemp, one sample per sequence", L.focal(*z), o(dict(a=z[0], b=z[2]), dict(a=z[1], b=z[3])), z)
z = torch.nn.functional.normalize(torch.randn(24, 16), dim=1).requires_grad_(); y = torch.arange(12).repeat(2); n = 12; sm = (z @ z.T / .1).masked_fill(torch.eye(24, dtype=torch.bool), float("-inf")); near("SupCon with one class per sample = NT-Xent", L.supcon(z, y), torch.nn.functional.cross_entropy(sm, (torch.arange(24) + n) % 24), [z]); y = torch.randint(3, (12,)).repeat(2); s_ = z @ z.T / .1; ref = -sum(sum(s_[i, p] - torch.logsumexp(torch.stack([s_[i, a] for a in range(24) if a != i]), 0) for p in range(24) if p != i and y[p] == y[i]) / sum(1 for p in range(24) if p != i and y[p] == y[i]) for i in range(24)) / 24; near("SupCon, definition of the paper", L.supcon(z, y), ref, [z]); u = type(sys)("utils"); u.all_gather_batch_with_grad = lambda q: q; sys.modules["utils"] = u
def load(n, f): s = importlib.util.spec_from_file_location(n, f"{co}/{f}"); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m      # noqa: E302,E702,E704
sys.modules["losses"] = type(sys)("losses"); load("losses.infonce", "losses/infonce.py"); o = load("losses.cross_self_loss", "losses/cross_self_loss.py").CrossSelfLoss(temperature=.1, ssl_scale=1)
for B, K in ((32, 64), (128, 256)): z = [torch.randn(B, K, requires_grad=True) for _ in range(4)]; near(f"Cross+Self B={B}", L.crossself(*z), o(dict(mod1_embed=z[0], mod2_embed=z[2], mod1_aug1_embed=z[0], mod1_aug2_embed=z[1], mod2_aug1_embed=z[2], mod2_aug2_embed=z[3]))["loss"], z)      # noqa: E702
print("ALL EQUAL")
