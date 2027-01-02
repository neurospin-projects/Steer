"""Exp94: our use of InfMasking against the complete released model (pl_modules/infmasking.py with models/inffusion.py and losses/infmasking_loss.py): same weights, same tokens, same random masks -> loss and all gradients. GPU (the released loss calls .cuda()).
Also: closed form against its definition, and the released Cross+Self text variant.       python3 -I checkinf94.py <this folder> <InfMasking clone>"""
import os
import sys
import types

import torch
import torch.nn as nn

me, code = sys.argv[1:3]; os.environ["INFM_CODE"] = code; sys.path[:0] = [me]; import inf94 as I, loss94 as L      # noqa: E401,E402,E702
torch.set_default_dtype(torch.float64); torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); dev = "cuda"; I.released()
pl = types.ModuleType("pytorch_lightning"); pl.LightningModule = nn.Module; b = types.ModuleType("pl_modules.base"); b.BaseModel = type("BaseModel", (nn.Module,), dict(__init__=lambda s, o: nn.Module.__init__(s))); pk = types.ModuleType("pl_modules"); pk.__path__ = [f"{code}/pl_modules"]; u = types.ModuleType("utils"); u.all_gather_batch_with_grad = lambda q: q; sys.modules.update({"pytorch_lightning": pl, "pl_modules": pk, "pl_modules.base": b, "utils": u}); sys.path[:0] = [code]
from models.inffusion import InfFusion                               # noqa: E402
from pl_modules.infmasking import InfMasking                         # noqa: E402

for ds, n, d in (("humor", 32, 40), ("mosi", 32, 40), ("sarcasm", 24, 40), ("mmimdb", 24, 96), ("tri", 24, 64)):
    t, lam, ratio, K, w = I.HP[ds]; torch.manual_seed(0); E = [nn.Linear(7, d).to(dev), nn.Linear(5, d).to(dev)]; off = InfMasking(InfFusion(E, [None, None], ratio, K, d), InfMasking._build_mlp(d, 512, 256), {}, dict(temperature=t, mask_lambda=lam, weights=None if w is None else list(w))).to(dev)
    net = I.InfNet([nn.Linear(7, d), nn.Linear(5, d)], d, I.HP[ds], lambda q, k, x: (q.e[k](x), None)).to(dev); [a.load_state_dict(c.state_dict()) for a, c in zip(net.e, E)]; net.fusion.load_state_dict(off.encoder.fusion_transformer.state_dict()); H = [v for k, v in off.head.state_dict().items()]; net.head.load_state_dict(dict(zip(net.head.state_dict(), H)))
    V = [[torch.randn(n, 11, 7, device=dev), torch.randn(n, 6, 5, device=dev)] for _ in range(2)]; off.set_current_epoch(3); off.set_total_epochs(10); torch.manual_seed(5); a = off.loss(off(*V))["loss"]; torch.manual_seed(5); c = net.loss(*V, 3, 10); G = [torch.cat([g.flatten() for g in torch.autograd.grad(l_, list(m), allow_unused=True) if g is not None]) for l_, m in ((a, [*E[0].parameters(), *E[1].parameters(), *off.encoder.fusion_transformer.parameters(), *off.head.parameters()]), (c, [*net.e.parameters(), *net.fusion.parameters(), *net.head.parameters()]))]
    e = float(abs(a - c) / abs(a)), float((G[0] - G[1]).norm() / G[0].norm()); print(f"InfMasking, settings of {ds}: loss {float(a.detach()):.6f}, relative difference {e[0]:.1e}, of the gradient {e[1]:.1e} ({len(G[0])} weights)"); assert max(e) < 1e-9 and len(G[0]) == len(G[1])
    off.eval(), net.eval(); off.encoder.fusion_transformer.num_mask = 0; r = net.represent(V[0]); assert torch.allclose(off.encoder(V[0])[0], r["cat"], atol=1e-10)
z = [torch.randn(32, 20, device=dev, requires_grad=True) for _ in range(4)]; s = torch.tensor(1 / .07, device=dev).log().requires_grad_()
import importlib.util                                                # noqa: E402

q = importlib.util.spec_from_file_location("cl", f"{code}/losses/clip_loss.py"); m = importlib.util.module_from_spec(q); u.get_rank = lambda: 0; u.all_gather_batch = lambda q: q; q.loader.exec_module(m); o = m.CLIPLoss()(dict(image_embed=z[0], text_embed=z[1], logit_scale=s.exp().clamp(max=100))); o = o.get("clip_loss", o.get("loss")); c = L.clip(z[0], z[1], s); g = [torch.cat([v.flatten() for v in torch.autograd.grad(x, [z[0], z[1], s])]) for x in (o, c)]; print(f"CLIP loss of `Cross`: {float(o.detach()):.6f}, relative difference {float(abs(o - c) / abs(o)):.1e}, gradient {float((g[0] - g[1]).norm() / g[0].norm()):.1e}"); assert float((g[0] - g[1]).norm() / g[0].norm()) < 1e-9; print("ALL EQUAL")
