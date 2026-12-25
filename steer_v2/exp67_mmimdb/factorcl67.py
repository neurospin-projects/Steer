"""Exp67, EXTENSION (FactorCL never used MM-IMDb): the released FactorCL-SSL model, critics, optimisers (Adam 1e-4, constant) and training loop (train_ssl_sarcasm), on the backbones, augmentations, batch size and epochs of CoMM, with the same trainable encoder per modality as our plain models (output not normalised, as in FactorCL). Its "sample and augmented sample" are the two augmented views.
    python3 factorcl67.py --seed 42"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
import types

import numpy as np
import torch

import pipe67 as P

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--epochs", type=int, default=100, help="other values: TEST ONLY"); ap.add_argument("--batches", type=int, default=0, help="TEST ONLY"); a = ap.parse_args(); M = P.M; out = os.path.join(os.environ.get("SMOKE_OUT") or M.BASE, "factorcl", f"factorcl_s{a.seed}"); os.makedirs(out, exist_ok=True)
if os.path.exists(os.path.join(out, "DONE")):
    print("already finished", out); sys.exit()
data = M.MMIMDB("cuda", ("valid",)); data.usable["train"] = np.arange(len(M.meta()["train"]["ids"])); sys.modules["torchtext"] = types.ModuleType("torchtext"); O = os.path.dirname(M.COMM); sys.path[:0] = [os.path.join(O, "FactorCL")]; import multibench_model as FM      # noqa: E402,E702


class Enc(P.Encoder):
    def forward(self, x): return self.many(x, torch.ones(1, device=x.device), torch.ones(1, device=x.device), normalise=False)[0]


torch.manual_seed(a.seed); np.random.seed(a.seed); torch.cuda.manual_seed_all(a.seed); net = FM.FactorCLSSL(encoders=[Enc(plain=True), Enc(plain=True)], feat_dims=[768, 768], y_ohe_dim=3).cuda(); second, t0, log = {}, time.time(), []; FM.augment_single = lambda x: second[id(x)]; real = FM.FactorCLSSL.forward; loss = []


class Epochs:
    e = 0

    def __iter__(self):
        ep = Epochs.e; Epochs.e += 1; torch.manual_seed(M.seed_of(a.seed, ep, 5) % 2 ** 31); B = M.batches(data, "standard", a.seed, ep)[:a.batches or None]
        for t, i in enumerate(B):
            v = data.pair("train", i, M.seed_of(a.seed, ep, t)); second.clear(); q = {k: v[k].chunk(2) for k in (1, 2)}; q = {k: [z.contiguous() for z in w] for k, w in q.items()}; second.update({id(w[0]): w[1] for w in q.values()}); yield [[q[1][0], None, q[2][0]]]
        log.append(dict(epoch=ep + 1, minutes=(time.time() - t0) / 60, loss=float(np.mean(loss)))); loss.clear(); print("epoch", ep + 1, f"{log[-1]['minutes']:.1f} min loss {log[-1]['loss']:.3f}", file=sys.__stdout__, flush=True)
        if (ep + 1) % 10 == 0 or ep + 1 == a.epochs:
            torch.save(net.state_dict(), os.path.join(out, f"net_ep{ep + 1:03d}.pth"))


def forward(self, *x):
    r = real(self, *x); loss.append(float(r)); return r


FM.FactorCLSSL.forward = forward
with contextlib.redirect_stdout(io.StringIO()):
    FM.train_ssl_sarcasm(net, Epochs(), num_epoch=a.epochs, num_club_iter=1)
assert all(bool(torch.isfinite(p).all()) for p in net.parameters()), "non-finite weights"
json.dump(dict(seed=a.seed, epochs=a.epochs, minutes=(time.time() - t0) / 60, trainable_parameters=sum(p.numel() for p in net.parameters()), encoders=sum(p.numel() for p in net.backbones.parameters() if p.requires_grad), peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, gpu=torch.cuda.get_device_name(), log=log), open(os.path.join(out, "config.json"), "w"), indent=1); open(os.path.join(out, "DONE"), "w").close(); print("DONE factorcl", a.seed)
