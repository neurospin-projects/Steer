"""Track A: the released FactorCL code (multibench_model.py, critic_objectives.py) with the released MultiBench loader and Transformer, following Multibench/multibench_example.ipynb cell by cell. No official file is changed.
Compatibility only: torchtext is replaced by an empty module (used for raw text, never here); attention uses the plain "math" kernel (the fused kernels of recent torch overflow in the backward pass on MUsTARD, whose unscaled visual features reach 5e7; same formula); data path and seed are arguments (the notebook sets no seed).
  ssl      FactorCL-SSL (notebook cells 17/31/59)            simclr   SupConModel with use_label=False ("set use_label=False for SimCLR", cells 35/63): it contrasts vision with text
  sup      FactorCL-SUP, supervised reference (cells 13/27/55)
MOSEI has no notebook cell: it uses the MOSI/MOSEI training function and the MOSI loader settings, with the widths written in the paper (40, 40).
MOSI: the notebook uses text width 600, the paper says 40; --width paper gives the second.
Evaluation = notebook: LogisticRegression(max_iter=200), C = 1, fitted on train only, unscaled features, ordinary accuracy on test. The same evaluation is also run on the untrained model.
    python3 run_factorcl.py --dataset mosi --method ssl --seed 42 --official <folder> --data <pickle> --out <folder>"""
import argparse
import json
import os
import sys
import time
import types

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=("mosi", "mosei", "humor", "sarcasm"), required=True); ap.add_argument("--method", choices=("ssl", "simclr", "sup"), required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--width", choices=("notebook", "paper"), default="notebook"); ap.add_argument("--official", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=100, help="other values: TEST ONLY"); a = ap.parse_args()
sys.modules["torchtext"] = types.ModuleType("torchtext"); O = os.path.abspath(a.official); sys.path[:0] = [os.path.join(O, "MultiBench"), os.path.join(O, "FactorCL")]; os.chdir(os.path.join(O, "MultiBench"))
[f(v) for f, v in ((torch.backends.cuda.enable_flash_sdp, False), (torch.backends.cuda.enable_mem_efficient_sdp, False), (torch.backends.cuda.enable_math_sdp, True))]
import multibench_model as FM                                       # noqa: E402
from datasets.affect.get_data import get_dataloader                 # noqa: E402
from sklearn.linear_model import LogisticRegression                 # noqa: E402
from sklearn.metrics import balanced_accuracy_score                 # noqa: E402
from unimodals.common_models import Transformer                     # noqa: E402

name = f"factorcl_{a.method}{'_paperwidth' if a.width == 'paper' else ''}_s{a.seed}"; out = os.path.join(a.out, a.dataset, name); os.makedirs(out, exist_ok=True)
if os.path.exists(os.path.join(out, "DONE")):
    print("already finished", out); sys.exit()
torch.manual_seed(a.seed); np.random.seed(a.seed); torch.cuda.manual_seed_all(a.seed); t0 = time.time(); affect = a.dataset in ("mosi", "mosei"); DIM = dict(mosi=20, mosei=35, humor=371, sarcasm=371)[a.dataset]; B = 32 if affect else 128; wt = 600 if a.dataset == "mosi" and a.width == "notebook" else 40
kw = dict(robust_test=False, batch_size=32) if affect else dict(batch_size=128, data_type=a.dataset); train, _, _ = get_dataloader(a.data, train_shuffle=True, **kw); ev = get_dataloader(a.data, train_shuffle=False, **kw); label = FM.mosi_label if affect else FM.sarcasm_label
enc = [Transformer(DIM, 40), Transformer(300, wt)]
if a.method == "simclr":
    net = FM.SupConModel(temperature=0.5, encoders=enc, dim_ins=[40, wt], feat_dims=[40, 40], use_label=False).cuda()
else:
    net = (FM.FactorCLSSL if a.method == "ssl" else FM.FactorCLSUP)(encoders=enc, feat_dims=[40, wt], y_ohe_dim=3).cuda()


@torch.no_grad()
def represent():
    net.eval(); r = {}
    for s, L in zip(("train", "valid", "test"), ev):
        z, h, y = [], [], []
        for d in L:
            x = d[0][0].cuda(), d[0][2].cuda(); z.append([v.cpu().numpy() for v in net.get_embedding(*x)]); e = net.encoders if a.method == "simclr" else net.backbones; h.append([m(v).cpu().numpy() for m, v in zip(e, x)]); y.append(d[3].numpy())
        r[s] = dict(z1=np.concatenate([q[0] for q in z]), z2=np.concatenate([q[1] for q in z]), h1=np.concatenate([q[0] for q in h]), h2=np.concatenate([q[1] for q in h]), y_raw=np.concatenate(y))
    net.train(); return r


def evaluate(r):
    f = lambda s: np.concatenate([r[s]["z1"], r[s]["z2"]], 1); y = {s: label(r[s]["y_raw"]).ravel() for s in r}; c = LogisticRegression(max_iter=200).fit(f("train"), y["train"]); p = c.predict(f("test")); maj = float(np.bincount(y["train"].astype(int)).argmax()); return dict(accuracy=100 * float(c.score(f("test"), y["test"])), balanced=100 * float(balanced_accuracy_score(y["test"], p)), majority=100 * float((y["test"] == maj).mean()), larger_class=100 * float(max(y["test"].mean(), 1 - y["test"].mean())), predicted_positive=100 * float(p.mean()), dimension=int(f("test").shape[1]), n={s: len(y[s]) for s in y})


import warnings                                                     # noqa: E402
warnings.filterwarnings("ignore"); state = torch.get_rng_state(), np.random.get_state(), torch.cuda.get_rng_state_all(); before = evaluate(represent()); torch.set_rng_state(state[0]); np.random.set_state(state[1]); torch.cuda.set_rng_state_all(state[2]); print("untrained", before, flush=True); t1 = time.time()
if a.method == "simclr":
    (FM.train_supcon_mosi if affect else FM.train_supcon_sarcasm)(net, train, torch.optim.Adam(net.parameters()), modalities=[0, 2], num_epoch=a.epochs)
else:
    getattr(FM, f"train_{a.method}_{'mosi' if affect else 'sarcasm'}")(net, train, num_epoch=a.epochs, num_club_iter=1)
t2 = time.time(); r = represent(); fin = all(np.isfinite(v).all() for q in r.values() for v in q.values()); assert fin, "non-finite representations"; res = dict(dataset=a.dataset, method=a.method, seed=a.seed, width=a.width, epochs=a.epochs, batch=B, updates=a.epochs * len(train), parameters=sum(p.numel() for p in net.parameters()), encoder_parameters=sum(p.numel() for m in enc for p in m.parameters()), train_minutes=(t2 - t1) / 60, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, untrained=before, trained=evaluate(r), torch=torch.__version__)
torch.save(net.state_dict(), os.path.join(out, "net.pth")); np.savez_compressed(os.path.join(out, "features.npz"), **{f"{s}_{k}": v for s, q in r.items() for k, v in q.items()}); json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1); open(os.path.join(out, "DONE"), "w").close(); print("RESULT", json.dumps(res), flush=True)
