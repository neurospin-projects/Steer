"""Compares data64 with the official code itself: clean batches (exact), CoMM and FactorCL augmentation statistics, post-/pre-norm encoder outputs with copied weights (exact).   python3 check64.py --dataset mosi --official <folder>"""
import argparse, os, sys, types, json      # noqa: E401

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="mosi"); ap.add_argument("--official", required=True); a = ap.parse_args()
import pipe64 as P                                                  # noqa: E402
O = os.path.abspath(a.official); ds = a.dataset; path = os.path.abspath(P.D.data_path(ds)); torch.manual_seed(0); np.random.seed(0)
sys.modules["torchtext"] = types.ModuleType("torchtext"); sys.path[:0] = [O + "/MultiBench", O + "/FactorCL"]; os.chdir(O + "/MultiBench")
import multibench_model as FM                                       # noqa: E402
from datasets.affect.get_data import get_dataloader                 # noqa: E402
from unimodals.common_models import Transformer as TF_F              # noqa: E402
P.install("F", ds, "/tmp"); F_ = P.D.Real(ds); L = get_dataloader(path, train_shuffle=False, num_workers=0, batch_size=F_.B, data_type=ds if ds in ("humor", "sarcasm") else "mosi"); n = 0
for s, l_ in zip(("train", "valid", "test"), L):
    e = 0
    for b in l_:
        i = np.arange(e, e + len(b[3])); e += len(i); assert all(torch.equal(b[0][q].float().cuda(), F_.clean(s, k, i)[..., :-1]) for q, k in ((0, 1), (2, 2))), (s, e); y = FM.sarcasm_label(b[3]) if ds in ("humor", "sarcasm") else (b[3] > 0); assert (y.numpy().ravel() == F_.y[s][i, 0]).all()
    assert e == len(F_.len[s]); n += e
print("clean batches and labels identical to the MultiBench loader:", n, "samples")
i = np.arange(F_.B); x = [F_.clean("train", k, i)[..., :-1] for k in (1, 2)]


def stat(f, reps=60):
    q = []
    for t in range(reps):
        z = f(t); d = [(z[k] - x[k]) for k in (0, 1)]; live = [x[k].abs().sum(-1) > 0 for k in (0, 1)]; zero = [((z[k].abs().sum(-1) == 0) & live[k]).float().sum(1) / live[k].sum(1).clamp(min=1) for k in (0, 1)]; ch = [(v.abs().sum((1, 2)) > 0).float() for v in d]; pad = [(z[k].abs().sum(-1) > 0) & ~live[k] for k in (0, 1)]; q.append([ch[0].mean(), ch[1].mean(), (ch[0] * ch[1]).mean(), zero[0].mean(), zero[1].mean(), (zero[0] * zero[1]).mean(), pad[1].float().mean(), d[1].abs().mean()])
    return torch.tensor(q).mean(0).numpy().round(3)


names = "changed_vision changed_text changed_both zeroed_vision zeroed_text zeroed_product written_on_empty_text mean_change_text".split()
print("F official", dict(zip(names, stat(lambda t: [FM.augment_single(v.clone()) for v in x])))); print("F ours    ", dict(zip(names, stat(lambda t: [v[..., :-1] for v in F_.augmented("train", i, t).values()]))))
for m, q in list(sys.modules.items()):
    if m.split(".")[0] in ("datasets", "utils", "models", "unimodals"): del sys.modules[m]
for m, nm in {"sentence_transformers": ("SentenceTransformer",), "sentence_transformers.util": ("batch_to_device",), "gdown": ()}.items():
    q = types.ModuleType(m); [setattr(q, k, None) for k in nm]; sys.modules[m] = q
sys.path.insert(0, O + "/CoMM"); from dataset.multibench import MultiBenchAugmentations; from torch.nn.utils.rnn import pad_sequence; from models.transformer import Transformer as TF_C      # noqa: E402,E702
P.install("C", ds, "/tmp"); C_ = P.A.Official.__new__(P.A.Official); C_.__dict__.update(F_.__dict__); C_.fam, C_.B = "C", 64; G = MultiBenchAugmentations(augmentations="drop+noise"); ln = F_.len["train"][i]; T = x[0].shape[1]


def comm(t):
    r = [G([x[k][j, :ln[j]].cpu().numpy() for k in (0, 1)]) for j in range(len(i))]; return [torch.nn.functional.pad(v, (0, 0, 0, T - v.shape[1])).cuda() for v in (pad_sequence([torch.tensor(q[k]) for q in r], batch_first=True) for k in (0, 1))]


print("C official", dict(zip(names, stat(comm)))); print("C ours    ", dict(zip(names, stat(lambda t: [v[..., :-1] for v in C_.augmented("train", i, t).values()]))))
for fam, net in (("F", TF_F(F_.dim[2], 40)), ("C", TF_C(F_.dim[2], 40, return_seq=False, positional_encoding=False))):
    P.FAM["now"] = fam; e = P.Encoder(F_.dim[2], True).cuda().eval(); net = net.cuda().eval()
    with torch.no_grad():
        e.inp_proj.linear.weight.copy_(net.conv.weight[..., 0]); e.inp_proj.linear.bias is not None and e.inp_proj.linear.bias.zero_()
        for u, v in zip(e.layers, net.transformer.layers):
            u.self_attn.load_state_dict(v.self_attn.state_dict()); u.norm1.load_state_dict(v.norm1.state_dict()); u.norm2.load_state_dict(v.norm2.state_dict()); [(p.linear.weight.copy_(r.weight), p.linear.bias.copy_(r.bias)) for p, r in ((u.ff1, v.linear1), (u.ff2, v.linear2))]
        print(fam, "encoder: largest difference with the official Transformer", float((e(F_.clean("train", 2, i), normalise=False) - net(x[1])).abs().max()))
