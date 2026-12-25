"""Frozen features of the finished CoMM runs (official encoder and loader): fused class token (the published representation), each modality alone through the same fusion block, and their projections -> features.npz next to net.pth.
    python3 features62.py --official <folder>        (local GPU; FactorCL runs store their features when they are trained)"""
import argparse, glob, json, os, sys, types      # noqa: E401

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--official", required=True); a = ap.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(H, "..", "..", "icml_outputs", "exp62", "runs"); C = os.path.join(os.path.abspath(a.official), "CoMM"); sys.path.insert(0, os.path.join(H, "..", "exp64_matched_pipelines"))
import pipe64 as P                                                  # noqa: E402
[f(v) for f, v in ((torch.backends.cuda.enable_flash_sdp, False), (torch.backends.cuda.enable_mem_efficient_sdp, False))]
for m, n in {"sentence_transformers": ("SentenceTransformer",), "sentence_transformers.util": ("batch_to_device",), "lavis": (), "lavis.models": ("load_model",), "gdown": ()}.items():
    q = types.ModuleType(m); [setattr(q, k, None) for k in n]; sys.modules[m] = q
sys.path.insert(0, C)
from models.mmfusion import MMFusion                                # noqa: E402
from models.transformer import Transformer                          # noqa: E402
from pl_modules.comm import CoMM                                    # noqa: E402

name = dict(mosei="mosei_multitask")
for f in sorted(glob.glob(os.path.join(RUNS, "*", "comm_s*", "net.pth"))):
    o = os.path.join(os.path.dirname(f), "features.npz"); ds = f.split(os.sep)[-3]
    if os.path.exists(o):
        continue
    d = P.A.Official(name.get(ds, ds), "C"); sd = torch.load(f, map_location="cpu", weights_only=True); enc = MMFusion([Transformer(d.dim[k], 40, max_seq_length=50, positional_encoding=False, return_seq=True) for k in (1, 2)], [None, None], embed_dim=40); net = CoMM(enc, CoMM._build_mlp(40, 512, 256), {}, dict(temperature=.1)); net.load_state_dict(sd); net = net.cuda().eval(); out = {}
    with torch.no_grad():
        for s in ("train", "valid", "test"):
            for j in range(0, len(d.len[s]), 64):
                x = [d.clean(s, k, np.arange(j, min(j + 64, len(d.len[s]))))[..., :-1] for k in (1, 2)]; z = net.encoder(x, mask_modalities=net.gen_all_possible_masks(2))
                for k, v in zip(("v", "t", "cat"), z):
                    out.setdefault(f"{s}_{k}", []).append(v.cpu()); out.setdefault(f"{s}_p{k}", []).append(net.head(v).cpu())
    out = {k: torch.cat(v).numpy() for k, v in out.items()}; np.savez_compressed(o, **out)
    from evaluation.linear_probe import train_linear_probe
    t = {s: torch.as_tensor(d.y[s][:, 0]).cuda() for s in ("train", "valid", "test")}; X = {s: torch.as_tensor(out[f"{s}_cat"]).cuda() for s in t}; c = train_linear_probe(X["train"], t["train"], X["valid"], t["valid"], True, False, max_iter=100, combine_trainval=True, use_sklearn=False, multilabel=False, fastsearch=False); p = c.predict(X["test"]).cpu().numpy(); y = d.y["test"][:, 0]; print(ds, os.path.basename(os.path.dirname(f)), f"balanced {50 * ((p[y == 1] == 1).mean() + (p[y == 0] == 0).mean()):.1f}, result.json {100 * json.load(open(os.path.join(os.path.dirname(f), 'result.json')))['trained']['acc1']:.1f}", flush=True)
