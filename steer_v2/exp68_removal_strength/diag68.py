"""Exp68 diagnostics, no labels: effective rank, variance and its decomposition for h1, h2 at the 16 preferences, validation films, all strengths and seeds.   python3 diag68.py -> icml_outputs/exp68/eval/diag.json
Reference of the decomposition: raw frozen CLIP features of the OTHER modality, the same for every model (the penalty itself uses the learned reference of each run). B/V = share explained by the other modality, W/V = rest"""
import json
import os
import sys

import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp67_mmimdb"))
import data67 as M                                                  # noqa: E402
import pipe67 as K                                                  # noqa: E402

Q = K.TR.Q; dev = "cuda"; R68 = os.path.join(M.BASE, "..", "exp68"); GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)] + [(1 / 3,) * 3]; K.install(M.BASE); D = M.MMIMDB(dev, ("valid",), train=False); n = len(D.len["valid"]); Z = np.load(os.path.join(M.DATA, "clean_valid_pooled.npz")); REF = {1: torch.as_tensor(Z["text_mean"], device=dev), 2: torch.as_tensor(Z["image_cls"], device=dev)}; gen = np.random.default_rng(0).permutation(n)[:n // 512 * 512].reshape(-1, 512); IM = torch.arange(512, device=dev); NB = {(k, b): Q.neighbours(REF[k][torch.as_tensor(i, device=dev)].float(), IM) for k in (1, 2) for b, i in enumerate(gen)}; O = {}      # noqa: E702
for c, name, root in ((0, "A1", M.BASE), (10, "54E_m010", R68), (25, "54E_m025", R68), (50, "54E_m050", R68), (100, "54E", M.BASE)):
    for s in (42, 43, 44):
        d = os.path.join(root, "exp58", "runs", "mmimdb", f"{name}_s{s}")
        if not os.path.exists(os.path.join(d, "DONE")): print("missing", d); continue      # noqa: E701,E702
        m = K.N.load(K.N.make(D, 0, dev, False), d); r, med = [], {}
        for l in GRID[::-1]:                                         # centroid first: its median distance is the bandwidth of every preference
            o = {}
            for k in (1, 2):
                with torch.no_grad(): h = torch.cat([K.encode(m, k, D.clean("valid", k, np.arange(i, min(n, i + 512))), l) for i in range(0, n, 512)]).float()      # noqa: E701
                u = torch.nn.functional.normalize(h, dim=1); med.setdefault(k, Q.median_sqdist(u)); v = np.mean([[float(q) for q in Q.decompose(Q.gram(u[torch.as_tensor(i, device=dev)], med[k], "combo"), NB[k, b], IM)] for b, i in enumerate(gen)], 0); o |= {f"rank{k}": K.TR.erank(h), f"var{k}": float(h.var(0).sum()), f"unitvar{k}": float(u.var(0).sum()), f"V{k}": v[0], f"W{k}": v[1], f"B{k}": v[2]}
            r.append(o)
        O[f"{c}|{s}"] = r[::-1]; print(name, s, {k: round(v, 3) for k, v in r[0].items()}, flush=True)
os.makedirs(os.path.join(R68, "eval"), exist_ok=True); json.dump(dict(prefs=GRID, diag=O), open(os.path.join(R68, "eval", "diag.json"), "w"))
