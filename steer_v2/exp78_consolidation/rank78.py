"""Effective rank (exponential of the entropy of the singular values) and total variance of the normalised representations at the 16 preferences, on test images; no label.
python3 rank78.py --data tri|mm|av --model A1@42        -> icml_outputs/exp78/rank/<data>_<model>.json"""
import argparse, json, os, sys      # noqa: E401

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--model", required=True); a = ap.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); X = os.environ.get("STEER_V2_OUT") or os.path.join(H, "..", "..", "icml_outputs"); OD = os.path.join(X, "exp78", "rank"); os.makedirs(OD, exist_ok=True); n, sd = a.model.split("@"); GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)] + [(1 / 3,) * 3]; o = {}; dev = "cuda"
BL = dict(h1=("h1",), h2=("h2",), r1=("r1",), r2=("r2",), u1=("u1",), u2=("u2",), enc=("h1", "h2"), heads=("r1", "u1", "r2", "u2"))


def stat(Z):
    """Z {block: rows}: every block L2-normalised, joined, divided by the root of the number of blocks (total variance between 0 and 1)"""
    r = {}
    for k, bl in BL.items():
        if set(bl) <= set(Z):
            z = torch.cat([torch.nn.functional.normalize(torch.as_tensor(Z[b], device=dev).double(), dim=1) for b in bl], 1) / len(bl) ** .5; z = z - z.mean(0); s = torch.linalg.svdvals(z); p = s / s.sum(); r[k] = [float(torch.exp(-(p * torch.log(p + 1e-12)).sum())), float((z * z).sum(1).mean())]
    return r


key = lambda p: "|".join(f"{v:.4g}" for v in p)      # noqa: E731
if a.data == "tri":
    t = f"{n}_s{sd}"; R = os.path.join(X, "exp7071", "tri", t) if n[0] == "E" else os.path.join(X, "exp56", t) if sd != "42" else os.path.join(X, "exp69", "tri_root"); F = os.path.join(R, "features", t if n[0] == "E" or sd != "42" else n); au = json.load(open(os.path.join(F, "audit.json"))); e = au["split_edges"]
    for p, lam in au["preferences"].items(): o[key(lam)] = stat({b: np.load(os.path.join(F, f"{p}__{b}.npy"), mmap_mode="r")[e[3]:e[4]] for b in au["blocks"]})      # noqa: E701
elif a.data == "mm":
    long = {"E70": "54E_iso", "E71": "54E_h71"}.get(n, n); root = os.path.join(X, {"E70": "exp70", "E71": "exp71"}.get(n, "exp67")); sys.argv = ["eval67.py", "--model", f"{long}@{sd}", "--root", root, "--track", "none"]; sys.path.insert(0, os.path.join(H, "..", "exp67_mmimdb")); import eval67 as E      # noqa: E402,E702
    for p, Z in E.features(): o[key(E.PREFS[p])] = stat(Z["test"])      # noqa: E701
else:
    sys.path.insert(0, os.path.join(H, "..", "exp72_avmnist")); sys.argv = sys.argv[:1]; import pipe72 as P      # noqa: E402,E702
    P.install(P.M.BASE); import eval58 as E8      # noqa: E402,E702
    E8.OUT = P.M.BASE; data = P.TR.D.Real("avmnist", dev)
    with torch.no_grad(): R, _ = E8.representations(f"exp58/{n}@{sd}", data, dev)      # noqa: E701
    VT = {"C": (1 / 3,) * 3, "R": (1, 0, 0), "U1": (0, 1, 0), "U2": (0, 0, 1)}
    for p, Z in R.items(): o[key(VT.get(p) or [float(v) for v in str(p)[1:].split("_")])] = stat({b: z for b, z in Z["test"].items() if b in ("h1", "h2", "r1", "r2", "u1", "u2")})      # noqa: E701
json.dump(o, open(os.path.join(OD, f"{a.data}_{a.model}.json"), "w")); print("DONE", a.data, a.model, len(o), {k: [round(v, 2) for v in q] for k, q in o[key(GRID[-1])].items()} if key(GRID[-1]) in o else list(o)[:3], flush=True)
