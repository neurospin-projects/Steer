"""Exp64 part C: what is available to the trained models besides content? Test split, no training.
  length     R2 of the sequence length read by ridge regression (fitted on train) from h1, h2 and the shared heads
  padding    mean cosine between the embeddings of the same sample with the padding of its batch and with 50 frames (1 = padding does not matter)
  retrieval  of the true partner among 32 candidates (chance 3.1 %): random, of equal length, of the same video (8 candidates, 12.5 %); length share of the shared loss (retrieval53.py, batches of 64)
Scores between modalities: matched models r1.r2; official FactorCL-SSL its own shared critic; official "SimCLR" its two heads; CoMM the projections of each modality alone (its loss compares each of them with the fusion, not with each other).
    python3 shortcut64.py --family C --dataset mosi   -> tables/shortcut_<family>_<dataset>.json"""
import argparse
import json
import os
import sys

import numpy as np
import torch

import pipe64 as P

ap = argparse.ArgumentParser(); ap.add_argument("--family", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44]); a = ap.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(P.D.ROOT, "icml_outputs"); ds = a.dataset; P.install(a.family, ds, os.path.join(B, "exp64", a.family))
sys.path[:0] = [os.path.join(H, "..", "exp58_realdata_steer")]
import eval58 as EV                                                 # noqa: E402
import retrieval53 as RT                                            # noqa: E402

d = P.A.Official(ds, a.family); ln = d.len["test"]; g = d.group["test"]; g = np.array([v.strip("b'").rsplit("_", 1)[0] for v in g]) if ds == "mosi" else g; RT.KN = 31; ret = RT.Retrieval(ln, g, batch=64); out = {}; nz = lambda v: torch.nn.functional.normalize(v.double(), dim=1)      # noqa: E731


def r2(Z, k):
    A, C = Z["train"][k].double(), Z["test"][k].double(); mu, sd = A.mean(0), A.std(0).clamp(min=1e-8); A, C = (A - mu) / sd, (C - mu) / sd; y = torch.as_tensor(d.len["train"], device=A.device).double(); w = torch.linalg.solve(A.T @ A + 1.0 * torch.eye(A.shape[1], device=A.device, dtype=A.dtype), A.T @ (y - y.mean())); t = torch.as_tensor(ln, device=A.device).double(); return float(1 - ((C @ w + y.mean() - t) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def summary(s, tau):
    """s: score matrix (vision x text) divided by the temperature of the model"""
    o = ret(s * RT.TAU, torch.eye(len(s), device=s.device, dtype=s.dtype), ci=False); return o


@torch.no_grad()
def full(m, lam):
    """embeddings of the test split when every sequence is padded to the stored length"""
    raw = d._raw; T = d.X["test", 1].shape[1]; d._raw = lambda s, i: (d.valid[s][i, :T], {k: d.X[s, k][i, :T] for k in (1, 2)}); r = P.features(m, d, "test", lam); d._raw = raw; return r


for seed in a.seeds:
    for name in ("untrained", "SimCLR", "P", "A1", "54E"):
        f = os.path.join(B, "exp64", a.family, "exp58", "runs", ds, f"{name}_s{seed}")
        if name != "untrained" and not os.path.exists(os.path.join(f, "DONE")) or name == "untrained" and seed != 42:
            continue
        plain = name in ("untrained", "SimCLR", "P"); m = P.N.make(d, 42, "cuda", plain); m = m if name == "untrained" else P.N.load(m, f); P.N.mode(m, False)
        for p in ("C",) if plain else ("C", "R", "U1", "U2"):
            lam = EV.PREFS[p]; Z = {s: P.features(m, d, s, lam) for s in ("train", "test")}; W = full(m, lam); out[f"{name}@{seed}@{p}"] = dict(length={k: r2(Z, k) for k in ("h1", "h2", "r1", "r2")}, padding={k: float((nz(W[k]) * nz(Z["test"][k])).sum(1).mean()) for k in ("h1", "h2")}, shared=summary(nz(Z["test"]["r1"]) @ nz(Z["test"]["r2"]).T / RT.TAU, RT.TAU) if name not in ("SimCLR",) else None)
    for run in ("factorcl_ssl", "factorcl_simclr") if a.family == "F" else ("comm",):
        f = os.path.join(B, "exp62", "runs", ds.replace("_multitask", ""), f"{run}_s{seed}")
        if not os.path.exists(os.path.join(f, "features.npz")):
            continue
        q = np.load(os.path.join(f, "features.npz")); K = ("h1", "h2") if a.family == "F" else ("v", "t", "cat"); Z = {s: {k: torch.as_tensor(q[f"{s}_{k}"], device="cuda") for k in K} for s in ("train", "test")}; w = torch.load(os.path.join(f, "net.pth"), map_location="cuda", weights_only=True); T = lambda k: torch.as_tensor(q[f"test_{k}"], device="cuda")      # noqa: E731
        with torch.no_grad():
            if run == "factorcl_ssl":
                c = [k[:-7] for k in w if k.startswith("infonce_x1x2._f.") and k.endswith("weight")]; h2 = Z["test"]["h2"].shape[1]; x, y = T("z1")[:, :Z["test"]["h1"].shape[1]], T("z2")[:, :h2]; s = []
                for i in range(0, len(x), 32):
                    v = torch.cat([x[i:i + 32, None].expand(-1, len(y), -1), y[None].expand(len(x[i:i + 32]), -1, -1)], -1)
                    for j, k in enumerate(c):
                        v = torch.nn.functional.linear(v, w[k + ".weight"], w[k + ".bias"]); v = torch.relu(v) if j < len(c) - 1 else v
                    s.append(v[..., 0].double())
                s = torch.cat(s)
            elif run == "factorcl_simclr":
                hd = lambda n, v: torch.nn.functional.linear(torch.relu(torch.nn.functional.linear(v, w[f"head{n}.0.weight"], w[f"head{n}.0.bias"])), w[f"head{n}.2.weight"], w[f"head{n}.2.bias"]); s = (hd(1, Z["test"]["h1"]) @ hd(2, Z["test"]["h2"]).T).double() / .5      # noqa: E731
            else:
                s = nz(T("pv")) @ nz(T("pt")).T / .1
        out[f"official {run}@{seed}@C"] = dict(length={k: r2(Z, k) for k in K}, shared=summary(s, 1))
os.makedirs(os.path.join(H, "tables"), exist_ok=True); json.dump(out, open(os.path.join(H, "tables", f"shortcut_{a.family}_{ds}.json"), "w"), default=float)
for k, v in out.items():
    r = v["shared"] and v["shared"]["vision_to_text"]; print(k, "length R2", {i: round(x, 2) for i, x in v["length"].items()}, "padding", {i: round(x, 2) for i, x in v.get("padding", {}).items()}, *([list(r), json.dumps(r.get("retrieval", ""), default=float)[:300], "length share", r["length_share"]] if r else []))
