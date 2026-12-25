"""Exp75, MOSEI and UR-FUNNY: the formats missing from the stored cells. H = trained heads (SimCLR, CoMM only; the others are stored), EH = encoders + heads. Format of the Exp58 cells, probe53.py unchanged.
    python3 rep75.py --family own|F|C --dataset humor|mosei_multitask --models 54E@42 … [--fracs 1]      -> icml_outputs/exp75/real/<family>_<humor|mosei|nn>/<model>.npz; nn = MOSEI without neutral samples, from the same features"""
import argparse, json, os, sys, time      # noqa: E401

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--family", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--models", nargs="+", required=True); a = ap.parse_args(); sys.argv = sys.argv[:1]; ds = a.dataset
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", q) for q in ("exp63_official_evaluation", "exp58_realdata_steer", "exp53_realdata", "exp64_matched_pipelines")]
import data53 as D                                                  # noqa: E402
BASE = os.environ.get("STEER_V2_OUT") or os.path.join(D.ROOT, "icml_outputs"); dev = "cuda"; sys.path.append(os.environ.get("COMM_CODE") or os.path.join(D.ROOT, "CoMM"))
if a.family != "own":
    import pipe64 as P64                                            # noqa: E402
    P64.install(a.family, ds, os.path.join(BASE, "exp64", a.family))
import eval63 as E3                                                 # noqa: E402
import eval58 as E8                                                 # noqa: E402
import base58 as BA                                                 # noqa: E402
import probe53 as PR                                                # noqa: E402
if a.family != "own":
    E3.OUT = os.path.join(BASE, "exp64", a.family, "exp63")
data = D.Real(ds, dev); S = D.SPLITS; short = dict(mosei_multitask="mosei").get(ds, ds)
SETS = {short: ({s: np.arange(len(data.y[s])) for s in S}, [str(t) for t in data.tasks])}
if ds == "mosei_multitask":
    raw = E3.raw_sentiment(ds); assert all(len(raw[s]) == len(data.y[s]) and ((raw[s] > 0) == (data.y[s][:, 0] > 0)).all() for s in S), "row order"; SETS["nn"] = ({s: np.flatnonzero(raw[s] != 0) for s in S}, ["non-neutral sentiment"])


def head(w, z):
    """CoMM's projection head in evaluation mode, from its weights (3 linear layers, batch norm and ReLU after the first two)"""
    L = sorted({k.rsplit(".", 1)[0] for k in w if k.startswith("head.")}, key=lambda k: (int("".join(c for c in k if c.isdigit())), "bn" in k)); assert len(L) == 5, L
    for k in L:
        z = (z - w[k + ".running_mean"]) / (w[k + ".running_var"] + 1e-5).sqrt() * w[k + ".weight"] + w[k + ".bias"] if k + ".running_mean" in w else z @ w[k + ".weight"].T + w[k + ".bias"]; z = torch.relu(z) if k + ".running_mean" in w else z
    return z


def reps(name):
    """-> {preference: {split: blocks}}, blocks of E, blocks of H, formats to compute"""
    m, sd = name.split("@")
    if a.family != "own" and m in ("CoMM", "FactorCL"):
        f = os.path.join(BASE, "exp62", "runs", ds.replace("_multitask", ""), f"{'comm' if m == 'CoMM' else 'factorcl_ssl'}_s{sd}"); q = np.load(os.path.join(f, "features.npz")); T = lambda s, k: torch.as_tensor(q[f"{s}_{k}"], device=dev)      # noqa: E731
        if m == "FactorCL":
            assert all(((q[f"{s}_y_raw"].reshape(len(data.y[s]), -1)[:, 0] > 0) == (data.y[s][:, 0] > 0)).all() for s in S), "row order"; return {"C": {s: dict(h1=T(s, "h1"), h2=T(s, "h2"), z1=T(s, "z1"), z2=T(s, "z2")) for s in S}}, ("h1", "h2"), ("cat",), ("EH",)
        w = torch.load(os.path.join(f, "net.pth"), map_location=dev, weights_only=True); return {"C": {s: dict(cat=T(s, "cat"), p=head(w, T(s, "cat").float())) for s in S}}, ("cat",), ("p",), ("H", "EH")
    R, own = E8.representations("exp58/" + name, data, dev)
    if m == "CoMM":
        w = torch.load(os.path.join(BASE, "exp58", "runs", ds, f"CoMM_s{sd}", "net.pth"), map_location=dev, weights_only=True); [z.update(p=head(w, z["cat"].float())) for z in R["C"].values()]; return R, ("cat",), ("p",), ("H", "EH")
    if m == "FactorCL":
        return R, ("h1", "h2"), ("cat",), ("EH",)
    return R, ("h1", "h2"), ("u1", "u2") if m == "SimCLR" else ("r1", "u1", "r2", "u2"), ("H", "EH") if m == "SimCLR" else ("EH",)


for name in a.models:
    todo = {k: os.path.join(BASE, "exp75", "real", f"{a.family}_{k}", name + ".npz") for k in SETS}; todo = {k: p for k, p in todo.items() if not os.path.exists(p)}; t0 = time.time()
    if not todo:
        continue
    with torch.no_grad():
        R, e, h, form = reps(name)
        if name.startswith("FactorCL") and a.family != "own":
            [z.update(cat=torch.cat([z["z1"], z["z2"]], 1)) for z in R["C"].values()]
    for k, fp in todo.items():
        keep, T = SETS[k]; at = {s: torch.as_tensor(keep[s], device=dev) for s in S}; Y = {s: torch.as_tensor(data.y[s][keep[s]][:, :len(T)].T, device=dev) for s in S}; g = np.asarray(data.group["train"])[keep["train"]]; rows, M, bits = [], {}, []
        for p, Z in R.items():
            for f in form + (("check",) if p == "C" else ()):                     # check = E at the centroid, already stored
                X = {s: PR.join([Z[s][b][at[s]] for b in dict(H=h, EH=e + h, check=e)[f]]) for s in S}
                for fr in ((1.,) if f == "check" else (.05, .1, 1.)):
                    for sub in range(5 if fr < 1 else 1):
                        i = PR.subset(g, fr, sub); q, s = PR.fit_eval(X["train"][i], Y["train"][:, i], {v: (X[v], Y[v]) for v in ("valid", "test")}, group=g[i], cv_seed=sub); rows.append(dict(pref=p, rep=f, frac=fr, subset=sub, n=len(i), dim=X["train"].shape[1])); bits.append(np.packbits((s["test"] > 0).cpu().numpy(), axis=-1)); [M.setdefault(f"{u}_{n}", []).append(v.cpu().numpy().astype(np.float32)) for u in q for n, v in q[u].items()]
        os.makedirs(os.path.dirname(fp), exist_ok=True); np.savez_compressed(fp + ".tmp.npz", rows=json.dumps(rows), tasks=np.array(T), bits=np.stack(bits), y=np.packbits(Y["test"].cpu().numpy().astype(bool), axis=-1), n=Y["test"].shape[1], group=np.asarray(data.group["test"])[keep["test"]], **{u: np.stack(v) for u, v in M.items()}); os.replace(fp + ".tmp.npz", fp); print("DONE", a.family, k, name, len(rows), "cells, dimensions", {r["rep"]: r["dim"] for r in rows}, f"{time.time() - t0:.0f} s", flush=True)
