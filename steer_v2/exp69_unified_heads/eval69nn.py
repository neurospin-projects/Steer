"""Exp69, second protocol: MOSEI sentiment WITHOUT the neutral samples (raw sentiment 0 removed from training, validation and test of the probe; label = sentiment > 0). Frozen networks, probe53.py unchanged, same rule for the labelled subsets, drawn among the non-neutral samples.
    python3 eval69nn.py --family own|F|C      -> icml_outputs/exp69/nn/<family>/<model>@<seed>.npz, in the format of the Exp58 cells"""
import argparse, json, os, sys, time      # noqa: E401

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--family", required=True); ap.add_argument("--models", nargs="*", default=None); a = ap.parse_args(); sys.argv = sys.argv[:1]; ds = "mosei_multitask"
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", q) for q in ("exp63_official_evaluation", "exp58_realdata_steer", "exp53_realdata", "exp64_matched_pipelines")]
import data53 as D                                                  # noqa: E402
BASE = os.environ.get("STEER_V2_OUT") or os.path.join(D.ROOT, "icml_outputs"); dev = "cuda"; OD = os.path.join(BASE, "exp69", "nn", a.family); os.makedirs(OD, exist_ok=True); sys.path.append(os.environ.get("COMM_CODE") or os.path.join(D.ROOT, "CoMM"))
if a.family != "own":
    import pipe64 as P64                                            # noqa: E402
    P64.install(a.family, ds, os.path.join(BASE, "exp64", a.family))
import eval63 as E3                                                 # noqa: E402
import eval58 as E8                                                 # noqa: E402
import probe53 as PR                                                # noqa: E402
if a.family != "own":
    E3.OUT = os.path.join(BASE, "exp64", a.family, "exp63")
data = D.Real(ds, dev); raw = E3.raw_sentiment(ds); keep = {s: np.flatnonzero(raw[s] != 0) for s in D.SPLITS}
for s in D.SPLITS:
    assert len(raw[s]) == len(data.y[s]) and ((raw[s] > 0) == (data.y[s][:, 0] > 0)).all(), "row order"
Y = {s: torch.as_tensor(data.y[s][keep[s], :1].T, device=dev) for s in D.SPLITS}; G = {s: np.asarray(data.group[s])[keep[s]] for s in D.SPLITS}; at = {s: torch.as_tensor(keep[s], device=dev) for s in D.SPLITS}
print(a.family, {s: dict(all=len(raw[s]), non_neutral=len(keep[s]), positive=round(float(Y[s].double().mean()), 3)) for s in D.SPLITS}, "videos shared by train and test:", len(set(G["train"]) & set(G["test"])), flush=True)
OFF = {"F": ("FactorCL", "factorcl_ssl"), "C": ("CoMM", "comm")}.get(a.family); names = a.models or [f"{m}@{s}" for s in (42, 43, 44) for m in ("P", "A1", "54E", "SimCLR") + (("CoMM", "FactorCL") if OFF is None else (OFF[0],))] + ["raw@42"]


def reps(name):
    m, sd = name.split("@")
    if OFF and m == OFF[0]:
        q = np.load(os.path.join(BASE, "exp62", "runs", "mosei", f"{OFF[1]}_s{sd}", "features.npz")); T = lambda s, k: torch.as_tensor(q[f"{s}_{k}"], device=dev)      # noqa: E731
        if a.family == "F":
            assert all(((q[f"{s}_y_raw"].reshape(len(raw[s]), -1)[:, 0] > 0) == (raw[s] > 0)).all() for s in D.SPLITS); return {"C": {s: dict(cat=torch.cat([T(s, "z1"), T(s, "z2")], 1), h1=T(s, "h1"), h2=T(s, "h2")) for s in D.SPLITS}}, None
        return {"C": {s: dict(cat=T(s, "cat")) for s in D.SPLITS}}, None
    return E8.representations("raw" if m == "raw" else f"exp58/{name}", data, dev)


for name in names:
    fp = os.path.join(OD, name + ".npz"); t0 = time.time()
    if os.path.exists(fp):
        continue
    with torch.no_grad():
        R, own = reps(name)
    rows, M, bits = [], {}, []
    for p, Z in R.items():
        for rep, bl in E8.REPS.items():
            if not set(bl) <= set(Z["train"]) or (own and not set(bl) <= set(own)):
                continue
            X = {s: (PR.join([Z[s][b] for b in bl]) if name[:3] != "raw" else torch.cat([Z[s][b] for b in bl], 1).double())[at[s]] for s in D.SPLITS}
            for fr in (.05, .1, .25, 1.):
                for sub in range(5 if fr < 1 else 1):
                    i = PR.subset(G["train"], fr, sub); q, s = PR.fit_eval(X["train"][i], Y["train"][:, i], {k: (X[k], Y[k]) for k in ("valid", "test")}, group=G["train"][i], cv_seed=sub); rows.append(dict(pref=p, rep=rep, frac=fr, subset=sub, n=len(i), dim=X["train"].shape[1])); bits.append(np.packbits((s["test"] > 0).cpu().numpy(), axis=-1)); [M.setdefault(f"{k}_{n}", []).append(v.cpu().numpy().astype(np.float32)) for k in q for n, v in q[k].items()]
    np.savez_compressed(fp + ".tmp.npz", rows=json.dumps(rows), tasks=np.array(["non-neutral sentiment"]), bits=np.stack(bits), y=np.packbits(Y["test"].cpu().numpy().astype(bool), axis=-1), n=Y["test"].shape[1], group=G["test"], **{k: np.stack(v) for k, v in M.items()}); os.replace(fp + ".tmp.npz", fp); print("DONE", a.family, name, len(rows), f"cells {time.time() - t0:.0f} s", flush=True)
