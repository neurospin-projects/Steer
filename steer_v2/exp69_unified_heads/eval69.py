"""Exp69: what the stored scores of Exp58/64 lack. One frozen model of one pipeline.
  cells     shared [r1,r2], unique [u1,u2], [r1,u1], [r2,u2]: 16 preferences, 5, 10, 25, 100 %, probe53.py unchanged (+ heads at 100 % as a check against the stored values)
  fixed     classifier fitted at the centroid, applied at the 16 preferences: heads and enc, 10 and 100 %
  official  FactorCL probe (C = 1, train) and CoMM probe (C on validation, refit on train + validation): heads and enc, 16 preferences, all labels
    python3 eval69.py --family own|C|F --dataset mosi --model 54E@42        -> icml_outputs/exp69/real/<family>_<dataset>/<model>.npz"""
import argparse, json, os, sys, time, warnings      # noqa: E401

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--family", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--model", required=True); a = ap.parse_args(); sys.argv = sys.argv[:1]; warnings.filterwarnings("ignore")
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", q) for q in ("exp63_official_evaluation", "exp58_realdata_steer", "exp53_realdata", "exp64_matched_pipelines")]
import data53 as D                                                  # noqa: E402
BASE = os.environ.get("STEER_V2_OUT") or os.path.join(D.ROOT, "icml_outputs"); dev, t0 = "cuda", time.time(); OD = os.path.join(BASE, "exp69", "real", f"{a.family}_{a.dataset}"); fp = os.path.join(OD, a.model + ".npz"); os.makedirs(OD, exist_ok=True)
if os.path.exists(fp):
    sys.exit(0)
sys.path.append(os.environ.get("COMM_CODE") or os.path.join(D.ROOT, "CoMM"))
if a.family != "own":
    import pipe64 as P64                                            # noqa: E402
    P64.install(a.family, a.dataset, os.path.join(BASE, "exp64", a.family))      # before eval58 / eval63, which copy names
import eval63 as E3                                                 # noqa: E402
import eval58 as E8                                                 # noqa: E402
import probe53 as PR                                                # noqa: E402
from sklearn.linear_model import LogisticRegression                 # noqa: E402
from joblib import Parallel, delayed                                # noqa: E402

data = D.Real(a.dataset, dev)
if a.dataset == "mosi":
    data.group = {s: np.array([v.strip("b'").rsplit("_", 1)[0] for v in x]) for s, x in data.group.items()}
if a.family != "own":
    E3.OUT = os.path.join(BASE, "exp64", a.family, "exp63"); assert E8.OUT == os.path.join(BASE, "exp64", a.family)
with torch.no_grad():
    R, own = E8.representations("exp58/" + a.model, data, dev)
Y = {s: torch.as_tensor(data.y[s].T, device=dev) for s in D.SPLITS}; g = data.group["train"]; REPS = dict(shared=("r1", "r2"), unique=("u1", "u2"), r1u1=("r1", "u1"), r2u2=("r2", "u2")); HD, EN = ("r1", "u1", "r2", "u2"), ("h1", "h2"); rows, M, o = [], {}, {}; ok = lambda b: set(b) <= set(own or b)      # noqa: E731
J = lambda Z, b, s: PR.join([Z[s][k] for k in b])      # noqa: E731
for p, Z in R.items():
    for rep, b in (REPS | dict(check_heads=HD)).items():
        if not ok(b):
            continue
        X = {s: J(Z, b, s) for s in Z}
        for fr in ((1.,) if rep == "check_heads" else (.05, .1, .25, 1.)):
            for sub in range(5 if fr < 1 else 1):
                i = PR.subset(g, fr, sub); q, _ = PR.fit_eval(X["train"][i], Y["train"][:, i], {k: (X[k], Y[k]) for k in ("valid", "test")}, group=g[i], cv_seed=sub); rows.append(dict(pref=p, rep=rep, frac=fr, subset=sub)); [M.setdefault(f"{k}_{n}", []).append(v.cpu().numpy().astype(np.float32)) for k in q for n, v in q[k].items() if n in ("bal", "acc", "f1", "auc", "ce")]
print(a.family, a.dataset, a.model, f"cells {len(rows)}, {time.time() - t0:.0f} s", flush=True)
fx = []
for rep, b in (("heads", HD), ("enc", EN)):
    if len(R) == 1 or not ok(b):
        continue
    X = {s: J(R["C"], b, s) for s in D.SPLITS}; V = {f"{s}|{p}": (J(Z, b, s), Y[s]) for p, Z in R.items() for s in ("valid", "test")}
    for fr in (.1, 1.):
        for sub in range(5 if fr < 1 else 1):
            i = PR.subset(g, fr, sub); q, _ = PR.fit_eval(X["train"][i], Y["train"][:, i], V, group=g[i], cv_seed=sub); c = (q["valid|C" if fr == 1 else "cv"]["bal"].round(decimals=6) - 1e-6 * q["valid|C" if fr == 1 else "cv"]["ce"]).argmax(1)
            for p in R:
                for t, n in enumerate(data.tasks):
                    fx.append(dict(pref=p, rep=rep, frac=fr, subset=sub, task=str(n), valid=100 * float(q[f"valid|{p}"]["bal"][t, c[t]]), test=100 * float(q[f"test|{p}"]["bal"][t, c[t]])))
print("fixed classifier", f"{time.time() - t0:.0f} s", flush=True)
raw = E3.raw_sentiment(a.dataset); lab = {"gt0": {s: data.y[s][:, 0] for s in D.SPLITS}} | ({} if raw is None else {"ge0": {s: (raw[s] >= 0).astype(np.int64) for s in raw}}); off, jb = [], []
for p, Z in R.items():
    for rep, b in (("heads", HD), ("enc", EN)):
        if ok(b):
            X = {s: torch.cat([Z[s][k] for k in b], 1).float() for s in Z}
            for ln, y in lab.items():
                t = {s: torch.as_tensor(y[s], device=dev) for s in y}; c = E3.train_linear_probe(X["train"], t["train"], X["valid"], t["valid"], True, False, max_iter=100, combine_trainval=True, use_sklearn=False, multilabel=False, fastsearch=False); off.append(dict(pref=p, rep=rep, label=ln, protocol="comm", C=float(c.C)) | E3.two(y["test"], c.predict(X["test"]).cpu().numpy())); jb.append((p, rep, ln, {s: v.cpu().numpy() for s, v in X.items()}, y))


def fcl(p, rep, ln, X, y):
    warnings.filterwarnings("ignore"); c = LogisticRegression(max_iter=200).fit(X["train"], y["train"]); return dict(pref=p, rep=rep, label=ln, protocol="factorcl", C=1.) | E3.two(y["test"], c.predict(X["test"])) | {f"valid_{k}": v for k, v in E3.two(y["valid"], c.predict(X["valid"])).items()}


off += Parallel(int(os.environ.get("JOBS", 8)))(delayed(fcl)(*q) for q in jb)
np.savez_compressed(fp + ".tmp.npz", rows=json.dumps(rows), tasks=np.array(data.tasks), fixed=json.dumps(fx), official=json.dumps(off), **{k: np.stack(v) for k, v in M.items()}); os.replace(fp + ".tmp.npz", fp); print("DONE", a.family, a.dataset, a.model, f"{time.time() - t0:.0f} s", flush=True)
