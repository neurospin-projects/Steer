"""Exp63 (Stage 2): our existing frozen Exp53/58 models scored with the two published downstream protocols, on identical features. Evaluation-only adaptation: training, encoder and preprocessing stay those of Exp58.
  factorcl   notebook cell 14: LogisticRegression(max_iter=200), C = 1, fitted on TRAIN only, features as they are, ordinary accuracy; MOSEI label sentiment >= 0
  comm       CoMM's own evaluation/linear_probe.py: C chosen on validation (two-stage sweep), refit on TRAIN + VALIDATION, features as they are, balanced accuracy; label sentiment > 0
  ours       Exp58: per-block L2 norm, standardised, balanced class weights, C chosen on validation, fitted on train, balanced accuracy, label > 0
For every protocol both labels and both metrics are stored, so each change can be isolated. 100 % of the training labels, and 10 and 5 % (3 subsets, main representations). "comm" and "ours" always use all validation labels here: this is the published rule, not the strict budget of Exp58.
    python3 eval63.py --dataset humor --models exp58/P exp58/54E@43 raw untrained"""
import argparse
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "exp58_realdata_steer"), os.path.join(H, "..", "exp53_realdata")]; warnings.filterwarnings("ignore")
import data53 as D                                                  # noqa: E402
import eval58 as EV                                                 # noqa: E402
import probe53 as PR                                                # noqa: E402
from sklearn.linear_model import LogisticRegression                 # noqa: E402
sys.path.append(os.environ.get("COMM_CODE") or os.path.join(D.ROOT, "CoMM"))
from evaluation.linear_probe import train_linear_probe              # noqa: E402

REPS = dict(EV.REPS); PREFS = ("C", "R", "U1", "U2"); FEW = (.1, .05); FEW_REPS = ("enc", "heads", "h1", "h2", "cat"); OUT = os.path.join(EV.OUT, "exp63")


def raw_sentiment(ds):
    """continuous sentiment in the row order of data53 (None for UR-FUNNY and MUsTARD)"""
    if not ds.startswith("mos"):
        return None
    f = os.path.join(OUT, f"sentiment_{ds}.npz")
    if not os.path.exists(f):
        raw = pickle.load(open(D.data_path(ds), "rb")); r = {}
        for s in D.SPLITS:
            d = raw[s]; k = np.asarray(d["text"]).reshape(len(d["text"]), -1).sum(1) != 0; r[s] = np.asarray(d["labels"], np.float32).reshape(len(k), -1)[k, 0]
        os.makedirs(OUT, exist_ok=True); np.savez(f, **r)
    return dict(np.load(f))


def two(y, p):
    y, p = y.astype(bool), p.astype(bool); return dict(acc=100 * float((y == p).mean()), bal=50 * float(p[y].mean() + (~p[~y]).mean()), positive=100 * float(p.mean()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--models", nargs="+", required=True); a = ap.parse_args(); dev = "cuda"; data = D.Real(a.dataset, dev); raw = raw_sentiment(a.dataset); lab = {"gt0": {s: data.y[s][:, 0] for s in D.SPLITS}}; o = os.path.join(OUT, a.dataset); os.makedirs(o, exist_ok=True)
    if raw is not None:
        assert all(((raw[s] > 0) == lab["gt0"][s]).all() for s in raw); lab["ge0"] = {s: (raw[s] >= 0).astype(np.int64) for s in raw}
    for name in a.models:
        fp = os.path.join(o, name.replace("/", "__") + ".json"); t0 = time.time(); rows = []
        if os.path.exists(fp):
            continue
        with torch.no_grad():
            R, own = EV.representations(name, data, dev)
        for p in [q for q in PREFS if q in R]:
            Z = R[p]
            for rep, blocks in REPS.items():
                if not set(blocks) <= set(Z["train"]) or (own and not set(blocks) <= set(own)):
                    continue
                X = {s: torch.cat([Z[s][b] for b in blocks], 1).float() for s in Z}; J = {s: PR.join([Z[s][b] for b in blocks]) if name != "raw" else X[s].double() for s in Z}; N = {s: v.cpu().numpy() for s, v in X.items()}
                for ln, y in lab.items():
                    t = {s: torch.as_tensor(y[s], device=dev) for s in y}
                    for fr, sub in [(1., 0)] + ([(f, k) for f in FEW for k in range(3)] if rep in FEW_REPS else []):
                        i = PR.subset(data.group["train"], fr, sub); it = torch.as_tensor(i, device=dev); base = dict(pref=p, rep=rep, dim=X["train"].shape[1], label=ln, frac=fr, subset=sub, n=len(i))
                        if len(set(y["train"][i])) < 2:
                            continue
                        c = LogisticRegression(max_iter=200).fit(N["train"][i], y["train"][i]); rows.append(base | dict(protocol="factorcl", C=1.0) | two(y["test"], c.predict(N["test"])))
                        c = train_linear_probe(X["train"][it], t["train"][it], X["valid"], t["valid"], True, False, max_iter=100, combine_trainval=True, use_sklearn=False, multilabel=False, fastsearch=False); rows.append(base | dict(protocol="comm", C=float(c.C)) | two(y["test"], c.predict(X["test"]).cpu().numpy()))
                        M, S = PR.fit_eval(J["train"][it], t["train"][it][None], {s: (J[s], t[s][None]) for s in ("valid", "test")}); k = int(M["valid"]["bal"][0].argmax()); rows.append(base | dict(protocol="ours", C=PR.CS[k]) | two(y["test"], (S["test"][0, k] > 0).cpu().numpy()))
        json.dump(rows, open(fp + ".tmp", "w")); os.replace(fp + ".tmp", fp); print(a.dataset, name, len(rows), f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
