"""Exp65 complementarity probes (EXP65_PROTOCOL.md).   python3 comp65.py --dataset humor --models specialists P@42 54E@42        [--family C|F: models and data of Exp64]
--preferences: only alone / paired / shuffled, at the 16 preferences, 10 and 100 % of the labels.   Output: exp65[/<family>]/<dataset>/<model>[_preferences].npz"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__)); BASE = os.environ.get("STEER_V2_OUT") or os.path.join(H, "..", "..", "icml_outputs"); ap = argparse.ArgumentParser(); ap.add_argument("--family", default=""); ap.add_argument("--dataset", required=True); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--preferences", action="store_true"); a = ap.parse_args(); ds = a.dataset
if a.family:
    sys.path[:0] = [os.path.join(H, "..", "exp64_matched_pipelines")]; import pipe64 as P; P.install(a.family, ds, os.path.join(BASE, "exp64", a.family))      # noqa: E702
sys.path[:0] = [os.path.join(H, "..", "exp58_realdata_steer"), os.path.join(H, "..", "exp53_realdata")]
import data53 as D                                                  # noqa: E402
import eval58 as EV                                                 # noqa: E402
import probe53 as PR                                                # noqa: E402

FINE = (1e-4, 1e-3, .01, .1, 1., 10.); RULES = {"existing": ((1.,), PR.CS), "wide_C": ((1.,), FINE), "no_block_norm": ((1.,), PR.CS), "block_weight": ((0., .1, .3, 1.), PR.CS), "pca": ((1.,), PR.CS)}


def fit(A, B, nA, y, yt, group, seed, rule):
    """A labelled rows, B test rows (joined, the first nA columns are X) -> balanced accuracy per task, answers"""
    W, cs = RULES[rule]; f = torch.as_tensor(PR.folds(group, seed), device=A.device); cv = []; S = []
    for w in W:
        k = torch.ones(A.shape[1], dtype=A.dtype, device=A.device); k[nA:] = w; s = torch.zeros(len(y), len(cs), len(A), dtype=A.dtype, device=A.device)
        for q in range(5):
            u, v = f != q, f == q; t = PR.standard(A[u]); c, b = PR.logistic(t(A[u]) * k, y[:, u], cs); s[..., v] = c @ (t(A[v]) * k).T + b[..., None]
        cv.append(PR.metrics(y[:, None], s)["bal"]); t = PR.standard(A); c, b = PR.logistic(t(A) * k, y, cs); S.append(c @ (t(B) * k).T + b[..., None])
    i = torch.cat(cv, 1).argmax(1); s = torch.cat(S, 1)[torch.arange(len(y)), i]; return PR.metrics(yt, s)["bal"].cpu().numpy(), (s > 0).cpu().numpy()


def main():
    dev = "cuda"; data = D.Real(ds, dev); Y = {s: torch.as_tensor(data.y[s].T, device=dev) for s in ("train", "test")}; g = data.group["train"]
    if ds == "mosi":
        g = np.array([v.strip("b'").rsplit("_", 1)[0] for v in g]); data.group["test"] = np.array([v.strip("b'").rsplit("_", 1)[0] for v in data.group["test"]])
    U = EV.representations("untrained", data, dev)[0]["C"]; raw = EV.representations("raw", data, dev)[0]["C"]; o = os.path.join(BASE, "exp65", a.family, ds); os.makedirs(o, exist_ok=True); small = ds in ("mosi", "sarcasm"); nrm = lambda z: torch.nn.functional.normalize(z.double(), dim=1)      # noqa: E731
    for name in a.models:
        fp = os.path.join(o, name.replace("/", "_") + ("_preferences" if a.preferences else "") + ".npz"); t0 = time.time()
        if os.path.exists(fp):
            continue
        if name == "specialists":
            q = {k: EV.representations(f"exp53/{m}", data, dev)[0]["C"] for k, m in ((1, "vision"), (2, "text"))}; R = {"C": {s: {"h1": q[1][s]["h1"], "h2": q[2][s]["h2"]} for s in D.SPLITS}}
        else:
            R = EV.representations(name if "/" in name or name == "untrained" else "exp58/" + name, data, dev)[0]
        rows, bal, bits = [], [], []
        for p, Z in (R.items() if a.preferences else [("C", R["C"])]):
            for x, z in ((2, 1), (1, 2)):
                X, V = ({s: Z[s][f"h{k}"].double() for s in ("train", "test")} for k in (x, z)); mu = V["train"].mean(0); L = torch.linalg.cholesky(torch.cov(V["train"].T) + 1e-9 * torch.eye(V["train"].shape[1], device=dev, dtype=torch.float64)); con = [("alone", 0, None), ("paired", 0, V)]
                for r in range(5):
                    G = torch.Generator(dev).manual_seed(100 + r); con.append(("shuffled", r, {s: v[torch.randperm(len(v), generator=G, device=dev)] for s, v in V.items()}))
                    if not a.preferences:
                        con.append(("noise", r, {s: mu + torch.randn(v.shape, generator=G, device=dev, dtype=torch.float64) @ L.T for s, v in V.items()}))
                if not a.preferences:
                    con += [("untrained", 0, {s: U[s][f"h{z}"].double() for s in V}), ("duplicate", 0, X), ("raw", 0, {s: raw[s][f"m{z}"].double() for s in V})]
                for cond, r, W in con:
                    for rule in RULES if not a.preferences else ("existing",):
                        if rule != "existing" and (r > 1 or cond == "alone" and rule in ("block_weight", "pca")):
                            continue
                        b = (lambda q: q) if rule == "no_block_norm" else nrm; J = {s: torch.cat([b(X[s])] + ([W[s] if cond == "raw" else b(W[s])] if W else []), 1) for s in X}; n = X["train"].shape[1]
                        if rule == "pca":
                            t = PR.standard(J["train"]); e = torch.linalg.eigh(torch.cov(t(J["train"]).T))[1][:, -n:]; J = {s: t(v) @ e for s, v in J.items()}
                        for fr in ((.1, 1.) if a.preferences else (.05, .1, .25, .5, 1.) if small and rule == "existing" else (.01, .05, .1, .25, .5, 1.) if rule == "existing" else (.05, .1, 1.)):
                            for sub in range(1 if fr == 1 else 5 if rule == "existing" and not a.preferences else 3):
                                i = PR.subset(g, fr, sub); m, w = fit(J["train"][i], J["test"], n, Y["train"][:, i], Y["test"], g[i], sub, rule); rows.append(dict(pref=p, base="text" if x == 2 else "vision", cond=cond, draw=r, rule=rule, frac=fr, subset=sub, n=len(i))); bal.append(m); bits.append(np.packbits(w, axis=-1))
        np.savez_compressed(fp + ".tmp.npz", rows=json.dumps(rows), bal=np.stack(bal), bits=np.stack(bits), y=np.packbits(data.y["test"].T.astype(bool), axis=-1), n=len(data.y["test"]), group=data.group["test"], tasks=np.array(data.tasks)); os.replace(fp + ".tmp.npz", fp); print(ds, name, len(rows), f"cells {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
