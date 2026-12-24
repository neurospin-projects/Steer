"""Exp58: does the encoder move with the preference? Test sequences, seeds present: CKA centroid-vertex, effective rank, total variance; adapter size and clipping from the log. Movement is not useful information.   python3 move58.py --dataset humor"""
import argparse, json, os, sys      # noqa: E401
import numpy as np, torch      # noqa: E401
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp53_realdata")); import data53 as D, enc53 as N, train53 as T      # noqa: E402,E401
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); a = ap.parse_args(); data = D.Real(a.dataset, "cuda"); V = T.VERT; L = ["| seed | model | encoder | CKA with the centroid: R | U1 | U2 | effective rank: C | R | U1 | U2 | variance: C | R | U1 | U2 |", "|" + "---|" * 14]; G = ["| seed | model | vision: R adapters / base | U adapters / base | text: R adapters / base | U adapters / base | share of logged updates that are clipped |", "|" + "---|" * 7]


def cka(x, y):
    x, y = (z.double() - z.double().mean(0) for z in (x, y)); return float((x.T @ y).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm()))


for s in (42, 43, 44):
    for c in ("A1", "54E"):
        p = os.path.join(T.OUT, "exp58", "runs", a.dataset, f"{c}_s{s}")
        if not os.path.exists(os.path.join(p, "DONE")): continue      # noqa: E701
        m = N.load(N.make(data, s, "cuda", False), p); F = {v: T.features(m, data, "test", l_) for v, l_ in V.items()}
        for h in ("h1", "h2"): L.append(f"| {s} | {c} | {h} | " + " | ".join(f"{cka(F['C'][h], F[v][h]):.2f}" for v in ("R", "U1", "U2")) + " | " + " | ".join(f"{T.erank(F[v][h]):.0f}" for v in V) + " | " + " | ".join(f"{float(F[v][h].var(0).sum()):.3f}" for v in V) + " |")      # noqa: E701
        q = [r for r in json.load(open(os.path.join(p, "train_log.json"))) if r["kind"] == "step"]; r = [x for x in q if "loss/adapter_over_base/r_M1" in x][-1]; G.append(f"| {s} | {c} | " + " | ".join(f"{r[f'loss/adapter_over_base/{f}_M{k}']:.2f}" for k in (1, 2) for f in "ru") + f" | {np.mean([x['gradient_norm'] > 1 for x in q]):.2f} |")
o = "\n".join(L) + "\n\n" + "\n".join(G); print(o); open(os.path.join(H, "tables", f"movement_{a.dataset}.md"), "w").write(o + "\n")
