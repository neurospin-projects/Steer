"""python3 table77.py      -> tables/EXP77_exchange.md"""
import glob, json, os      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, "..", "..", "icml_outputs", "exp77"); os.makedirs(os.path.join(H, "tables"), exist_ok=True); out = ["# Exp77: base of one model with the adapters of the other", "Mean of the available seeds, in brackets each seed. Span = largest minus smallest of centroid, R, U1, U2 (mean over seeds). Encoders [h1, h2] do not depend on the heads."]
for d, t in (("tri", "TriFeature, accuracy on 3,000 held-out images"), ("mm", "MM-IMDb, mean AP, test films")):
    R = {int(f[-7:-5]): json.load(open(f)) for f in sorted(glob.glob(os.path.join(X, f"{d}_s4?.json")))}
    if not R: continue      # noqa: E701
    met = "heldout" if d == "tri" else "test"
    for rep in ("enc", "heads"):
        for fr in (1.0, .1):
            L = []; T = sorted({r["task"] for r in next(iter(R.values()))}, key=["shape", "deformation", "texture", "mean AP"].index)
            for hd in ("-",) if rep == "enc" else ("A1", "54E"):
                for b in ("A1", "54E"):
                    for ad in ("A1", "54E"):
                        row = [b, ad] + ([hd] if rep == "heads" else [])
                        for task in T:
                            g = lambda s, p: np.mean([r[met] for r in R[s] if (r["base"], r["adapters"], r["heads"], r["pref"], r["rep"], r["task"], r["frac"]) == (b, ad, hd, p, rep, task, fr)]); V = np.array([[g(s, p) for p in ("C", "R", "U1", "U2")] for s in R]); row += [f"{V[:, 0].mean():.1f} ({', '.join(f'{v:.1f}' for v in V[:, 0])})", f"{V[:, 1:].mean(0).round(1).tolist()}".strip("[]"), f"{np.ptp(V.mean(0)):.1f}"]      # noqa: E731,E702
                        L.append(row)
            h = ["Base", "Adapters"] + (["Heads"] if rep == "heads" else []) + [f"{x}: {y}" for x in T for y in ("centroid", "R, U1, U2", "span")]; out.append(f"## {t}: {'encoders' if rep == 'enc' else 'four heads'}, {100 * fr:.0f} % of the labels, seeds {', '.join(map(str, R))}\n\n" + "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(r) + " |" for r in L]))
open(os.path.join(H, "tables", "EXP77_exchange.md"), "w").write("\n\n".join(out) + "\n"); print("\n\n".join(out))
