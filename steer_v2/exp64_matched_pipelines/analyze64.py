"""Exp64 tables (EXP64_PROTOCOL.md), track 1 and the training effects.   python3 analyze64.py   -> tables/exp64.md"""
import glob, json, os      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, "..", "..", "icml_outputs"); SD = (42, 43, 44); out = []; P_ = lambda *l: out.extend(l); row = lambda *c: P_("| " + " | ".join(map(str, c)) + " |"); head = lambda *c: (row(*c), P_("|" + "---|" * len(c)))      # noqa: E731
ms = lambda v: "–" if not len(v) else f"{np.mean(v):.1f}" + (f" ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else ""); DS = ("mosei_multitask", "mosi", "humor", "sarcasm"); NM = dict(mosei_multitask="MOSEI", mosi="MOSI", humor="UR-FUNNY", sarcasm="MUsTARD"); PUB = {("F", "mosei_multitask"): 74.5, ("F", "mosi"): 51.2, ("F", "humor"): 60.5, ("F", "sarcasm"): 55.8, ("C", "mosi"): 67.5, ("C", "humor"): 63.1, ("C", "sarcasm"): 63.9}      # noqa: E731


def ours(root, ds, m, rep, proto, label, metric, pref="C"):
    r = {}
    for s in SD if m not in ("raw", "length", "untrained") else (0,):
        f = os.path.join(root, ds, f"exp58__{m}@{s}.json" if s else f"{m}.json")
        if os.path.exists(f):
            v = [x[metric] for x in json.load(open(f)) if x["rep"] == rep and x["protocol"] == proto and x["label"] == label and x["pref"] == pref and x.get("frac", 1) == 1]; r.update({s: v[0]} if v else {})
    return r


def official(ds, m):
    r = {}
    for s in SD:
        f = os.path.join(O, "exp62", "runs", ds.replace("_multitask", ""), f"{m}_s{s}", "result.json")
        if os.path.exists(f): r[s] = json.load(open(f))      # noqa: E701
    return r


V = lambda d: [d[s] for s in sorted(d)]; diff = lambda a, b: [a[s] - b[s] for s in sorted(set(a) & set(b))]; sg = lambda v: "–" if not v else f"{np.mean(v):+.1f} (" + ", ".join(f"{x:+.1f}" for x in v) + ")" + (" *" if len(v) == 3 and np.mean(v) >= 1 and min(v) > 0 else "")      # noqa: E731
for fam, proto, rep, met in (("F", "factorcl", "heads", "acc"), ("C", "comm", "enc", "bal")):
    root = os.path.join(O, "exp64", fam, "exp63"); P_(f"\n## Family {fam}, official probe, centroid, representation `{rep}`" + (" (ordinary accuracy / balanced accuracy)" if fam == "F" else " (balanced accuracy)") + "\n"); head("Model", *[NM[d] for d in DS])
    lab = lambda d: "ge0" if fam == "F" and d.startswith("mos") else "gt0"; sup = "factorcl_ssl" if fam == "F" else "comm"; T = {}      # noqa: E731
    row("published", *[PUB.get((fam, d), "–") for d in DS])
    for name in ("official", "SimCLR", "P", "A1", "54E", "untrained", "raw"):
        c = []
        for d in DS:
            if name == "official":
                q = official(d, sup); a_ = {s: 100 * r["trained"]["acc1"] if fam == "C" else r["trained"]["accuracy"] for s, r in q.items()}; b_ = a_ if fam == "C" else {s: r["trained"]["balanced"] for s, r in q.items()}
            else:
                a_, b_ = (ours(root, d, name, "cat" if name == "raw" else "enc" if name == "untrained" else rep, proto, lab(d), k) for k in (met, "bal"))
            T[name, d] = a_; T[name, d, "bal"] = b_; c.append(ms(V(a_)) + (f" / {ms(V(b_))}" if fam == "F" else ""))
        row({"official": f"{sup} (Exp62)"}.get(name, name), *c)
    P_("\nDifferences, mean (seed 42, 43, 44); * = at least 1 point and positive in the three seeds" + (", balanced accuracy" if fam == "F" else "") + "\n"); head("Difference", *[NM[d] for d in DS]); k = ("bal",)
    for lab_, x, y in (("P - official", "P", "official"), ("54E - official", "54E", "official"), ("P - SimCLR", "P", "SimCLR"), ("conditioning, A1 - P", "A1", "P"), ("removal, 54E - A1", "54E", "A1")): row(lab_, *[sg(diff(T[(x, d, *k)], T[(y, d, *k)])) for d in DS])      # noqa: E701
    row("P - untrained", *[sg([v - V(T["untrained", d, "bal"])[0] for v in V(T["P", d, "bal"])]) if T["untrained", d, "bal"] else "–" for d in DS]); row("P - raw features", *[sg([v - V(T["raw", d, "bal"])[0] for v in V(T["P", d, "bal"])]) if T["raw", d, "bal"] else "–" for d in DS])
P_("\n## Effect of the pipeline: P trained in each pipeline, CoMM probe, encoders joined, balanced accuracy\n"); head("Dataset", "Exp58 pipeline", "family C", "family F", "C - Exp58", "F - Exp58")
for d in ("mosei_multitask", "humor"):
    q = [ours(r, d, "P", "enc", "comm", "gt0", "bal") for r in (os.path.join(O, "exp63"), os.path.join(O, "exp64", "C", "exp63"), os.path.join(O, "exp64", "F", "exp63"))]; row(NM[d], *[ms(V(x)) for x in q], sg(diff(q[1], q[0])), sg(diff(q[2], q[0])))
P_("\n## Representation, CoMM probe, balanced accuracy, centroid, mean of the seeds\n"); head("Family", "Dataset", "Model", "h1", "h2", "encoders", "r1", "r2", "u1", "u2", "heads")
for fam in "FC":
    for d in DS:
        for m in ("SimCLR", "P", "54E", "untrained"):
            q = [V(ours(os.path.join(O, "exp64", fam, "exp63"), d, m, r, "comm", "gt0", "bal")) for r in ("h1", "h2", "enc", "r1", "r2", "u1", "u2", "heads")]
            if any(q): row(fam, NM[d], m, *[f"{np.mean(x):.1f}" if x else "–" for x in q])      # noqa: E701
os.makedirs(os.path.join(H, "tables"), exist_ok=True); open(os.path.join(H, "tables", "exp64.md"), "w").write("\n".join(out).strip() + "\n"); print("\n".join(out))
