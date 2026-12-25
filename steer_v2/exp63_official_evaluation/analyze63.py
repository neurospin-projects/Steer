"""Exp63 (Stage 2) tables A-E.   python3 analyze63.py   -> tables/exp63.md. Existing Exp53/58 models; nothing is chosen on test except the column named oracle."""
import collections, glob, json, os, re      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, "..", "..", "icml_outputs", "exp63"); out = []; P_ = lambda *l: out.extend(l); row = lambda *c: P_("| " + " | ".join(map(str, c)) + " |"); head = lambda *c: (row(*c), P_("|" + "---|" * len(c))); ms = lambda v: "–" if not len(v) else f"{np.mean(v):.1f}" + (f" ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else "")      # noqa: E731
D = collections.defaultdict(dict)      # (dataset, model, preference, representation, protocol, label, fraction, metric) -> seed -> mean over subsets
for ds in ("humor", "mosei_multitask"):
    for f in glob.glob(os.path.join(O, ds, "*.json")):
        b = os.path.basename(f)[:-5]; m, s = (re.split("@", b.split("__")[-1]) + ["42"])[:2]
        if b.startswith("exp58") and "@" not in b:
            continue
        m = ("specialist " if b.startswith("exp53") else "") + m; q = collections.defaultdict(list)
        for r in json.load(open(f)):
            for k in ("acc", "bal"):
                q[ds, m, r["pref"], r["rep"], r["protocol"], r["label"], r.get("frac", 1.), k].append(r[k])
        for k, v in q.items():
            D[k][s] = float(np.mean(v))
v = lambda *k: [D[k][s] for s in sorted(D[k])] if k in D else []      # noqa: E731
REP = {"raw": "cat", "length": "cat", "CoMM": "cat", "specialist vision": "h1", "specialist text": "h2", "specialist shared_controlled": "enc", "specialist joint": "enc", "untrained": "enc"}; MOD = ["length", "raw", "untrained", "specialist vision", "specialist text", "specialist shared_controlled", "specialist joint", "SimCLR", "CoMM", "FactorCL", "P", "A1", "54E"]; COL = [("humor", "factorcl", "gt0", "acc"), ("humor", "comm", "gt0", "bal"), ("humor", "ours", "gt0", "bal"), ("mosei_multitask", "factorcl", "ge0", "acc"), ("mosei_multitask", "factorcl", "ge0", "bal"), ("mosei_multitask", "comm", "gt0", "bal"), ("mosei_multitask", "ours", "gt0", "bal")]; NM = dict(humor="UR-FUNNY", mosei_multitask="MOSEI sentiment")
P_("## Table A. Our existing models under the published probes, 100 % of the labels, encoders joined, centroid", ""); head("Model", *[f"{NM[d]}, {p}, {'neutral positive, ' if l_ == 'ge0' else ''}{'accuracy' if k == 'acc' else 'balanced'}" for d, p, l_, k in COL]); row("published FactorCL-SSL", "60.5 ± 0.8", "–", "–", "74.5 ± 0.1", "–", "–", "–"); row("published CoMM", "–", "63.1 ± 0.65", "–", "–", "–", "–", "–")
for m in MOD: row(m, *[ms(v(d, m, "C", REP.get(m, "enc"), p, l_, 1., k)) for d, p, l_, k in COL])      # noqa: E701
P_("", "## Table B. Representation (CoMM probe, balanced accuracy, label > 0, 100 %, centroid)", ""); RS = ("h1", "h2", "enc", "r1", "r2", "u1", "u2", "heads"); head("Dataset", "Model", *RS)
for d in NM:
    for m in ("untrained", "SimCLR", "FactorCL", "P", "A1", "54E"): row(NM[d], m, *[ms(v(d, m, "C", r, "comm", "gt0", 1., "bal")) for r in RS])      # noqa: E701
P_("", "## Table C. Label efficiency under the published probes, encoders joined, centroid. The CoMM probe always uses all validation labels", ""); head("Dataset", "Model", *[f"{p} {f:g} %" for p in ("factorcl", "comm") for f in (5, 10, 100)])
for d in NM:
    for m in ("raw", "untrained", "SimCLR", "CoMM", "FactorCL", "P", "A1", "54E"): row(NM[d], m, *[ms(v(d, m, "C", REP.get(m, "enc"), p, "ge0" if p == "factorcl" and d != "humor" else "gt0", f, "acc" if p == "factorcl" else "bal")) for p in ("factorcl", "comm") for f in (.05, .1, 1.)])      # noqa: E701
P_("", "## Table D. What each protocol choice changes for P (encoders joined, centroid), points, one change at a time", ""); head("Change", "UR-FUNNY", "MOSEI sentiment"); g = lambda d, p, l_, f, k, r="enc", m="P": np.mean(v(d, m, "C", r, p, l_, f, k)) if v(d, m, "C", r, p, l_, f, k) else np.nan      # noqa: E731
for n, x, y in (("balanced -> ordinary accuracy (same predictions, our probe)", ("ours", "gt0", 1., "acc"), ("ours", "gt0", 1., "bal")), ("neutral negative -> positive (ordinary accuracy, FactorCL probe)", ("factorcl", "ge0", 1., "acc"), ("factorcl", "gt0", 1., "acc")), ("neutral negative -> positive (balanced, FactorCL probe)", ("factorcl", "ge0", 1., "bal"), ("factorcl", "gt0", 1., "bal")), ("5 % -> 100 % of the labels (our probe, balanced)", ("ours", "gt0", 1., "bal"), ("ours", "gt0", .05, "bal")), ("our probe -> CoMM probe (balanced)", ("comm", "gt0", 1., "bal"), ("ours", "gt0", 1., "bal")), ("our probe -> FactorCL probe (balanced)", ("factorcl", "gt0", 1., "bal"), ("ours", "gt0", 1., "bal"))):
    row(n, *["–" if d == "humor" and ("ge0" in x) else f"{g(d, *x) - g(d, *y):+.1f}" for d in NM])
row("encoders -> four heads (our probe, balanced)", *[f"{g(d, 'ours', 'gt0', 1., 'bal', 'heads') - g(d, 'ours', 'gt0', 1., 'bal'):+.1f}" for d in NM])
f = os.path.join(H, "..", "exp66_simplex_full", "tables", "own_mosei_multitask.json"); q = json.load(open(f)); k = "baselines|100 % of the labels"; row("seven tasks -> sentiment alone (our probe, balanced, 100 %)", "–", f"{np.mean(q[k]['P'][0]) - np.mean(q[k]['P']):+.1f}")
P_("", "## Table E. Vertices and centroid, CoMM probe, balanced accuracy, 100 %", ""); head("Dataset", "Model", "Representation", "centroid", "R", "U1", "U2", "largest - smallest")
for d in NM:
    for m in ("A1", "54E"):
        for r in ("enc", "heads"): z = [v(d, m, p, r, "comm", "gt0", 1., "bal") for p in ("C", "R", "U1", "U2")]; row(NM[d], m, r, *[ms(x) for x in z], f"{np.ptp([np.mean(x) for x in z]):.1f}" if all(z) else "–")      # noqa: E701,E702
os.makedirs(os.path.join(H, "tables"), exist_ok=True); open(os.path.join(H, "tables", "exp63.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
