"""Exp65 tables (EXP65_PROTOCOL.md).   python3 analyze65.py --dataset humor [--family C|F]   -> tables/exp65[_family]_<dataset>.md and .json"""
import argparse, functools, glob, json, os      # noqa: E401

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--family", default=""); ap.add_argument("--dataset", required=True); a = ap.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "..", "icml_outputs", "exp65", a.family); out, J = [], {}; P_ = lambda *l: out.extend(l); row = lambda *c: P_("| " + " | ".join(map(str, c)) + " |"); head = lambda *c: (row(*c), P_("|" + "---|" * len(c)))      # noqa: E731
DEL = (("paired - alone", "paired", "alone"), ("Delta_pair", "paired", "shuffled"), ("Delta_learning", "paired", "untrained"), ("Delta_noise", "paired", "noise"), ("Delta_raw", "raw", "alone"), ("duplicate - alone", "duplicate", "alone"))
for ds in (a.dataset,):
    D = {os.path.basename(f)[:-4]: np.load(f, allow_pickle=True) for f in sorted(glob.glob(os.path.join(R, ds, "*.npz"))) if ".tmp" not in f}
    if not D:
        continue
    q0 = next(iter(D.values())); y = np.unpackbits(q0["y"], axis=-1)[:, :int(q0["n"])].astype(bool); tasks = [str(t) for t in q0["tasks"]]; _, g = np.unique(q0["group"], return_inverse=True); W = np.random.default_rng(65).multinomial(g.max() + 1, np.ones(g.max() + 1) / (g.max() + 1), 1000)[:, g].astype(np.float32); T = range(len(tasks))
    G = {k: dict(rows=json.loads(str(q["rows"])), ok=(np.unpackbits(q["bits"], axis=-1)[..., :len(y[0])].astype(bool) == y[None])) for k, q in D.items()}
    ix = {k: {} for k in G}
    for k, v in G.items():
        for i, r in enumerate(v["rows"]):
            ix[k].setdefault((r["base"], r["cond"], r["rule"], r["frac"], r["pref"]), []).append(i)

    @functools.lru_cache(None)
    def vec(k, base, cond, rule, fr, p="C"): return np.mean([G[k]["ok"][ix[k][base, cond, rule, f, p]].mean(0) for f in fr], 0)      # tasks x samples
    def bal(v, t, w=None): m = y[t]; return 50 * (v[m].mean() + v[~m].mean()) if w is None else 50 * ((w[:, m] @ v[m]) / w[:, m].sum(1) + (w[:, ~m] @ v[~m]) / w[:, ~m].sum(1))

    @functools.lru_cache(None)
    def one(ks, base, c, rule, fr, t, p):
        v = [vec(k, base, c, rule, fr, p)[t] for k in ks]; return [bal(q, t) for q in v], bal(np.mean(v, 0).astype(np.float32), t, W)

    def delta(ks, base, x, z, rule, fr, ts, p="C"):
        u, v = ([one(tuple(ks), base, c, rule, fr, t, p) for t in ts] for c in (x, z)); s = np.mean([np.subtract(q[0], w[0]) for q, w in zip(u, v)], 0); b = np.mean([q[1] - w[1] for q, w in zip(u, v)], 0); lo, hi = np.quantile(b, [.025, .975]); return dict(mean=float(np.mean(s)), lo=float(lo), hi=float(hi), seeds=[float(q) for q in s], passed=bool(np.mean(s) >= 1 and lo > 0 and min(s) > 0))
    f_ = lambda r: f"{r['mean']:+.1f} ({r['lo']:+.1f}, {r['hi']:+.1f})" + (" *" if r["passed"] else ""); M = {}      # noqa: E731
    for k in G:
        if not k.endswith("_preferences"):
            M.setdefault(k.split("@")[0].replace("exp58_", ""), []).append(k)
    FR = sorted({r["frac"] for v in G.values() for r in v["rows"]}); REG = {"5 and 10 %": (.05, .1), "100 %": (1.,)}; groups = [([t], tasks[t]) for t in T] + ([(list(T), "**mean**")] if len(tasks) > 1 else []); J[ds] = {}
    P_(f"\n# {ds}\n\nMean over seeds (number in the first column), balanced accuracy, 95 % interval over videos. * = passes the rule of the protocol.")
    for base in ("text", "vision"):
        P_(f"\n## From {base}: conditions, mean over tasks, probe rule `existing`\n"); head("model", "labels", *("alone", "paired", "shuffled", "untrained", "noise", "duplicate", "raw"))
        for m, ks in M.items():
            for fr in FR: row(f"{m} ({len(ks)})", f"{100 * fr:g} %", *[f"{np.mean([bal(vec(k, base, c, 'existing', (fr,))[t], t) for k in ks for t in T]):.1f}" for c in ("alone", "paired", "shuffled", "untrained", "noise", "duplicate", "raw")])      # noqa: E701
        for lab, fr in REG.items():
            P_(f"\n## From {base}: differences, {lab} of the labels\n"); head("model", "task", *[n for n, _, _ in DEL])
            for m, ks in M.items():
                for ts, n in groups:
                    r = [delta(ks, base, x, z, "existing", fr, ts) for _, x, z in DEL]; J[ds][f"{base}|{lab}|{m}|{n.strip('*')}"] = dict(zip([d[0] for d in DEL], r)); row(m, n, *map(f_, r))
        P_(f"\n## From {base}: probe rules, mean over tasks: paired - alone / Delta_pair\n"); RU = ("existing", "wide_C", "no_block_norm", "block_weight", "pca"); head("model", "labels", *RU)
        for m, ks in M.items():
            for lab, fr in REG.items():
                c = []
                for ru in RU:
                    al = "existing" if ru in ("block_weight", "pca") else ru; u = [vec(k, base, "paired", ru, fr) for k in ks]; v = [vec(k, base, "alone", al, fr) for k in ks]; c.append(f"{np.mean([bal(q[t], t) - bal(w[t], t) for q, w in zip(u, v) for t in T]):+.1f} / {f_(delta(ks, base, 'paired', 'shuffled', ru, fr, list(T)))}")
                row(m, lab, *c)
    pr = [k for k in G if k.endswith("_preferences")]
    if pr:
        P_("\n## Contribution of the partner over the 16 preferences, mean over tasks and seeds: alone / paired / Delta_pair\n"); PF = sorted({r["pref"] for r in G[pr[0]]["rows"]}, key=lambda p: (len(p) > 2, p)); MP = {}; [MP.setdefault(k.split("@")[0], []).append(k) for k in pr]; J[ds]["preferences"] = {}; head("preference", *[f"{m}, from {b}, {l}" for m in MP for b in ("text", "vision") for l in ("10 %", "100 %")])      # noqa: E741
        for p in PF:
            c = []
            for m, ks in MP.items():
                for b in ("text", "vision"):
                    for fr in (.1, 1.):
                        s = [np.mean([bal(vec(k, b, x, "existing", (fr,), p)[t], t) for k in ks for t in T]) for x in ("alone", "paired", "shuffled")]; J[ds]["preferences"][f"{m}|{b}|{fr}|{p}"] = s; c.append(f"{s[0]:.1f} / {s[1]:.1f} / {s[1] - s[2]:+.1f}")
            row(p, *c)
os.makedirs(os.path.join(H, "tables"), exist_ok=True); n = os.path.join(H, "tables", "exp65" + (f"_{a.family}" if a.family else "") + "_" + a.dataset); open(n + ".md", "w").write("\n".join(out).strip() + "\n"); json.dump(J, open(n + ".json", "w")); print(n + ".md", len(out), "lines")
