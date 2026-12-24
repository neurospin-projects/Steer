"""Exp55 analysis: selection from validation scores only, tables (markdown, csv, json) and figure data. Rules: EXP55_PROTOCOL.md
    python3 steer_v2/exp55_downstream/analyze55.py --root <out> --tables <folder>"""
import argparse
import functools
import glob
import json
import os

import numpy as np
import pandas as pd

KEY = ["model", "pref", "rep", "task", "frac", "subset", "norm", "probe"]; COND = ("A1", "C1", "54E", "54B"); BASE = ("SimCLR", "CLIP", "FactorCL", "CoMM"); NB = 10000


def load(root, stages):
    R, P = [], []
    for s in stages:
        for f in sorted(glob.glob(os.path.join(root, "cells", f"{s}_*.npz"))):
            q = np.load(f); d = pd.DataFrame(json.loads(str(q["rows"]))); d["i"] = np.arange(len(d)) + sum(map(len, P)); R.append(d); P.append(q["pred"])
    return pd.concat(R, ignore_index=True), np.concatenate(P)


def best_c(d, s="val"):
    """validation accuracy, ties: smallest C"""
    return d.sort_values([s, "C"], ascending=[False, True], kind="stable").drop_duplicates(KEY)


class Bench:
    def __init__(self, root):
        self.T = json.load(open(os.path.join(root, "tasks.json"))); L = np.load(os.path.join(root, "labels.npz")); self.y = {t: np.concatenate([L[f"{t}|test"], L[f"{t}|heldout"]]) for t in self.T}; self.nt = len(L[f"{next(iter(self.T))}|test"]); self.tasks = list(self.T); self.rng = np.random.default_rng(55)
        d, self.P = load(root, ("full", "cat", "labels", "labrep", "norm", "mlp")); self.d = best_c(d); c, self.Pc = load(root, ("cvlow",)); self.c = best_c(c, "cv")
        self.ix = {k: g for k, g in self.d.groupby(["model", "rep", "frac", "subset", "norm", "probe"])}; self.ixc = {k: g for k, g in self.c.groupby(["model", "rep", "frac", "subset", "norm", "probe"])}

    def choose(self, model, rep, setting, frac=1., sub=0, strict=False, norm="unit", probe="linear", only=None):
        """-> {task: (preference, correct on test + held-out images)}"""
        g = (self.ixc if strict else self.ix)[(model, rep, frac, sub, norm, probe)]; P = self.Pc if strict else self.P; s, l = ("cv", "cv_loss") if strict else ("val", "val_loss"); out = {}
        g = g if only is None else g[g.pref.isin(only)]
        glob_ = g.groupby("pref").agg(s=(s, "mean"), l=(l, "mean")).sort_values(["s", "l"], ascending=[False, True]).index[0]
        for t in self.tasks:
            q = g[g.task == t]; p = {"centroid": "C", "intended": self.T[t]["intended"], "global": glob_}.get(setting) or (setting.split(":")[1] if ":" in setting else None)
            if setting == "oracle":
                p = q.sort_values("heldout").pref.iloc[-1]
            if setting == "task":
                p = q.sort_values([s, l], ascending=[False, True]).pref.iloc[0]
            if g.pref.nunique() == 1:
                p = "C"
            out[t] = (p, (P[int(q[q.pref == p].i.iloc[0])] == self.y[t]).astype(float))
        return out

    @functools.lru_cache(maxsize=None)
    def score(self, model, rep, setting, frac=1., **k):
        """per image, averaged over labelled subsets; also the choices and the spread over subsets"""
        r = [self.choose(model, rep, setting, frac, s, **k) for s in (range(5) if frac < 1 else (0,))]; ok = {t: np.mean([q[t][1] for q in r], 0) for t in self.tasks}; ok["mean"] = np.mean([ok[t] for t in self.tasks], 0)
        sd = {t: float(np.std([q[t][1][self.nt:].mean() for q in r], ddof=1) * 100) if len(r) > 1 else None for t in self.tasks}; sd["mean"] = float(np.std([np.mean([q[t][1][self.nt:].mean() for t in self.tasks]) for q in r], ddof=1) * 100) if len(r) > 1 else None
        return dict(ok=ok, prefs={t: [q[t][0] for q in r] for t in self.tasks}, sd=sd)

    @functools.lru_cache(maxsize=None)
    def open_choice(self, model, frac, prefs=("C", "R", "U1", "U2")):
        """control added after the first results: per task, the representation (any of the 12) AND the preference (centroid and vertices) with the best validation score"""
        ok, ch, sub = {t: [] for t in self.tasks}, {t: [] for t in self.tasks}, range(5) if frac < 1 else (0,)
        for k in sub:
            g = pd.concat([q for (m, r, f, u, n, p), q in self.ix.items() if (m, f, u, n, p) == (model, frac, k, "unit", "linear")]); g = g[g.pref.isin(prefs)]
            for t in self.tasks:
                b = g[g.task == t].sort_values(["val", "val_loss"], ascending=[False, True]).iloc[0]; ok[t].append((self.P[int(b.i)] == self.y[t]).astype(float)); ch[t].append(f"{b.rep}@{b.pref}")
        sd = {t: float(np.std([o[self.nt:].mean() for o in ok[t]], ddof=1) * 100) if len(ok[t]) > 1 else None for t in self.tasks}; each = np.mean([[o[self.nt:].mean() for o in ok[t]] for t in self.tasks], 0); sd["mean"] = float(np.std(each, ddof=1) * 100) if len(each) > 1 else None
        ok = {t: np.mean(ok[t], 0) for t in self.tasks}; ok["mean"] = np.mean([ok[t] for t in self.tasks], 0); return dict(ok=ok, prefs=ch, sd=sd)

    def acc(self, s, t):
        return 100 * s["ok"][t][self.nt:].mean(), 100 * s["ok"][t][:self.nt].mean()

    def diff(self, a, b, t):
        """a - b in points: held-out, 95 % paired bootstrap interval, test, clear or not"""
        x = a["ok"][t] - b["ok"][t]; h = x[self.nt:]; v, n = np.unique(h.round(6), return_counts=True); q = np.sort(self.rng.multinomial(len(h), n / len(h), NB) @ v / len(h)) * 100; lo, hi = q[int(.025 * NB)], q[int(.975 * NB) - 1]; m, te = 100 * h.mean(), 100 * x[:self.nt].mean()
        return dict(heldout=m, lo=lo, hi=hi, test=te, clear=bool(lo * hi > 0 and m * te > 0 and abs(m) >= 1))


def fm(x):
    return f"{x[0]:.1f} [{x[1]:.1f}]"


def fd(d):
    return f"{d['heldout']:+.1f} ({d['lo']:+.1f}, {d['hi']:+.1f}) [{d['test']:+.1f}]" + (" *" if d["clear"] else "")


def md(cols, rows):
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--tables", required=True); a = ap.parse_args(); os.makedirs(a.tables, exist_ok=True); B = Bench(a.root); T = B.tasks; TM = T + ["mean"]; J = {}; out = {}; S = B.score; RN = {"heads": "four heads", "enc": "both encoders"}
    models = ("P", "S") + COND; ref = {}

    def ext(b, t, frac=1., s=42):
        return S(f"{b}_s{s}", "cat", "centroid", frac)
    # 1, 2 vertices
    for i, rep in ((1, "heads"), (2, "enc")):
        r = []
        for m in models:
            for t in TM:
                r.append([m, t] + [fm(B.acc(S(m, rep, f"only:{p}"), t)) if m in COND else (fm(B.acc(S(m, rep, "centroid"), t)) if p == "C" else "-") for p in ("R", "C", "U1", "U2")])
        out[f"table{i}"] = md(["model", "task", "R", "centroid", "U1", "U2"], r)
    # 3 representations
    reps = ["h1", "h2", "r1", "r2", "u1", "u2", "enc", "r1r2", "u1u2", "r1u1", "r2u2", "heads"]; t3 = ""
    for m in models:
        for st in (("centroid", "intended", "task") if m in COND else ("centroid",)):
            q = {r: S(m, r, st) for r in reps}; t3 += f"\n**{m}, {dict(centroid='centroid' if m in COND else 'one setting', intended='intended preference', task='preference selected on validation')[st]}**\n\n" + md(["representation"] + TM, [[r] + [fm(B.acc(q[r], t)) for t in TM] for r in reps]); J[f"t3|{m}|{st}"] = {r: {t: B.acc(q[r], t) for t in TM} for r in reps}
    out["table3"] = t3
    # 4 benchmark
    for rep in ("heads", "enc"):
        r = []
        for b in BASE:
            q = {s: ext(b, None, s=s) for s in (42, 43, 44)}; r.append([b, {"CoMM": 512}.get(b, 1024), "contextual"] + [fm(B.acc(q[42], t)) + f" ; {np.mean([B.acc(q[s], t)[0] for s in q]):.1f} ± {np.std([B.acc(q[s], t)[0] for s in q], ddof=1):.1f}" for t in TM])
        for m, n, st in (("F", "Exp48 F", "centroid"), ("P", "plain P", "centroid"), ("S", "specialists S", "centroid")):
            r.append([n, 512, "contextual" if m == "F" else "matched"] + [fm(B.acc(S(m, rep, st), t)) for t in TM])
        for st in ("centroid", "task"):
            q = {s: S(f"V20_s{s}", rep, st) for s in (42, 43, 44)}; r.append([f"STEER V2.0, {st}", 1024, "contextual"] + [fm(B.acc(q[42], t)) + f" ; {np.mean([B.acc(q[s], t)[0] for s in q]):.1f} ± {np.std([B.acc(q[s], t)[0] for s in q], ddof=1):.1f}" for t in TM])
        for m in COND:
            for st in ("centroid", "intended", "global", "task"):
                r.append([f"{m}, {st}", 512, "matched"] + [fm(B.acc(S(m, rep, st), t)) for t in TM])
        out[f"table4_{rep}"] = md(["method", "dimension", "comparison"] + TM, r)
    # 5 labels
    FR = (.01, .05, .1, .25, 1.); lab = []
    L5 = [("SimCLR", None), ("CLIP", None), ("FactorCL", None), ("CoMM", None), ("F", "centroid"), ("P", "centroid"), ("S", "centroid")] + [(m, s) for m in COND for s in ("centroid", "intended", "global", "task")]
    for rep in ("heads", "enc"):
        for t in TM:
            r = []
            for m, st in L5:
                row = [m if st is None or m in "FPS" else f"{m}, {st}"]
                for f in FR:
                    q = ext(m, None, f) if st is None else S(m, rep, st, f); x = B.acc(q, t); row.append(f"{x[0]:.1f}" + (f" ± {q['sd'][t]:.1f}" if f < 1 else "") + f" [{x[1]:.1f}]"); lab.append(dict(rep=rep, task=t, method=row[0], frac=f, heldout=x[0], test=x[1], sd=q["sd"][t]))
                r.append(row)
            out[f"table5_{rep}_{t}"] = md(["method", "1 % (24)", "5 % (120)", "10 % (240)", "25 % (600)", "100 % (2,400)"], r)
    pd.DataFrame(lab).to_csv(os.path.join(a.tables, "label_efficiency.csv"), index=False)
    # gains by budget, both readings
    for strict in (False, True):
        for rep in ("heads", "enc"):
            r = []
            for m in COND:
                for f in (FR[1:] if strict else FR):
                    if strict and any((x, rep, f, 0, 'unit', 'linear') not in B.ixc for x in (m, 'P')):
                        continue
                    c, ts, g, i = (S(m, rep, st, f, strict=strict) for st in ("centroid", "task", "global", "intended")); p = S("P", rep, "centroid", f, strict=strict); fr = f"{100 * f:g} %"
                    for t in TM:
                        q = [B.diff(ts, c, t), B.diff(ts, g, t), B.diff(i, c, t), B.diff(ts, p, t), B.diff(c, p, t)]; r.append([m, fr, t] + [fd(x) for x in q]); J[f"gain|{'strict' if strict else 'main'}|{rep}|{m}|{f}|{t}"] = dict(zip(("task-centroid", "task-global", "intended-centroid", "task-P", "centroid-P"), q))
            out[f"gains_{'strict' if strict else 'main'}_{rep}"] = md(["model", "labels", "task", "selected - centroid", "selected - global", "intended - centroid", "selected - P", "centroid - P"], r)
    # 6 steering benefit
    for rep in ("heads", "enc"):
        r = []
        for m in COND:
            c, i, g, ts, o = (S(m, rep, st) for st in ("centroid", "intended", "global", "task", "oracle")); acc = B.ix[(m, rep, 1., 0, "unit", "linear")]
            for t in T:
                uni = S("SimCLR_s42", {"deformation": "m1", "texture": "m2"}.get(t) or max(("m1", "m2"), key=lambda x: B.ix[("SimCLR_s42", x, 1., 0, "unit", "linear")].set_index("task").val[t]), "centroid"); own = S(m, {"deformation": "h1", "texture": "h2"}.get(t) or "h2", "task")
                sp = 100 * acc[acc.task == t].heldout; r.append([m, t, fm(B.acc(c, t)), fm(B.acc(i, t)), ts["prefs"][t][0], fm(B.acc(ts, t)), fd(B.diff(ts, c, t)), fd(B.diff(ts, g, t)), fd(B.diff(ts, S("P", rep, "centroid"), t)), fd(B.diff(ts, uni, t)), fd(B.diff(ts, S("S", rep, "centroid"), t)) if t != "shape" else "no specialist", f"{sp.max() - sp.min():.1f}", f"{o['prefs'][t][0]}: {B.acc(o, t)[0]:.1f}"])
        out[f"table6_{rep}"] = md(["model", "task", "centroid", "intended", "selected point", "at selected point", "- centroid", "- best global", "- P", "- unimodal SimCLR", "- specialist S", "span over 16 points", "oracle (optimistic)"], r)
    # 7 cost of removal, all representations
    for st in ("centroid", "task"):
        r = []
        for rep in reps:
            Q = {m: S(m, rep, st) for m in COND}
            for t in TM:
                r.append([rep, t] + [fd(B.diff(Q[y], Q[x], t)) for x, y in (("A1", "C1"), ("A1", "54E"), ("A1", "54B"), ("C1", "54B"), ("54E", "54B"))])
        out[f"table7_{st}"] = md(["representation", "task", "C1 - A1", "54E - A1", "54B - A1", "54B - C1", "54B - 54E"], r)
    # 8 specialists
    r = []
    for rep in ("heads", "enc"):
        s = S("S", rep, "centroid")
        for m in COND:
            q = S(m, rep, "task"); r += [[RN[rep], m, t, fm(B.acc(q, t)), fm(B.acc(s, t)), fd(B.diff(q, s, t))] for t in ("deformation", "texture")]
    out["table8"] = md(["representation", "STEER model", "task", "one STEER model, selected point", "specialist", "difference"], r)
    # heads against encoders, concatenation against best single modality, active heads only, MLP, normalisation
    r = []
    for m in models:
        for st in (("centroid", "task") if m in COND else ("centroid",)):
            h, e, h1, h2, a1, a2 = (S(m, x, st) for x in ("heads", "enc", "h1", "h2", "r1u1", "r2u2")); bv = lambda x, y, t: x if B.acc(x, t)[0] >= B.acc(y, t)[0] else y      # noqa: E731
            r += [[m, st, t, fd(B.diff(h, e, t)), fd(B.diff(e, bv(h1, h2, t), t)), fd(B.diff(h, bv(a1, a2, t), t))] for t in T] + [[m, st, "mean", fd(B.diff(h, e, "mean")), "-", "-"]]
    out["concat"] = md(["model", "preference", "task", "heads - encoders", "encoders - best single encoder", "heads - best single-modality heads"], r)
    out["active"] = md(["model", "task at its intended point", "active heads only", "all four heads", "all - active"], [[m, t, fm(B.acc(S(m, x, "intended"), t)), fm(B.acc(S(m, "heads", "intended"), t)), fd(B.diff(S(m, "heads", "intended"), S(m, x, "intended"), t))] for m in COND for t, x in (("shape", "r1r2"), ("deformation", "u1"), ("texture", "u2"))])
    V = ("C", "R", "U1", "U2"); out["mlp"] = md(["model", "representation", "task"] + [f"{p}, linear/MLP" for p in V], [[m, RN[rep], t] + [(f"{B.acc(S(m, rep, f'only:{p}'), t)[0]:.1f}/{B.acc(S(m, rep, f'only:{p}', probe='mlp'), t)[0]:.1f} [{B.acc(S(m, rep, f'only:{p}'), t)[1]:.1f}/{B.acc(S(m, rep, f'only:{p}', probe='mlp'), t)[1]:.1f}]" if m in COND or p == "C" else "-") for p in V] for m in models for rep in RN for t in T])
    out["norm"] = md(["model", "representation", "task"] + [f"{p}, standardised/not" for p in V], [[m, RN[rep], t] + [(f"{B.acc(S(m, rep, f'only:{p}'), t)[0]:.1f}/{B.acc(S(m, rep, f'only:{p}', norm='unit_raw'), t)[0]:.1f} [{B.acc(S(m, rep, f'only:{p}'), t)[1]:.1f}/{B.acc(S(m, rep, f'only:{p}', norm='unit_raw'), t)[1]:.1f}]" if m in COND or p == "C" else "-") for p in V] for m in ("P",) + COND for rep in RN for t in T])
    J["native_equals_unit"] = max(abs(B.acc(S(m, rep, f"only:{p}", norm="native"), t)[0] - B.acc(S(m, rep, f"only:{p}"), t)[0]) for m in COND for rep in RN for t in T for p in V)
    # stability of the selection
    r = []
    for rep in RN:
        for m in COND:
            for f in FR[:-1]:
                q = S(m, rep, "task", f)["prefs"]; r.append([RN[rep], m, f"{100 * f:g} %"] + [", ".join(f"{p} x{q[t].count(p)}" for p in dict.fromkeys(sorted(q[t], key=lambda z: -q[t].count(z)))) for t in T])
            q = S(m, rep, "task")["prefs"]; g = S(m, rep, "global")["prefs"]; r.append([RN[rep], m, "100 %"] + [q[t][0] for t in T]); r.append([RN[rep], m, "100 %, global"] + [g[t][0] for t in T])
    out["stability"] = md(["representation", "model", "labels"] + T, r)
    # against the baselines
    r = []
    for rep in RN:
        for m, st in (("P", "centroid"), ("A1", "task"), ("C1", "task"), ("54E", "task"), ("54B", "task")):
            q = S(m, rep, st)
            for b in BASE:
                x = ext(b, None); r.append([RN[rep], f"{m}, {st}", b] + [fd(B.diff(q, x, t)) for t in TM]); J[f"base|{rep}|{m}|{b}"] = {t: B.diff(q, x, t) for t in TM}
    out["baselines"] = md(["representation", "ours, seed 42", "baseline, seed 42"] + TM, r)
    # control: the plain model may choose its best head per task
    r = []
    for f in FR:
        P, h, e = S("P", "heads", "centroid", f), S("54E", "heads", "task", f), S("54E", "enc", "task", f); X = {m: B.open_choice(m, f) for m in ("P", "S", "A1", "54E", "54B")}
        for t in TM:
            r.append([f"{100 * f:g} %", t, fm(B.acc(P, t))] + [fm(B.acc(X[m], t)) + (f" ± {X[m]['sd'][t]:.1f}" if f < 1 else "") for m in X] + [fd(B.diff(h, X["P"], t)), fd(B.diff(e, X["P"], t)), fd(B.diff(X["54E"], X["P"], t)), fd(B.diff(X["54E"], X["A1"], t))]); J[f"open|{f}|{t}"] = dict(P=B.acc(X["P"], t), E=B.acc(X["54E"], t), d=B.diff(X["54E"], X["P"], t), choice={m: X[m]["prefs"].get(t) for m in X})
    out["open_choice"] = md(["labels", "task", "P, four heads", "P, best representation", "S, best representation", "A1, best representation and point", "54E, best representation and point", "54B, best representation and point", "54E heads, selected point - P best representation", "54E encoders, selected point - P best representation", "54E best - P best", "54E best - A1 best"], r)
    # spread of the main differences over the labelled subsets (paired)
    r = []
    for rep in RN:
        for f in FR[:-1]:
            q = lambda m, st: np.array([np.mean([B.choose(m, rep, st, f, k)[t][1][B.nt:].mean() for t in T]) for k in range(5)]) * 100      # noqa: E731
            a_, c_, p_, g_ = q("54E", "task"), q("54E", "centroid"), q("P", "centroid"), q("A1", "task"); r.append([RN[rep], f"{100 * f:g} %"] + [f"{d.mean():+.1f} ± {d.std(ddof=1):.1f} (min {d.min():+.1f})" for d in (a_ - c_, a_ - p_, a_ - g_)])
    out["subset_spread"] = md(["representation", "labels", "54E selected - 54E centroid", "54E selected - P", "54E selected - A1 selected"], r)
    # figure data
    g = B.d[(B.d.frac == 1) & (B.d.norm == "unit") & (B.d.probe == "linear")]; g[KEY[:4] + ["dim", "C", "val", "test", "heldout"]].to_csv(os.path.join(a.tables, "all_cells_100pct_linear.csv"), index=False)
    pd.DataFrame([dict(rep=rep, model=m, setting=st, task=t, heldout=B.acc(q, t)[0], test=B.acc(q, t)[1], pref=q["prefs"].get(t, [""])[0]) for rep in RN for m in COND for st in ("centroid", "intended", "global", "task") for q in [S(m, rep, st)] for t in TM]).to_csv(os.path.join(a.tables, "settings.csv"), index=False)
    B.d.drop(columns="i").to_csv(os.path.join(a.tables, "all_probes.csv.gz"), index=False); B.c.drop(columns="i").to_csv(os.path.join(a.tables, "all_probes_strict.csv.gz"), index=False); json.dump(J, open(os.path.join(a.tables, "comparisons.json"), "w"), indent=1, default=float)
    for k, v in out.items():
        open(os.path.join(a.tables, k + ".md"), "w").write(v)
    print("tables:", ", ".join(out), "| native vs unit, largest difference", J["native_equals_unit"])


if __name__ == "__main__":
    main()
