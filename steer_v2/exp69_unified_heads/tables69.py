"""Exp69: all tables from tables/json, and the verdicts of EXP69_PROTOCOL.md.   python3 tables69.py"""
import json, os      # noqa: E401

import numpy as np

import lib69 as K

TD = os.path.join(K.H, "tables"); J = {s: json.load(open(os.path.join(TD, "json", s.replace(":", "_") + ".json"))) for s in K.SRC if os.path.exists(os.path.join(TD, "json", s.replace(":", "_") + ".json"))}; B2 = (("few", "5-10 %"), ("all", "100 %")); M = lambda v: float(np.mean(v)); sm = lambda v: np.asarray(v).mean(1)      # noqa: E731
HS = {"54E": "yes: four heads of four, but at U2 texture is read better from r2 than from u2", "A1": "partly: r1, r2, u1; not u2 (texture as readable from r2)"}      # rule 5, from tables/exp69_heads.md
NAMES = dict(comm="CoMM", factorcl="FactorCL")


def w(name, title, *parts): open(os.path.join(TD, name + ".md"), "w").write(f"# {title}\n\n" + "\n\n".join(parts) + "\n")
def tab(h, rows): return "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])
def dt(q, k): d = q.get(k); return "–" if d is None else f"{d['mean']:+.1f} ({', '.join(f'{x:+.1f}' for x in d['seeds'])}) [{d['lo']:+.1f}, {d['hi']:+.1f}]"      # noqa: E702
def pol(q, m, h, rep="heads"): return np.array(q[f"{m}|{rep}"]["policy"][h])


def verdict(s, m):
    """-> per budget the numbers and the booleans"""
    o = {}
    for b, _ in B2:
        q = J[s][b]; g = lambda k: q.get(f"diff|{m}|{k}"); pos = lambda d, t=0.: d is not None and d["mean"] >= t and min(d["seeds"]) > 0; sp = sm(pol(q, m, "hi") - pol(q, m, "lo")); up = sm(pol(q, m, "hi") - pol(q, m, "centroid")); a = q[f"{m}|heads"]["agreement"]; nt = len(q["kept"]); d = g("v1 - centroid"); e = g("v1 - global")      # noqa: E731
        o[b] = dict(base=g("v1 - baseline")["mean"] if g("v1 - baseline") else None, P=g("v1 - P")["mean"], competitive=(g("v1 - baseline") is None or g("v1 - baseline")["mean"] >= -.5) and g("v1 - P")["mean"] >= -.5, span=sp, span_ok=bool(sp.mean() >= 1 and sp.min() > 0), useful=bool(up.mean() >= 1 and up.min() > 0), up=up, rho=M(a["rho"]), flat=M(a["flat"]), stable=bool(M(a["rho"]) >= .5 and M(a["flat"]) < .5), gain=bool(pos(d, 1.) and d["lo"] > 0), own=None if nt < 2 else bool(pos(e) and e["lo"] > 0), d=d, e=e)
    return o


yn = lambda v: "yes" if all(v) else "partly" if any(v) else "no"; wh = lambda v: "" if all(v) or not any(v) else " (few labels)" if v[0] else " (all labels)"      # noqa: E731
rows, V = [], {}
for s in J:
    for m in ("54E", "A1"):
        v = V[f"{s}|{m}"] = verdict(s, m); f, a = v["few"], v["all"]; c = [f["competitive"], a["competitive"]]; sp = [f["span_ok"], a["span_ok"]]; us = [f["useful"] and sp[0], a["useful"] and sp[1]]; st = [f["stable"], a["stable"]]; g = [f["gain"], a["gain"]]; o = [f["own"], a["own"]]; full = [x and (y is None or y) for x, y in zip(g, o)]; part = [x or bool(y) for x, y in zip(g, o)]
        rows.append([K.title(s), m, f"{yn(c)}{wh(c)}: {'–' if f['base'] is None else format(f['base'], '+.1f')} / {a['base']:+.1f} vs best baseline, {f['P']:+.1f} / {a['P']:+.1f} vs P", f"{yn(sp)}{wh(sp)}: {f['span'].mean():+.1f} / {a['span'].mean():+.1f}" + ("" if not any(sp) else ", useful" + wh(us) if any(us) else ", downward"), f"{yn(st)}{wh(st)}: ρ {f['rho']:.2f} / {a['rho']:.2f}, flat {100 * f['flat']:.0f} / {100 * a['flat']:.0f} %", (f"yes{wh(full)}" if any(full) else f"partial{wh(part)}" if any(part) else "no") + f": {f['d']['mean']:+.1f} / {a['d']['mean']:+.1f} vs centroid" + ("" if f["e"] is None or len(J[s]["few"]["kept"]) < 2 else f", {f['e']['mean']:+.1f} / {a['e']['mean']:+.1f} vs common preference"), "{HS[m]}" if s == "tri" else "not identifiable"])
w("exp69_verdicts", "Exp69 verdicts, four concatenated heads", "Each cell: few labels (5-10 %) / all labels. Rules: EXP69_PROTOCOL.md. Pipelines are never pooled.", tab(["Dataset", "Model", "Competitive performance", "Reproducible span", "Stable preferences", "Task-specific benefit", "Head specialization"], rows))

P = []
for b, bn in B2 + (("25 %", "25 %"),):
    r = []
    for s in J:
        q = J[s][b]; c = lambda k: f"{M(q[k]['test']):.1f}" if k in q else "–"; bl = " / ".join(f"{NAMES.get(k.split('|')[0], k.split('|')[0])} {M(v['test']):.1f}" for k, v in q.items() if "|" in k and k.split("|")[0] in K.baselines(s)); rf = " / ".join(f"{k.split('|')[0]} {M(q[k]['test']):.1f}" for k in ("raw|cat", "raw|both", "untrained|enc", "S|heads") if k in q)      # noqa: E731
        r.append([K.title(s), c("P|heads")] + [f"{pol(q, m, h).mean():.1f}" for m in ("A1", "54E") for h in ("centroid", "v1")] + [f"{pol(q, '54E', 'v1', 'enc').mean():.1f}", c("P|enc"), bl or "–", rf or "–"])
    P.append(f"## {bn} of the labels\n\n" + tab(["Dataset", "P, heads", "A1 centroid", "A1 selected", "54E centroid", "54E selected", "54E selected, [h1, h2]", "P, [h1, h2]", "Label-free baselines, own output", "References (raw features, untrained, specialists)"], r))
    if b != "25 %": P.append(f"### Differences, {bn}: mean (seeds 42, 43, 44) [95 % interval over test units or genres]\n\n" + tab(["Dataset", "54E selected - best baseline", "54E centroid - best baseline", "54E selected - P", "A1 selected - P", "54E selected - A1 selected", "54E centroid - A1 centroid"], [[K.title(s)] + [dt(J[s][b], f"diff|{x}") for x in ("54E|v1 - baseline", "54E|centroid - baseline", "54E|v1 - P", "A1|v1 - P", "54E|v1 - A1 v1", "54E|centroid - A1 centroid")] for s in J]))      # noqa: E701
w("exp69_performance", "Exp69 Q1: absolute performance, four heads", "Metric: accuracy (TriFeature), AP (MM-IMDb), balanced accuracy (others). Selected = V1 consensus of two seeds, scored on the third.", *P)

r = []
for b, bn in B2:
    for s in J:
        for m in ("A1", "54E"):
            q = J[s][b][f"{m}|heads"]; g = q["policy"]; hi, lo, c, v = (np.array(g[k]) for k in ("hi", "lo", "centroid", "v1")); r.append([K.title(s), bn, m] + [f"{M(q['raw'][k]):.1f}" for k in ("span", "best", "worst")] + [K.sg(sm(hi - lo)), K.sg(sm(hi - c)), K.sg(sm(c - lo)), K.sg(sm(v - c))])
w("exp69_span", "Exp69 Q2: span between preferences, four heads", "Raw values are read on test (optimistic). Reproducible values: best and worst chosen on two seeds, measured on the third.", tab(["Dataset", "Labels", "Model", "Raw span", "Raw best - centroid", "Raw centroid - worst", "Reproducible span", "Reproducible best - centroid (upward)", "Reproducible centroid - worst (downward)", "V1 selected - centroid"], r))

P, Z = [], []
for s in J:
    for b, bn in B2:
        q = J[s][b]
        for m in ("54E", "A1"):
            e = q[f"{m}|heads"]; T = np.array(e["test"]).mean(0); g = {k: np.array(v).mean(0) for k, v in e["policy"].items()}; a = e["agreement"]; pv = np.array(e["policy"]["v1"]) - np.array(e["policy"]["centroid"]); n = range(len(q["kept"]))
            P.append(f"## {K.title(s)}, {m}, {bn}\n\n" + tab(["Task", "R", "U1", "U2", "Centroid", "Selected preference (R/U1/U2)", "Selected score", "Gain", "Gain per seed", "Regional preference", "Regional gain"], [[q["kept"][t]] + [f"{T[p, t]:.1f}" for p in (K.R, K.U1, K.U2, K.CEN)] + [K.nm(a["v1"][t]), f"{g['v1'][t]:.1f}", f"{g['v1'][t] - g['centroid'][t]:+.1f}", ", ".join(f"{x:+.1f}" for x in pv[:, t]), K.nm(a["regional"][t]) if a["state"][t] in ("exact", "neighbourhood", "region") else f"none ({a['state'][t]})", f"{g['regional'][t] - g['centroid'][t]:+.1f}"] for t in n]))
            Z.append(f"## {K.title(s)}, {m}, {bn}\n\n" + tab(["Task", "Seed 42 preference", "Seed 43 preference", "Seed 44 preference", "V1 consensus", "Regional consensus", "Agreement", "Seeds accepting V1", "Accepted by the held-out seed", "Distance", "Rank correlation", "Overlap", "Regret", "Acceptable share of the grid"], [[q["kept"][t]] + [K.nm(x) for x in a["best"][t]] + [K.nm(a["v1"][t]), K.nm(a["regional"][t]) if a["state"][t] in ("exact", "neighbourhood", "region") else f"none ({a['state'][t]})", ("exact" if a["exact"][t] else "neighbours" if a["near"][t] else "three seeds accept" if a["accept"][t] == 3 else "two seeds accept" if a["accept"][t] == 2 else "none") + (", FLAT" if a["flat"][t] else ""), f"{a['accept'][t]}/3", f"{3 * a['heldout_accept'][t]:.0f}/3", f"{a['distance'][t]:.2f}", f"{a['rho'][t]:+.2f}", f"{a['overlap'][t]:.2f}", f"{a['regret'][t]:.2f}", f"{100 * a['acceptable'][t]:.0f} %"] for t in n]))
r = []
for b, bn in B2:
    for s in J:
        for m in ("A1", "54E"):
            for rep in ("heads", "enc"):
                a = J[s][b][f"{m}|{rep}"]["agreement"]; n = len(a["v1"]); r.append([K.title(s), bn, m, K.REPN[rep], f"{sum(a['exact'])}/{n}", f"{a['null']['exact']:.1f}", f"{sum(a['near'])}/{n}", f"{sum(x == 3 for x in a['accept'])}/{n}", f"{100 * M(a['heldout_accept']):.0f} %", f"{sum(x in ('exact', 'neighbourhood', 'region') for x in a['state'])}/{n}", f"{sum(a['flat'])}/{n}", f"{M(a['distance']):.2f} (chance {a['null']['distance']:.2f}, p {a['null']['distance_p']:.2f})", f"{M(a['rho']):+.2f} (chance {a['null']['rho']:+.2f}, p {a['null']['rho_p']:.2f})", f"{M(a['regret']):.2f}"])
w("exp69_regions", "Exp69 Q3: which preference suits which task, four heads", "R, U1, U2, centroid: mean test score of the three seeds. Selected preference: V1 consensus of the three seeds. Selected score and gain: chosen on two seeds, scored on the third. Preferences are R/U1/U2 in percent; modality 1 = vision, 2 = text.", *P)
w("exp69_seeds", "Exp69 Q4: do the seeds agree, four heads", "Single seeds: own best preference on selection scores, before any consensus. Chance: simplex of each seed turned or mirrored; the smallest possible p is 1/36.\n\n## Summary\n\n" + tab(["Dataset", "Labels", "Model", "Representation", "Exact", "Exact by chance", "Neighbours", "Three seeds accept V1", "Held-out acceptance", "Regional consensus", "Flat tasks", "Distance", "Rank correlation", "Regret"], r), *Z)

r, r2 = [], []
H = ("centroid", "global", "v1", "regional", "other", "random", "vertices")
for b, bn in B2:
    for s in J:
        for m in ("A1", "54E"):
            q = J[s][b]; one = len(q["kept"]) < 2; r.append([K.title(s), bn, m] + ["–" if one and h in ("global", "other") else f"{pol(q, m, h).mean():.1f}" for h in H] + [K.sg(sm(pol(q, m, "v1") - pol(q, m, "vertices")))] + (["–"] if "per_subset_gain" not in q[f"{m}|heads"] else [K.sg(sm(q[f"{m}|heads"]["per_subset_gain"]))])); r2.append([K.title(s), bn, m] + [("–" if one and "global" in k else dt(q, f"diff|{m}|{k}")) for k in ("v1 - centroid", "regional - centroid", "global - centroid", "v1 - global", "regional - global")])
w("exp69_adaptation", "Exp69 Q5: does choosing the preference help, four heads", "All choices use the selection scores of two seeds and are scored on the third.", tab(["Dataset", "Labels", "Model", "Centroid", "One global preference", "Per task, V1", "Per task, regional", "Another task's preference", "Random preference", "Per task, vertices only", "Full simplex - vertices only", "Sensitivity: V1 - centroid when chosen separately in every labelled subset"], r), "## Differences: mean (seeds) [95 % interval]\n\n" + tab(["Dataset", "Labels", "Model", "Per task V1 - centroid", "Per task regional - centroid", "Global - centroid", "Per task V1 - global", "Per task regional - global"], r2))

r = []
for b, bn in B2:
    for s in J:
        for m in ("A1", "54E"):
            for rep in ("heads", "enc"):
                q = J[s][b][f"{m}|{rep}"]
                if "interaction" in q:
                    i, t = q["interaction"], q["interaction_test"]; r.append([K.title(s), bn, m, K.REPN[rep]] + [f"{i['common']:.2f}", f"{i['interaction']:.2f}", f"{i['raw_interaction']:.2f}", f"{i['correlation']:+.2f}", f"{i['p']:.3f}", "–" if i["share"] is None else f"{100 * i['share']:.0f} %", f"{t['common']:.2f}", f"{t['interaction']:.2f}", f"{t['correlation']:+.2f}", f"{t['p']:.3f}"])
w("exp69_interaction", "Exp69 Q6: common effect of the preference and task-specific part", "Double centering per seed. Reproducible size: square root of the mean product between seeds, in points (negative = seeds disagree). p: tasks matched at random between seeds. Diagnostic only.", tab(["Dataset", "Labels", "Model", "Representation", "Common effect", "Task-specific part", "Same, single seed (includes noise)", "Correlation between seeds", "p", "Share of the reproducible effect that is task-specific", "Test: common", "Test: task-specific", "Test: correlation", "Test: p"], r))
json.dump({k: {b: {n: (x.tolist() if hasattr(x, "tolist") else x) for n, x in z.items()} for b, z in v.items()} for k, v in V.items()}, open(os.path.join(TD, "json", "_verdicts.json"), "w")); print(open(os.path.join(TD, "exp69_verdicts.md")).read())
