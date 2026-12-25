"""One table for all tasks, 100 % of the labels first (then 5-10 %), from tables/json/criteria.   python3 unified69.py      -> tables/unified_*.md, tables/unified.csv
Rules of EXP69_PROTOCOL_2: steering, preference, and for every baseline separately "better" = 95 % interval above 0 and the three seeds positive, "worse" = the opposite"""
import csv
import json
import os

import numpy as np

import lib69 as K

D = os.path.join(K.H, "tables", "json", "criteria"); ORDER = ["tri", "mm:general", "mm:f1", "mm", "own:mosei", "own:nn", "own:humor", "F:mosei", "F:nn", "F:humor", "F:mosi", "F:sarcasm", "C:mosei", "C:nn", "C:humor", "C:mosi", "C:sarcasm", "av"]; J = {s: json.load(open(p)) for s in ORDER if os.path.exists(p := os.path.join(D, s.replace(":", "_") + ".json"))}
M = lambda v: float(np.mean(v)); BN = dict(all="100 %", few="5-10 %"); B = ("P", "SimCLR", "CLIP-style", "input features", "FactorCL", "CoMM"); PN = K.nm; f1 = lambda x: f"{x:.1f}"      # noqa: E731
UNIT = lambda s: {"tri": "accuracy", "av": "accuracy", "mm": "AP", "mm:general": "F1, released probe", "mm:f1": "F1, our probe"}.get(s, "balanced accuracy")      # noqa: E731


def word(d, i): return "better" if i[0] > 0 and min(d) > 0 else "worse" if i[1] < 0 and max(d) < 0 else "level"


def rows(b, model="54E"):
    for s, j in J.items():
        if b not in j["budgets"]: continue      # noqa: E701
        q = j["budgets"][b]; z, a1 = q["models"][model], q["models"]["A1"]
        for t in q["kept"]:
            g = lambda y, h: M([r[t] for r in y["score"][h]]); base = q["baselines"]; r = dict(source=s, dataset=j["title"], task=j["tasks"][t], metric=UNIT(s), labels=BN[b])      # noqa: E731
            r |= {k: base[k]["test"][t] if k in base else None for k in ("P, four heads",) + B} | dict(A1=g(a1, "v1"), centroid=g(z, "cen"), selected=g(z, "v1"), picks=[PN(p) for p in z["best"][t]], v1=PN(z["v1"][t]), regional=PN(z["regional"][t]) if z["state"][t] in ("exact", "neighbourhood", "region") else "none", state=z["state"][t], span=M(z["span"]["seeds"][t]), span_seeds=z["span"]["seeds"][t], span_ci=z["span"]["interval"][t], rho=z["rho"][t], gain=M(z["gain"]["seeds"][t]), gain_ci=z["gain"]["interval"][t], c1=z["verdict"][t][0], c2=z["verdict"][t][1])
            r["against"] = {k: dict(d=z["against"][k]["mean"][t], seeds=z["against"][k]["seeds"][t], ci=z["against"][k]["interval"][t], word=word(z["against"][k]["seeds"][t], z["against"][k]["interval"][t])) for k in ("P, four heads",) + B if k in z["against"]}
            if model == "54E": e = z["against_A1"]; r["against"]["A1"] = dict(d=M(e["seeds"][t]), seeds=e["seeds"][t], ci=e["interval"][t], word=word(e["seeds"][t], e["interval"][t]))      # noqa: E701,E702
            fc = [r["against"][k]["word"] for k in ("FactorCL", "CoMM") if k in r["against"]]; ot = [r["against"][k]["word"] for k in B[:4] if k in r["against"]]; r["fc_run"] = [k for k in ("FactorCL", "CoMM") if k in r["against"]]; r["beats_fc"] = all(w == "better" for w in fc); r["above_fc"] = all(r["against"][k]["d"] > 0 for k in r["fc_run"]); r["beats_all"] = r["beats_fc"] and all(w == "better" for w in ot); r["above_all"] = r["above_fc"] and all(r["against"][k]["d"] > 0 for k in B[:4] if k in r["against"]); yield r


c_ = lambda x: "–" if x is None else f1(x); dd = lambda r, k: "not run" if k not in r["against"] else f"{r['against'][k]['d']:+.1f} [{r['against'][k]['ci'][0]:+.1f}, {r['against'][k]['ci'][1]:+.1f}] {r['against'][k]['word']}"; tab = lambda h, R: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, x)) + " |" for x in R])      # noqa: E731
NOTE = "54E selected: preference by V1 consensus on two seeds, score on the third, four heads. A1: same rule. Baselines: their own best representation by the selection score. Differences: selected 54E minus the model, 95 % interval from paired resampling of the same test units; *better* or *worse* needs the interval and the three seeds on the same side. Preferences: R/U1/U2. Span: reproducible span. Regional *none*: the rule falls back to the centroid."
if __name__ == "__main__":
    ALL = {b: list(rows(b)) for b in BN}; H = ["Task", "P", "SimCLR", "CLIP-style", "Frozen features", "FactorCL", "CoMM", "A1", "54E centroid", "**54E selected**", "Seed 42", "Seed 43", "Seed 44", "V1", "Regional", "Span", "Rank corr.", "vs P", "vs SimCLR", "vs CLIP-style", "vs frozen features", "vs FactorCL", "vs CoMM", "vs A1", "Steering", "Preference"]
    for b, R in ALL.items():
        out = [f"# Exp69: unified table, {BN[b]} of the labels", NOTE]
        for s in ORDER:
            q = [r for r in R if r["source"] == s]
            if q: out.append(f"## {q[0]['dataset']} ({q[0]['metric']})\n\n" + tab(H, [[r["task"], *[c_(r[k]) for k in B], f1(r["A1"]), f1(r["centroid"]), f"**{f1(r['selected'])}**", *r["picks"], r["v1"], f"{r['regional']} ({r['state']})", f"{r['span']:.1f} [{r['span_ci'][0]:.1f}, {r['span_ci'][1]:.1f}]", f"{r['rho']:.2f}", *[dd(r, k) for k in B + ("A1",)], r["c1"], r["c2"]] for r in q]))      # noqa: E701
        open(os.path.join(K.H, "tables", f"unified_{b}.md"), "w").write("\n\n".join(out) + "\n")
    with open(os.path.join(K.H, "tables", "unified.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dataset", "task", "metric", "labels", *B, "P four heads", "A1", "54E centroid", "54E selected", "seed 42", "seed 43", "seed 44", "V1", "regional", "regional state", "span", "span low", "span high", "rank correlation", "steering", "preference", *[f"{x} {k}" for k in B + ("A1",) for x in ("difference", "low", "high", "reading")]])
        for b in ALL:
            for r in ALL[b]: w.writerow([r["dataset"], r["task"], r["metric"], r["labels"], *[None if r[k] is None else round(r[k], 2) for k in B], round(r["P, four heads"], 2), *[round(r[k], 2) for k in ("A1", "centroid", "selected")], *r["picks"], r["v1"], r["regional"], r["state"], round(r["span"], 2), *[round(x, 2) for x in r["span_ci"]], round(r["rho"], 2), r["c1"], r["c2"], *[x for k in B + ("A1",) for x in ([None] * 4 if k not in r["against"] else [round(r["against"][k]["d"], 2), *[round(y, 2) for y in r["against"][k]["ci"]], r["against"][k]["word"]])]])      # noqa: E701
    for b, R in ALL.items():
        print("##", BN[b], len(R), "rows"); y = lambda v: v == "yes"      # noqa: E731
        for lab, k in (("steer+pref+BETTER than F/C", lambda r: y(r["c1"]) and y(r["c2"]) and r["beats_fc"]), ("  ... and better than ALL", lambda r: y(r["c1"]) and y(r["c2"]) and r["beats_all"]), ("steer+pref, mean above F/C, not significant", lambda r: y(r["c1"]) and y(r["c2"]) and r["above_fc"] and not r["beats_fc"]), ("better than F/C but steering or preference not shown", lambda r: r["beats_fc"] and not (y(r["c1"]) and y(r["c2"])))):
            print(lab, len(q := [r for r in R if k(r)])); [print("   ", r["dataset"][:42], "|", r["task"], "| sel %.1f span %.1f rho %.2f" % (r["selected"], r["span"], r["rho"]), {n[:8]: f"{v['d']:+.1f}{v['word'][0]}" for n, v in r["against"].items()}) for r in q]
        print("words", {k: {w: sum(r["against"][k]["word"] == w for r in R if k in r["against"]) for w in ("better", "level", "worse")} for k in B + ("A1",)}); print("steer yes & pref yes", sum(y(r["c1"]) and y(r["c2"]) for r in R))
