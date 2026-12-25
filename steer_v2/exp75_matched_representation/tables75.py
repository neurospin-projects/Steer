"""python3 tables75.py      -> tables/EXP75_table_all_labels.md, _few_labels.md: one table per dataset, model x format; differences of the STEER models in the same format"""
import json, os      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "tables", "json"); ORD = ("tri", "mm:general", "mm", "av", "own:nn", "own:mosei", "own:humor", "C:nn", "C:mosei", "C:humor", "F:nn", "F:mosei", "F:humor"); RN = ("SimCLR", "CLIP-style", "GMC", "FactorCL", "CoMM", "P", "A1 centroid", "A1 selected", "54E centroid", "54E selected", "E70 centroid", "E70 selected", "E71 centroid", "E71 selected"); LB = {"P": "P (plain, no steering)"}; FM = (("E", "Encoders"), ("H", "Heads"), ("EH", "Encoders + heads")); M = np.mean
keep = dict(zip(("own:mosei", "C:mosei", "F:mosei"), ([-1],) * 3)) | {"mm": [-1]}; nice = lambda k: LB.get(k, k.replace("E70", "Exp70").replace("E71", "Exp71"))      # noqa: E731
for b, bn, fn in (("all", "100 % of the labels", "all_labels"), ("few", "5-10 % of the labels", "few_labels")):
    out = [f"# Exp75: the same representation for every method, {bn}", "Mean of three seeds. Heads: trained heads only (SimCLR: u1, u2; FactorCL: its projections; CoMM: its projection head). Encoders of CoMM = its fused output. Selected: preference chosen on two seeds, scored on the third. Best format: chosen by the selection score. A dash: not available."]
    for s in ORD:
        f = os.path.join(D, s.replace(":", "_") + ".json")
        if not os.path.exists(f) or b not in (J := json.load(open(f)))["budgets"]: continue      # noqa: E701
        R = J["budgets"][b]["scores"]; W = J["budgets"][b]["differences"]
        for t in keep.get(s, range(len(J["tasks"]))):
            L = [[nice(k)] + [f"{M(R[k][x]['seeds'], 0)[t]:.1f}" if x in R[k] else "–" for x, _ in FM] + [f"{M(R[k]['best']['seeds'], 0)[t]:.1f} ({dict(FM)[R[k]['best']['format'][t]].lower()})"] for k in RN if k in R]; out.append(f"## {J['title']}: {J['tasks'][t]}\n\n| Method | " + " | ".join(n for _, n in FM) + " | Best format |\n|---|" + "---|" * 4 + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in L))
            d = lambda x, y, f: "–" if f"{x} | {y} | {f}" not in W else (lambda q: f"{q['mean'][t]:+.1f} [{q['interval'][t][0]:+.1f}, {q['interval'][t][1]:+.1f}] {q['word'][t]}")(W[f"{x} | {y} | {f}"])      # noqa: E731
            L = [[nice(x), y if y != "P" else "P (plain)"] + [d(x, y, f) for f in ("E", "H", "EH", "best")] for x in ("A1 selected", "54E selected", "E70 selected", "E71 selected") if x in R for y in ("SimCLR", "CLIP-style", "GMC", "FactorCL", "CoMM", "P") if y in R]; out.append("| Model | Against | " + " | ".join(n for _, n in FM) + " | Best formats |\n|---|---|" + "---|" * 4 + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in L))
    open(os.path.join(H, "tables", f"EXP75_table_{fn}.md"), "w").write("\n\n".join(out) + "\n")
