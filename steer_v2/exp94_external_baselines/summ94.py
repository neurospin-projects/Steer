"""Exp94: STEER V2 (four heads, one preference per task chosen on two seeds) minus each external method at a label budget, with the frozen word of Exp69 (better / worse: interval of the paired bootstrap on one side of 0 and the same sign on every seed).   python3 summ94.py [all|few]"""
import json, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); b = (sys.argv[1:] or ["all"])[0]; n = {"better": 0, "worse": 0, "level": 0}; by = {}
for s in ("tri", "tri@test200", "mm_general", "mm", "av", "own_nn", "own_mosei", "own_humor", "C_nn", "C_mosei", "C_humor", "C_mosi", "C_sarcasm", "F_nn", "F_mosei", "F_humor", "F_mosi", "F_sarcasm"):
    f = os.path.join(H, "tables", "json", s + ".json")
    if not os.path.exists(f): continue      # noqa: E701
    d = json.load(open(f)); q = d["budgets"].get(b)
    if q is None: continue      # noqa: E701
    m = q["models"]["54E"]; k = q["kept"] if s != "mm" else q["kept"][-1:]; print(f"\n{s}: STEER " + "  ".join(f"{d['tasks'][t][:14]} {np.mean(m['score']['v1'], 0)[t]:.1f}" for t in k))
    for c, a in m["against"].items():
        if c.split()[0] in ("A1", "54E", "P,", "P", "input"): continue      # noqa: E701
        print(f"   - {c:12s}" + "  ".join(f"{a['mean'][t]:+5.1f} [{a['ci'][t][0]:+.1f},{a['ci'][t][1]:+.1f}] {dict(better='BETTER', worse='WORSE', level='-')[a['word'][t]]:6s}" for t in k))
        for t in k: by.setdefault(c, dict(n))[a["word"][t]] += 1      # noqa: E701
print("\nall rows, before any correction:", *[f"{c}: {v}" for c, v in by.items()], sep="\n   ")
