"""Exp70, prepared, NOT launched.   Runs are named 54E_iso
    python3 train70.py --data trifeature --seed 42 [--branch …]        -> icml_outputs/checkpoints/steer_exp50_iso_54E_s42
    python3 train70.py --data mmimdb --seed 42                          -> icml_outputs/exp70/exp58/runs/mmimdb/54E_iso_s42
    python3 train70.py --data mosei_multitask --sampling controlled --seed 42"""
import json
import os
import sys

import iso70

HERE = os.path.dirname(os.path.abspath(__file__)); i = sys.argv.index("--data"); D = sys.argv[i + 1]; del sys.argv[i:i + 2]; add = lambda *q: [sys.path.insert(0, os.path.join(HERE, "..", x)) for x in q]      # noqa: E731
if D == "trifeature":
    add("steer_exp50", "steer_exp54"); import train54 as S      # noqa: E702
    iso70.install(S); sys.argv += ["--config", "54E", "--tag", "_iso"]; S.main()
elif D == "mmimdb":
    add("exp67_mmimdb"); import pipe67 as P      # noqa: E702
    out = os.environ.get("SMOKE_OUT") or os.path.join(P.M.BASE, "..", "exp70"); os.makedirs(out, exist_ok=True); P.install(out); P.official_optimisation(); assert P.TR.O is P.O; iso70.install(P.O.S, P.O); sys.argv += ["--exp", "exp58", "--config", "54E", "--tag", "_iso", "--dataset", "mmimdb", "--sampling", "standard"]; P.TR.main()
else:
    add("exp53_realdata"); import train53 as TR      # noqa: E702
    iso70.install(TR.O.S, TR.O); sys.argv += ["--exp", "exp58", "--config", "54E", "--tag", "_iso", "--dataset", D]; TR.main()
print("Exp70", json.dumps(dict(data=D, penalty_reaches="adapters only", gamma_calibrated_on="adapters")), flush=True)
