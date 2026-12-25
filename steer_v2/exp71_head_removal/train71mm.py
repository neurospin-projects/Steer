"""Exp71 on MM-IMDb, removal through the heads only.   python3 train71mm.py --seed 42        -> icml_outputs/exp71/exp58/runs/mmimdb/54E_h71_s42
The name of the configuration stays 54E (the switch that starts the penalty schedule); the encoder penalty itself is replaced by the head penalties."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); [sys.path.insert(0, os.path.join(HERE, "..", q)) for q in ("exp67_mmimdb",)]; sys.path.insert(0, HERE)
import pipe67 as P      # noqa: E402
import iso71real      # noqa: E402

out = os.environ.get("SMOKE_OUT") or os.path.join(P.M.BASE, "..", "exp71"); os.makedirs(out, exist_ok=True); P.install(out); P.official_optimisation(); assert P.TR.O is P.O; iso71real.install(P.O, P.TR)
sys.argv += ["--exp", "exp58", "--config", "54E", "--tag", "_h71", "--dataset", "mmimdb", "--sampling", "standard"]; print("Exp71", json.dumps(dict(penalty_reaches="heads only", encoder_penalty=False)), flush=True); P.TR.main()
