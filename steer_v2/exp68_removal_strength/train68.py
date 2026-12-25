"""Exp68: Exp54E on MM-IMDb with its encoder removal term multiplied by one constant. The trainer (exp53_realdata/train53.py) and the pipeline (exp67_mmimdb) are unchanged.
    python3 train68.py --strength 0.25 --seed 42      -> icml_outputs/exp68/exp58/runs/mmimdb/54E_m025_s42
P_i = strength * ramp * gamma_i * [l_R W(h_i) + l_Ui B(h_i)] / (V(h_i) + eps).  gamma_i is calibrated by the trainer on the gradient of the term WITHOUT the strength, so the strength scales the target ratio of removal to acquisition gradients"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "exp67_mmimdb")); i = sys.argv.index("--strength"); C = float(sys.argv[i + 1]); del sys.argv[i:i + 2]
import pipe67 as P                                                  # noqa: E402

out = os.environ.get("SMOKE_OUT") or os.path.join(P.M.BASE, "..", "exp68"); os.makedirs(out, exist_ok=True); P.install(out); P.official_optimisation(); step0 = P.O.step


def step(m, G, prefs, x, ctx, gam):
    return step0(m, G, prefs, x, ctx, {k: C * v for k, v in gam.items()})


assert P.TR.O is P.O; P.O.step = step; tag = f"_m{round(100 * C):03d}"; sys.argv += ["--exp", "exp58", "--config", "54E", "--tag", tag, "--dataset", "mmimdb", "--sampling", "standard"]; seed = sys.argv[sys.argv.index("--seed") + 1]
print("removal strength", C, "| the gamma printed below is the calibrated one, before the strength", flush=True); P.TR.main()
f = os.path.join(out, "exp58", "runs", "mmimdb", f"54E{tag}_s{seed}", "config.json"); c = json.load(open(f)); c["removal_strength"] = C; json.dump(c, open(f, "w"), indent=1)
