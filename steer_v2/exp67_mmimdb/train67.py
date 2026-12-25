"""python3 train67.py --exp exp58 --config P|A1|54E|SimCLR --seed 42      |      --exp exp53 --config shared      |      --exp exp53 --config vision|text --reference <folder of shared>
Weights: icml_outputs/exp67/<exp>/runs/mmimdb/<config>_s<seed>;   shared, vision, text = the R, U1, U2 specialists"""
import json
import os
import sys

import pipe67 as P

out = P.M.BASE if not os.environ.get("SMOKE_OUT") else os.environ["SMOKE_OUT"]; os.makedirs(out, exist_ok=True); P.install(out); P.official_optimisation(); sys.argv += ["--dataset", "mmimdb", "--sampling", "standard"]
print("pipeline", json.dumps(dict(batch=P.M.B, epochs=P.EPOCHS, optimiser=f"AdamW {P.LR}, weight decay {P.WD}", schedule=f"warm-up {P.WARM} epochs from {P.LOW}, cosine to {P.LOW}", clipping=None, adapters=f"rank {P.RANK}, scale {P.ALPHA / P.RANK}, same learning rate", heads=P.PROJ)), flush=True); P.TR.main()
