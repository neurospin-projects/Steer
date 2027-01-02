"""Exp94: DeCUR, FOCAL or FOCALnoTemp in the pipelines of Exp64 (F, C) and Exp67 (mm): base58.py with the data, encoder and optimiser of the pipeline, as GMC in Exp79.   python3 patch94.py train94.py --family F|C|mm --dataset mosi --method DeCUR --seed 42"""
import os
import sys

H = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); a = sys.argv; i = a.index("--family"); fam = a[i + 1]; del a[i:i + 2]; ds = a[a.index("--dataset") + 1]; sys.path[:0] = [os.path.join(H, q) for q in (("exp67_mmimdb",) if fam == "mm" else ("exp64_matched_pipelines",)) + ("exp58_realdata_steer", "exp53_realdata")]; out = os.environ.get("SMOKE_OUT")
if fam == "mm":
    import pipe67 as P; out = out or P.M.BASE; P.install(out)      # noqa: E702
else:
    import pipe64 as P; out = os.path.join(os.environ.get("STEER_V2_OUT") or os.path.join(P.D.ROOT, "icml_outputs"), "exp64", fam); P.install(fam, ds, out)      # noqa: E702
P.official_optimisation(); os.makedirs(out, exist_ok=True); import base58 as B      # noqa: E402,E702
B.OUT = out; a += ["--sampling", "standard"]; print("pipeline", fam, ds, "batch", B.D.B, "epochs", B.D.EPOCHS[ds], flush=True); B.main()
