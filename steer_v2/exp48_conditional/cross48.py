"""Cross-modality leakage: texture (U2) read from r1 / h1 and deformation (U1) read from r2 / h2, linear and MLP, with the Exp48 probes (eval47b.probe_job, clean).
Same-modality factors of r1, r2 are refitted as a positive control and compared with the saved evaluation. Chance = 10 %.
    python3 steer_v2/exp48_conditional/cross48.py --out <dir>          (GPU, weights needed)
    python3 steer_v2/exp48_conditional/cross48.py --table              (Neurospin, after the pull)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "exp47b_bottleneck")]
RUNS = {"A": "exp48_orig_std_s42", "B": "exp48_orig_cond_s42", "C": "exp48_red_std_s42", "D": "exp48_red_cond_s42", "E": "exp48_red128_cond_s42", "F": "exp48_red128_condmine_s42", "exp29_off_unifull_C": "exp29_off_unifull_C_s42"}
CROSS = (("r1", "U2"), ("r2", "U1"), ("h1", "U2"), ("h2", "U1")); OWN = (("r1", "U1"), ("r2", "U2")); K = ("linear", "mlp"); NAME = {"U1": "deformation", "U2": "texture"}


def table(d):
    R = json.load(open(os.path.join(d, "cross48.json"))); n = [k for k in RUNS if RUNS[k] in R]; L = ["# EXP48 cross-modality leakage in the shared heads (seed 42)", "", "Held-out 3,000 [test 200], %. Chance 10. Linear = primary, MLP = secondary. The last rows are the same-modality leakage, refitted as a positive control.", "",
                                                                                               "| factor <- representation | probe | " + " | ".join(n) + " |", "|---" * (2 + len(n)) + "|"]
    for r, f in CROSS + OWN:
        for k in K:
            L.append(f"| {NAME[f]} <- {r} | {k} | " + " | ".join(f"{100 * R[RUNS[c]][f'{r}|{f}|{k}']['heldout']:.1f} [{100 * R[RUNS[c]][f'{r}|{f}|{k}']['test']:.1f}]" for c in n) + " |")
    dv = [abs(R[RUNS[c]][q]["heldout"] - v["heldout"]) for c in n for e in [os.path.join(d, "eval", RUNS[c] + ".json")] if os.path.exists(e) for q, v in json.load(open(e))["points"]["C"]["0"]["probes"].items() if q in R[RUNS[c]]]
    L += ["", f"Largest difference from the saved Exp48 evaluation over {len(dv)} same-modality probes: {100 * max(dv):.2f} points." if dv else "No saved evaluation to compare with."]
    open(os.path.join(d, "EXP48_cross_modality_tables.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "icml_outputs", "jeanzay", "exp48_conditional")); ap.add_argument("--table", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=22); ap.add_argument("--runs", nargs="+", default=list(RUNS.values())); a = ap.parse_args()
    if a.table:
        table(a.out); return
    import torch
    from joblib import Parallel, delayed
    import eval47b as W
    recs = json.load(open(os.path.join(W.DATA, "metadata.json"))); n, t = W.N_TRAIN, W.N_TEST
    split = {"train": recs[:n], "val": recs[n:n + t], "test": recs[n + t:n + 2 * t], "heldout": json.load(open(os.path.join(W.DATA, "metadata_heldout.json")))}
    lab = {f: {s: np.array([r[f] for r in rr]) for s, rr in split.items()} for f in ("U1", "U2")}; todo, Z = [], {}
    X = {s: [torch.cat(list(torch.utils.data.DataLoader(W.Imgs(W.DATA, rr, k), batch_size=250, num_workers=8))) for k in ("M1_path", "M2_path")] for s, rr in split.items()}
    for run in a.runs:
        m, cfg = W.load(os.path.join(str(W.PHASES["exp29"].parent / "checkpoints"), run), "final", "cuda"); assert cfg["arm"] == "off"
        with torch.no_grad():
            for k in (1, 2):
                H = {s: torch.cat([W.head(m[f"enc_m{k}"], W.trunk(m[f"enc_m{k}"], x[k - 1][i:i + 500].cuda()), *W.mix(W.LAMS["C"])[k - 1]) for i in range(0, len(x[k - 1]), 500)]) for s, x in X.items()}
                Z[run, f"h{k}"] = {s: h.cpu().numpy()[None] for s, h in H.items()}; Z[run, f"r{k}"] = {s: m[f"proj_r{k}"](h).cpu().numpy()[None] for s, h in H.items()}
        todo += [(run, r, f, k) for r, f in CROSS + OWN for k in K]
    out = Parallel(n_jobs=a.n_jobs, backend="loky")(delayed(W.probe_job)(k, Z[run, r], lab[f]) for run, r, f, k in todo); R = {}
    for (run, r, f, k), v in zip(todo, out):
        R.setdefault(run, {})[f"{r}|{f}|{k}"] = v
    os.makedirs(a.out, exist_ok=True); json.dump(R, open(os.path.join(a.out, "cross48.json"), "w"), indent=1); print("DONE", len(todo), "probes")
    if all(r in RUNS.values() for r in a.runs):
        table(a.out)


if __name__ == "__main__":
    main()
