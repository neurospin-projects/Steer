"""Exp14 data: 7,200 additional TRAINING pairs and a SEALED final evaluation set, same frozen generators.

The original benchmark (exp07 trifeature_v2_A_C: train 2400 / val 200 / test 200 / held-out 3000) is not touched.
Extra training pairs = three independent replicates of the original TRAINING label design (exp07 build_dataset.labels):
each replicate = every (R, U1, U2) combination once (1500) + 900 records with exactly uniform pairwise margins
(U2 = sigma((U1 + R + j) mod 10), j in {0,1,2,5,6,7}), with its own label seed and sigma -> 3 x 2400 = 7200 records, so
the expanded training set (9600) has the same per-replicate margins as the original. Images are rendered by the exact
exp07 worker (exp06 candidate A for M1, exp03 candidate C for M2, the same render seeds 2028 / 2027), with record ids
5800 + k (k < 7200), i.e. render indices 105800+, disjoint from every existing image (ids 0-5799).
Sealed final evaluation set: every combination twice (3000), ids 13000 + k, its own label seed; written to
icml_outputs/exp14_datascale/sealed_final_eval/ with a SEALED.md and a SHA-256 manifest. No script reads it; it must not
be probed during development.

    python3 steer_v2/exp14_datascale/build_extra.py --workers 32
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp07_final_benchmark"))
import build_dataset as BD                                   # noqa: E402  (the exact exp07 generator)
from lib.paths import PHASES, assert_writable                # noqa: E402

ID_EXTRA, ID_SEALED = 5800, 13000
LABEL_SEED_EXTRA, LABEL_SEED_SEALED = 20261212, 20261299


def train_design(rng):
    grid = [(R, U1, U2) for R, U1, U2 in itertools.product(range(15), range(10), range(10))]
    sigma = rng.permutation(10)
    extra = [(R, U1, int(sigma[(U1 + R + j) % 10])) for R in range(15) for U1 in range(10) for j in BD.J]
    rec = [grid[i] for i in rng.permutation(1500)] + extra
    return [rec[i] for i in rng.permutation(len(rec))], sigma.tolist()


def rec(i, R, U1, U2):
    return {"id": i, "R": int(R), "U1": int(U1), "U2": int(U2), "U3": -1,
            "M1_path": f"M1_shape_R_U1/{i:06d}.png", "M2_path": f"M2_texture_R_U2/{i:06d}.png"}


def render(out, recs, targets, workers):
    for d in ("M1_shape_R_U1", "M2_texture_R_U2"):
        os.makedirs(out / d, exist_ok=True)
    with Pool(workers, initializer=BD._init, initargs=(str(out), targets)) as pool:
        return pool.map(BD._work, recs, chunksize=25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    root = PHASES["exp14"]
    out_x = assert_writable(root / "dataset" / "trifeature_v2_A_C_train_extra7200")
    out_s = assert_writable(root / "sealed_final_eval" / "trifeature_v2_A_C_final_eval3000")
    for o in (out_x, out_s):
        if (o / "metadata.json").exists() or any(o.glob("metadata_*.json")):
            sys.exit(f"{o} already exists -- refusing to overwrite a dataset")
    u2c = next(os.path.join(BD.ROOT, d) for d in BD.U2C if os.path.isdir(os.path.join(BD.ROOT, d)))
    t = np.load(os.path.join(u2c, "targets.npz"))
    targets = {"q": t["q"], "prof": t["prof"]}
    rng = np.random.default_rng(LABEL_SEED_EXTRA)
    lab, sig = [], []
    for rep in range(3):
        l_, s_ = train_design(rng); lab += l_; sig.append(s_)
    extra = [rec(ID_EXTRA + k, *l) for k, l in enumerate(lab)]
    rs = np.random.default_rng(LABEL_SEED_SEALED)
    grid = [(R, U1, U2) for R, U1, U2 in itertools.product(range(15), range(10), range(10))]
    held = grid + grid
    sealed = [rec(ID_SEALED + k, *held[i]) for k, i in enumerate(rs.permutation(len(held)))]
    t0 = time.time()
    files = {"exp14/build_extra.py": __file__, "exp07/build_dataset.py": BD.__file__}
    for out, recs, name, extra_cfg in ((out_x, extra, "metadata_train_extra.json", {"replicate_sigmas": sig}),
                                       (out_s, sealed, "metadata_final_eval.json", {})):
        params = render(out, recs, targets, a.workers)
        json.dump(recs, open(out / name, "w"))
        with open(out / "render_params.jsonl", "w") as f:
            for p in params:
                f.write(json.dumps(p) + "\n")
        json.dump(dict(source="exp07 build_dataset._work (exp06 candidate A / exp03 candidate C)", seed_M1=BD.SEED_M1, seed_M2=BD.SEED_M2,
                       idx_offset=BD.IDX0, ids=[recs[0]["id"], recs[-1]["id"]], n=len(recs),
                       label_seed=LABEL_SEED_EXTRA if out == out_x else LABEL_SEED_SEALED, **extra_cfg,
                       code_sha={k: hashlib.sha256(open(v, "rb").read()).hexdigest()[:16] for k, v in files.items()},
                       command=" ".join(sys.argv)), open(out / "gen_config.json", "w"), indent=2)
        print(f"{out}: {len(recs)} records rendered ({time.time() - t0:.0f}s)", flush=True)
    man = {p["id"]: [p["sha_M1"], p["sha_M2"]] for p in map(json.loads, open(out_s / "render_params.jsonl"))}
    json.dump(man, open(out_s / "sha_manifest.json", "w"))
    open(out_s / "SEALED.md", "w").write(
        "# SEALED final evaluation set — do not probe during development\n\n"
        "3000 records (every (R, U1, U2) combination twice), rendered with the frozen exp07 generators, ids 13000-15999.\n"
        "Created 2026-12-12 for Exp14; reserved for the final evaluation of the completed method. No development script\n"
        "reads this directory. Integrity: sha_manifest.json (per-image SHA-1 of the M1 / M2 arrays).\n")
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
