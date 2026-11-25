"""Exp07 Phase 1: the final paired benchmark, M1 = exp06 candidate A, M2 = exp03 candidate C.

    X1 = render_A(R, U1, N1)   steer_v2/exp06_m1_deformation/render.make("A", ...), seed 2028
    X2 = render_C(R, U2, N2)   steer_v2/exp03_texture_redesign/generate.render("C", ...), seed 2027,
                               calibration targets read from tri15_u2C/targets.npz
Both generators are used unchanged. Every image index is offset by IDX0 = 100000 so no
realization coincides with an exp03-exp06 image. M1 and M2 never share a random stream:
M1 uses rng([2028, idx, 1|2]), M2 uses rng([2027, idx]); the only shared variable is R.

Labels (no record is copied from tri15_corr00):
    train   2400  = every one of the 15x10x10 (R,U1,U2) combinations once (1500)
                  + 900 records whose pairwise margins are EXACTLY uniform:
                    U2 = sigma((U1 + R + j) mod 10), j in {0,1,2,5,6,7}, sigma a random
                    permutation  ->  each (R,U1) 16x, (R,U2) 16x, (U1,U2) 24x, R 160x, U1/U2 240x
                    (triples then occur 1 or 2 times: P(U2 | R,U1) <= 2/16, documented)
    val      200  balanced_draw: U1/U2 20x, every (U1,U2) 2x, R 13-14x, (R,U1)/(R,U2) <= 2x
    test     200  idem, disjoint triples from val
    heldout 3000  every combination exactly twice (metadata_heldout.json, diagnostic test set)
Record order within each split is shuffled; ids = row index. Splits keep the protocol
layout records[:2400] / [2400:2600] / [2600:2800] read by pareto_ssl/datasets.py.

    python steer_v2/exp07_final_benchmark/build_dataset.py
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
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
sys.path.insert(0, os.path.join(ROOT, "steer_v2", "exp06_m1_deformation"))
import render as M1R                                      # noqa: E402

NAME = "trifeature_v2_A_C"
SEED_M1, SEED_M2, LABEL_SEED, IDX0 = 2028, 2027, 20261125, 100_000
J = (0, 1, 2, 5, 6, 7)
U2C = ["icml_outputs/datasets/tri15_u2C", "icml_outputs/jeanzay/datasets/tri15_u2C"]
_G = {}


def _exp03():
    if "m" not in _G:
        import importlib.util
        d = os.path.join(ROOT, "steer_v2", "exp03_texture_redesign")
        sys.path.insert(0, d)
        spec = importlib.util.spec_from_file_location("exp03_generate", os.path.join(d, "generate.py"))
        _G["m"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_G["m"])
    return _G["m"]


def balanced_draw(n, rng, used=(), iters=200_000):
    """n = 200 records with U1, U2 exactly uniform (each (U1,U2) pair n/100 times) and R as
    uniform as n/15 allows; then R values are swapped between records (local search) until
    every (R,U1) and (R,U2) count is <= ceil(n/150) and no triple repeats or is in `used`."""
    i = np.arange(n)
    pu1, pu2 = rng.permutation(10), rng.permutation(10)
    U1 = pu1[i % 10]
    U2 = pu2[(i % 10 + (i // 10) // 2) % 10]
    R = rng.permutation(np.resize(rng.permutation(15), n))
    cap = int(np.ceil(n / 150))

    def bad(R):
        t = list(zip(R, U1, U2))
        c1 = np.zeros((15, 10), int); c2 = np.zeros((15, 10), int)
        np.add.at(c1, (R, U1), 1); np.add.at(c2, (R, U2), 1)
        return (np.maximum(c1 - cap, 0).sum() + np.maximum(c2 - cap, 0).sum()
                + (len(t) - len(set(t))) + sum(x in used for x in t))
    b = bad(R)
    for _ in range(iters):
        if b == 0:
            return [(int(r), int(a), int(c)) for r, a, c in zip(R, U1, U2)]
        x, y = rng.integers(n, size=2)
        if R[x] == R[y]:
            continue
        R[x], R[y] = R[y], R[x]
        nb = bad(R)
        if nb <= b:
            b = nb
        else:
            R[x], R[y] = R[y], R[x]
    raise RuntimeError("balanced draw failed")


def labels():
    rng = np.random.default_rng(LABEL_SEED)
    grid = [(R, U1, U2) for R, U1, U2 in itertools.product(range(15), range(10), range(10))]
    sigma = rng.permutation(10)
    extra = [(R, U1, int(sigma[(U1 + R + j) % 10])) for R in range(15) for U1 in range(10) for j in J]
    train = [grid[i] for i in rng.permutation(1500)] + extra
    train = [train[i] for i in rng.permutation(len(train))]
    val = balanced_draw(200, rng)
    test = balanced_draw(200, rng, used=set(val))
    val = [val[k] for k in rng.permutation(len(val))]       # no ordering structure
    test = [test[k] for k in rng.permutation(len(test))]
    held = grid + grid
    held = [held[i] for i in rng.permutation(len(held))]
    return train + val + test, held, sigma


def _work(rec):
    Q, _, p1 = M1R.make("A", rec["R"], rec["U1"], IDX0 + rec["id"], SEED_M1)
    m1 = M1R.raster(Q)
    Image.fromarray(np.repeat(m1[..., None], 3, -1)).save(os.path.join(_G["out"], rec["M1_path"]))
    m2, p2 = _exp03().render("C", rec["R"], rec["U2"], IDX0 + rec["id"], SEED_M2, _G["targets"])
    Image.fromarray(m2).save(os.path.join(_G["out"], rec["M2_path"]))
    return {"id": rec["id"], "R": rec["R"], "U1": rec["U1"], "U2": rec["U2"],
            "sha_M1": hashlib.sha1(m1.tobytes()).hexdigest(), "sha_M2": hashlib.sha1(m2.tobytes()).hexdigest(),
            "m1": {k: float(v) for k, v in p1.items()}, "m2": {k: float(v) for k, v in p2.items()}}


def _init(out, targets):
    _G.update(out=out, targets=targets)


def sheet(out, recs, n=24):
    """Paired samples: M1 above M2, n columns, first n training records."""
    cols = []
    for r in recs[:n]:
        a = np.array(Image.open(os.path.join(out, r["M1_path"])).convert("RGB"))
        b = np.array(Image.open(os.path.join(out, r["M2_path"])).convert("RGB"))
        cols.append(np.pad(np.concatenate([a, np.full((4, a.shape[1], 3), 150, np.uint8), b], 0),
                           ((3, 3), (3, 3), (0, 0)), constant_values=150))
    rows = [np.concatenate(cols[i:i + 8], 1) for i in range(0, n, 8)]
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(out, "paired_samples.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from lib.paths import PHASES, assert_writable
    out = assert_writable(PHASES["exp07"] / "dataset" / NAME)
    if (out / "metadata.json").exists():
        sys.exit(f"{out} already exists -- refusing to overwrite a dataset")
    for d in ("M1_shape_R_U1", "M2_texture_R_U2"):
        os.makedirs(out / d, exist_ok=True)
    u2c = next(os.path.join(ROOT, d) for d in U2C if os.path.isdir(os.path.join(ROOT, d)))
    t = np.load(os.path.join(u2c, "targets.npz"))
    targets = {"q": t["q"], "prof": t["prof"]}
    main_l, held_l, sigma = labels()

    def rec(i, R, U1, U2):
        return {"id": i, "R": int(R), "U1": int(U1), "U2": int(U2), "U3": -1,
                "M1_path": f"M1_shape_R_U1/{i:06d}.png", "M2_path": f"M2_texture_R_U2/{i:06d}.png"}
    recs = [rec(i, *l) for i, l in enumerate(main_l)]
    held = [rec(len(recs) + i, *l) for i, l in enumerate(held_l)]
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(str(out), targets)) as pool:
        params = pool.map(_work, recs + held, chunksize=25)
    json.dump(recs, open(out / "metadata.json", "w"))
    json.dump(held, open(out / "metadata_heldout.json", "w"))
    with open(out / "render_params.jsonl", "w") as f:
        for p in params:
            f.write(json.dumps(p) + "\n")
    files = {"exp07/build_dataset.py": __file__,
             "exp06/deformations.py": os.path.join(ROOT, "steer_v2/exp06_m1_deformation/deformations.py"),
             "exp06/render.py": os.path.join(ROOT, "steer_v2/exp06_m1_deformation/render.py"),
             "exp03/generate.py": os.path.join(ROOT, "steer_v2/exp03_texture_redesign/generate.py"),
             "exp03/textures.py": os.path.join(ROOT, "steer_v2/exp03_texture_redesign/textures.py"),
             "exp03/normalise.py": os.path.join(ROOT, "steer_v2/exp03_texture_redesign/normalise.py"),
             "exp03/shape_masks_tri15.npz": os.path.join(ROOT, "steer_v2/exp03_texture_redesign/shape_masks_tri15.npz")}
    json.dump({"name": NAME, "version": "v2.0-candidate", "M1": "exp06 candidate A", "M2": "exp03 candidate C",
               "seed_M1": SEED_M1, "seed_M2": SEED_M2, "label_seed": LABEL_SEED, "idx_offset": IDX0,
               "streams": {"M1": "rng([2028, IDX0+id, 1])=nuisance, rng([2028, IDX0+id, 2])=deformation",
                           "M2": "rng([2027, IDX0+id])=texture realization"},
               "M2_targets_from": os.path.relpath(u2c, ROOT), "extra_design": {"J": J, "sigma": sigma.tolist()},
               "splits": {"train": [0, 2400], "val": [2400, 2600], "test": [2600, 2800], "heldout": "metadata_heldout.json"},
               "image_size": 128, "command": "python steer_v2/exp07_final_benchmark/build_dataset.py",
               "code_sha": {k: hashlib.sha256(open(v, "rb").read()).hexdigest()[:16] for k, v in files.items()}},
              open(out / "gen_config.json", "w"), indent=2)
    sheet(str(out), recs)
    print(f"{out}: {len(recs)} + {len(held)} held-out in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
