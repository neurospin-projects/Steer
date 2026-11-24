"""Build an exp06 dataset: new M1 = (R, U1) from candidate A, B or C; M2 unchanged.

    records 0..2799   labels R, U1, U2, U3 and ids copied from tri15_corr00 (same splits:
                      2400 train / 200 val / 200 test, same factor independence)
                      M1  new: one independent realization per record (render.make)
                      M2  copied byte-for-byte from tri15_u2C (exp03 candidate C)
    records 2800..4799  metadata_heldout.json, DIAGNOSTIC ONLY (never read by the
                      original protocol, which slices records[:2800]): R, U1, U2 drawn
                      uniformly and independently (rng 7777); M2 rendered with the exp03
                      generator, cand C, seed 2027, idx = id -- the same code path as tri15_u2C
Every M1 image comes from its own random streams rng([seed, id, 1|2]); no template is
reused, so train/val/test realizations are independent by construction.

    python steer_v2/exp06_m1_deformation/generate.py --cand A
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
from deformations import GENERATORS   # noqa: E402
import render as RD                   # noqa: E402

SEED, N_HELD, HELD_SEED = 2028, 2000, 7777
M2_CANDIDATES = ["icml_outputs/datasets/tri15_u2C", "icml_outputs/jeanzay/datasets/tri15_u2C"]
_G = {}


def _exp03():
    """exp03 generate.py under its own module name (this file is also called generate)."""
    if "exp03_generate" not in _G:
        import importlib.util
        d = os.path.join(ROOT, "steer_v2", "exp03_texture_redesign")
        sys.path.insert(0, d)
        spec = importlib.util.spec_from_file_location("exp03_generate", os.path.join(d, "generate.py"))
        _G["exp03_generate"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_G["exp03_generate"])
    return _G["exp03_generate"]


def _init(cand, out, m2src, targets):
    _G.update(cand=cand, out=out, m2src=m2src, targets=targets)


def _work(rec):
    Q, _, p = RD.make(_G["cand"], rec["R"], rec["U1"], rec["id"], SEED)
    im = RD.raster(Q)
    Image.fromarray(np.repeat(im[..., None], 3, -1)).save(os.path.join(_G["out"], rec["M1_path"]))
    if rec["id"] < 2800:
        shutil.copyfile(os.path.join(_G["m2src"], rec["M2_path"]), os.path.join(_G["out"], rec["M2_path"]))
    else:
        m2, _ = _exp03().render("C", rec["R"], rec["U2"], rec["id"], 2027, _G["targets"])
        Image.fromarray(m2).save(os.path.join(_G["out"], rec["M2_path"]))
    return {"id": rec["id"], "R": rec["R"], "U1": rec["U1"], "sha": hashlib.sha1(im.tobytes()).hexdigest(), **p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True, choices=sorted(GENERATORS))
    ap.add_argument("--src", default="CoMM/data/tri15_corr00")
    ap.add_argument("--m2-src", default=None, help="tri15_u2C directory (default: first that exists)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from lib.paths import PHASES, assert_writable
    m2src = a.m2_src or next(os.path.join(ROOT, d) for d in M2_CANDIDATES if os.path.isdir(os.path.join(ROOT, d)))
    gc = json.load(open(os.path.join(m2src, "gen_config.json")))
    assert gc["cand"] == "C" and gc["seed"] == 2027, gc
    out = assert_writable(PHASES["exp06"] / "datasets" / f"m1{a.cand}")
    if (out / "metadata.json").exists():
        sys.exit(f"{out} already exists -- refusing to overwrite a dataset")
    for d in ("M1_shape_R_U1", "M2_texture_R_U2"):
        os.makedirs(out / d, exist_ok=True)
    recs = json.load(open(os.path.join(V1_ROOT, a.src, "metadata.json")))
    main_recs = [{k: r[k] for k in ("id", "R", "U1", "U2", "U3", "M1_path", "M2_path")} for r in recs]
    rng = np.random.default_rng(HELD_SEED)
    held = [{"id": 2800 + i, "R": int(rng.integers(15)), "U1": int(rng.integers(10)), "U2": int(rng.integers(10)),
             "U3": -1, "M1_path": f"M1_shape_R_U1/{2800 + i:06d}.png", "M2_path": f"M2_texture_R_U2/{2800 + i:06d}.png"}
            for i in range(N_HELD)]
    t = np.load(os.path.join(m2src, "targets.npz"))
    targets = {"q": t["q"], "prof": t["prof"]}
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.cand, str(out), m2src, targets)) as pool:
        params = pool.map(_work, main_recs + held, chunksize=25)
    json.dump(main_recs, open(out / "metadata.json", "w"))
    json.dump(held, open(out / "metadata_heldout.json", "w"))
    with open(out / "deform_params.jsonl", "w") as f:
        for p in params:
            f.write(json.dumps(p) + "\n")
    code = {n: hashlib.sha256(open(os.path.join(HERE, n), "rb").read()).hexdigest()[:16]
            for n in ("deformations.py", "render.py", "generate.py")}
    json.dump({"cand": a.cand, "class_names": GENERATORS[a.cand][1], "seed": SEED, "streams": "rng([seed,id,1])=nuisance, rng([seed,id,2])=deformation",
               "heldout_seed": HELD_SEED, "n": len(main_recs), "n_heldout": N_HELD, "image_size": RD.SIZE,
               "nuisance": {"S0": RD.S0, "s_range": RD.S_RANGE, "rot_deg": RD.ROT_DEG, "shift": RD.SHIFT, "margin": RD.MARGIN},
               "src_labels": a.src, "m2_src": os.path.relpath(m2src, ROOT), "code_sha": code},
              open(out / "gen_config.json", "w"), indent=2)
    print(f"{out}: {len(main_recs)} + {N_HELD} held-out in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
