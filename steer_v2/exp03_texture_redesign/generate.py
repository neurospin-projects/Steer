"""Build a Trifeature variant whose M2 texture factor comes from candidate A, B or C.

Construction kept from the source dataset (default tri15_corr00, never modified):
    labels      R, U1, U2, U3 copied record-for-record -> identical factor
                (in)dependence, identical splits (first 2400 train, 200 val, 200 test)
    M1 = (R,U1) copied byte-for-byte
    M2 = (R,U2) the ORIGINAL silhouette of shape R (deformation 0, from
                shape_masks_tri15.npz, upsampled x2 nearest) filled with a NEW
                realization of texture U2; background white as before
Changed: M2 is 128x128 (was 64) so a texture has room for structure, and every
image is a distinct realization (the original has 149 distinct M2 images for 2800
records: one fixed template per (R,U2)).

Texture grey levels are hist-matched INSIDE the mask to one candidate-level target
and mapped to [20,200], so in-mask mean, contrast and histogram are identical for
every class, and the silhouette always stands out from the white background.

    python steer_v2/exp03_texture_redesign/generate.py --cand A
    python steer_v2/exp03_texture_redesign/generate.py --cand A --preview <dir>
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

from textures import GENERATORS, LO, N_CLASSES          # noqa: E402
from normalise import normalise, hist_match, quantiles, radial_profile  # noqa: E402

LOW, HIGH = 20.0, 200.0
_MASKS = np.load(os.path.join(HERE, "shape_masks_tri15.npz"))["masks"]


def mask_for(R):
    m = _MASKS[R]
    k = LO // m.shape[0]
    return np.kron(m, np.ones((k, k), bool))


def calibrate(cand, seed, n_per_class=30):
    gen = GENERATORS[cand][0]
    rng = np.random.default_rng([seed, 999_999])
    fields = [gen(c, rng)[0] for c in range(N_CLASSES) for _ in range(n_per_class)]
    return {"q": quantiles(fields), "prof": np.mean([radial_profile(f) for f in fields], 0)}


def render(cand, R, U2, idx, seed, targets):
    rng = np.random.default_rng([seed, idx])
    f, params = GENERATORS[cand][0](U2, rng)
    f = normalise(f, cand, targets, rng)
    m = mask_for(R)
    f = hist_match(f, targets["q"], mask=m, rng=rng)
    q0, q1 = targets["q"][0], targets["q"][-1]
    g = np.full(f.shape, 255.0)
    g[m] = LOW + (HIGH - LOW) * (f[m] - q0) / max(q1 - q0, 1e-12)
    img = np.repeat(np.clip(np.round(g), 0, 255).astype(np.uint8)[..., None], 3, -1)
    return img, params


_G = {}


def _work(args):
    rec, out, cand, seed = args
    img, params = render(cand, rec["R"], rec["U2"], rec["id"], seed, _G["targets"])
    Image.fromarray(img).save(os.path.join(out, "M2_texture_R_U2", f"{rec['id']:06d}.png"))
    return {"id": rec["id"], "U2": rec["U2"], "R": rec["R"], **{k: float(v) for k, v in params.items()}}


def _init(targets):
    _G["targets"] = targets


def preview(cand, seed, out, n=8):
    os.makedirs(out, exist_ok=True)
    targets = calibrate(cand, seed)
    names = GENERATORS[cand][1]
    rows = []
    for c in range(N_CLASSES):
        row = [render(cand, R=(c + k) % 15, U2=c, idx=10_000 * c + k, seed=seed, targets=targets)[0]
               for k in range(n)]
        rows.append(np.concatenate([np.pad(r, ((2, 2), (2, 2), (0, 0)), constant_values=128) for r in row], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(out, f"preview_{cand}.png"))
    print(f"preview_{cand}.png  rows = {names}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True, choices=sorted(GENERATORS))
    ap.add_argument("--src", default="CoMM/data/tri15_corr00", help="relative to STEER_V1_ROOT, read only")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--preview", default=None, help="write a class x realization sheet here and exit")
    a = ap.parse_args()

    if a.preview:
        return preview(a.cand, a.seed, a.preview)

    from lib.paths import PHASES, assert_writable
    out = assert_writable(PHASES["datasets"] / f"tri15_u2{a.cand}")
    if (out / "metadata.json").exists():
        sys.exit(f"{out} already exists -- refusing to overwrite a dataset")
    src = os.path.join(V1_ROOT, a.src)
    recs = json.load(open(os.path.join(src, "metadata.json")))
    for d in ("M1_shape_R_U1", "M2_texture_R_U2"):
        os.makedirs(out / d, exist_ok=True)

    t0 = time.time()
    targets = calibrate(a.cand, a.seed)
    np.savez(out / "targets.npz", **targets)
    new = []
    for r in recs:
        shutil.copyfile(os.path.join(src, r["M1_path"]), out / r["M1_path"])
        new.append({k: r[k] for k in ("id", "R", "U1", "U2", "U3")} |
                   {"M1_path": r["M1_path"], "M2_path": r["M2_path"]})
    with Pool(a.workers, initializer=_init, initargs=(targets,)) as pool:
        params = pool.map(_work, [(r, str(out), a.cand, a.seed) for r in recs], chunksize=20)
    json.dump(new, open(out / "metadata.json", "w"))
    with open(out / "texture_params.jsonl", "w") as f:
        for p in params:
            f.write(json.dumps(p) + "\n")
    code = {n: hashlib.sha256(open(os.path.join(HERE, n), "rb").read()).hexdigest()[:16]
            for n in ("textures.py", "normalise.py", "generate.py", "shape_masks_tri15.npz")}
    json.dump({"cand": a.cand, "class_names": GENERATORS[a.cand][1], "seed": a.seed, "src": a.src,
               "n": len(recs), "image_size": LO, "grey_range": [LOW, HIGH], "code_sha": code},
              open(out / "gen_config.json", "w"), indent=2)
    print(f"{out}: {len(recs)} records in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
