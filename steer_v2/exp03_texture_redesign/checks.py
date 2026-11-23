"""Construction checks for one redesigned dataset (CPU, read only on the data).

    labels      R,U1,U2,U3 identical to the source, record for record
    M1          byte-identical to the source
    diversity   number of distinct M2 images (source: 149 for 2800 records)
    factors     I(U2;R), I(U2;U1), I(R;U1) in bits, next to the source values
    nuisance    I(U2; quartile(param)) for every generator parameter, against the
                mean of 200 label shuffles (bias of the plug-in estimator)
    low-level   in-mask grey mean / std per U2 class
    sheet.png   10 classes x 8 training realizations

    python steer_v2/exp03_texture_redesign/checks.py --data <dataset dir> --tag <name>
"""
import argparse
import collections
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
from lib.paths import out_dir   # noqa: E402


def mi(a, b):
    n = len(a); j = collections.Counter(zip(a, b)); pa = collections.Counter(a); pb = collections.Counter(b)
    return float(sum(c / n * np.log2(c * n / (pa[x] * pb[y])) for (x, y), c in j.items()))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--src", default="CoMM/data/tri15_corr00")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    src = os.path.join(V1_ROOT, a.src)
    S = json.load(open(os.path.join(src, "metadata.json")))
    D = json.load(open(os.path.join(a.data, "metadata.json")))
    rep = {}
    keys = ("id", "R", "U1", "U2", "U3")
    rep["labels_identical"] = len(S) == len(D) and all(all(s[k] == d[k] for k in keys) for s, d in zip(S, D))
    rep["M1_byte_identical"] = all(sha(os.path.join(src, s["M1_path"])) == sha(os.path.join(a.data, d["M1_path"]))
                                   for s, d in zip(S, D))
    imgs = [np.array(Image.open(os.path.join(a.data, d["M2_path"])).convert("L")) for d in D]
    rep["M2_distinct"] = len({im.tobytes() for im in imgs})
    rep["M2_size"] = list(imgs[0].shape)
    col = lambda k: [d[k] for d in D]
    rep["I(U2;R)"], rep["I(U2;U1)"], rep["I(R;U1)"] = mi(col("U2"), col("R")), mi(col("U2"), col("U1")), mi(col("R"), col("U1"))

    pp = os.path.join(a.data, "texture_params.jsonl")
    if os.path.exists(pp):
        P = [json.loads(l) for l in open(pp)]
        rng = np.random.default_rng(0)
        u2 = [p["U2"] for p in P]
        rep["nuisance"] = {}
        for k in P[0]:
            if k in ("id", "U2", "R"):
                continue
            v = np.array([p[k] for p in P])
            b = list(np.searchsorted(np.quantile(v, [.25, .5, .75]), v))
            null = [mi(list(rng.permutation(u2)), b) for _ in range(200)]
            per_cls = [float(np.mean(v[np.array(u2) == c])) for c in range(10)]
            rep["nuisance"][k] = dict(mi=mi(u2, b), null_mean=float(np.mean(null)), null_p95=float(np.quantile(null, .95)),
                                      class_means=per_cls)

    masks = np.load(os.path.join(HERE, "shape_masks_tri15.npz"))["masks"]
    stats = collections.defaultdict(list)
    for d, im in zip(D, imgs):
        k = im.shape[0] // 64
        m = np.kron(masks[d["R"]], np.ones((k, k), bool))
        stats[d["U2"]].append((im[m].mean(), im[m].std()))
    rep["inmask_mean_std_by_U2"] = {c: [float(np.mean([x[0] for x in v])), float(np.std([x[0] for x in v])),
                                        float(np.mean([x[1] for x in v])), float(np.std([x[1] for x in v]))]
                                    for c, v in sorted(stats.items())}

    out = out_dir("exp03", "checks") / a.tag
    out.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out / "checks.json", "w"), indent=2)
    rows = []
    for c in range(10):
        ids = [i for i, d in enumerate(D[:2400]) if d["U2"] == c][:8]
        rows.append(np.concatenate([np.pad(imgs[i], 2, constant_values=128) for i in ids], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(out / "sheet.png")
    print(json.dumps({k: v for k, v in rep.items() if k != "nuisance"}, indent=1))
    for k, v in rep.get("nuisance", {}).items():
        print(f"  nuisance {k:10s} I(U2;q)={v['mi']:.4f}  null mean {v['null_mean']:.4f}  p95 {v['null_p95']:.4f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
