"""Construction check for M1 = (R, U1) of the original dataset (read only).

Counts distinct M1 images per (R, U1) and in total, checks whether test images are
copies of training images, measures silhouette area per U1 (does the deformation
change size?), and writes a sheet: rows = 15 shapes, columns = 10 deformations.

    python steer_v2/exp05_m1_audit/m1_checks.py
"""
import collections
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

D = os.path.join(V1_ROOT, "CoMM/data/tri15_corr00")
recs = json.load(open(os.path.join(D, "metadata.json")))
ims = [np.array(Image.open(os.path.join(D, r["M1_path"])).convert("L")) for r in recs]
key = [im.tobytes() for im in ims]
rep = {"n_records": len(recs), "M1_distinct": len(set(key))}
per = collections.defaultdict(set)
for r, k in zip(recs, key):
    per[(r["R"], r["U1"])].add(k)
rep["max_distinct_per_(R,U1)"] = max(len(v) for v in per.values())
rep["n_(R,U1)_cells"] = len(per)
train = set(key[:2400])
rep["test_images_seen_in_train"] = sum(k in train for k in key[2600:2800])
area = collections.defaultdict(list)
for r, im in zip(recs, ims):
    area[r["U1"]].append(float((im < 128).mean()))
rep["silhouette_area_by_U1"] = {u: round(float(np.mean(v)), 4) for u, v in sorted(area.items())}
first = {}
for r, im in zip(recs, ims):
    first.setdefault((r["R"], r["U1"]), im)
sheet = np.concatenate([np.concatenate([np.pad(first.get((R, U), np.full((64, 64), 128, np.uint8)), 1, constant_values=128)
                                        for U in range(10)], 1) for R in range(15)], 0)
out = out_dir("exp05", "m1_checks")
Image.fromarray(sheet).resize((sheet.shape[1] * 2, sheet.shape[0] * 2), Image.NEAREST).save(out / "sheet_R_x_U1.png")
json.dump(rep, open(out / "checks.json", "w"), indent=2)
print(json.dumps(rep, indent=1))
print("->", out)
