"""Extract the 15 shape silhouettes (R) used by the original M2 renderer.

The original M2 image is draw_shape_image(R, U1=0, color=(0,0,0), texture_id=U2):
the shape at deformation 0, filled with texture U2. Calling it with texture_id=None
gives the same silhouette in solid black, i.e. exactly the original R rendering.
Needs CPython 3.12 (the renderer only survives as bytecode), so it is run ONCE and
the masks are stored next to this file; the generators then run anywhere.

    python3 steer_v2/exp03_texture_redesign/extract_masks.py
"""
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
sys.modules.setdefault("tqdm", types.SimpleNamespace(tqdm=lambda x, *a, **k: x))
sys.path.insert(0, os.path.join(V1_ROOT, "pareto_ssl", "trifeature"))
from generate_corr_variant import load_generator   # noqa: E402

m = load_generator(os.path.join(V1_ROOT, "__pycache__", "generate_trifeature_corr00_15shapes.cpython-312.pyc"))
masks = np.stack([np.array(m.draw_shape_image(R=R, U1=0, color=(0, 0, 0), texture_id=None,
                                              size=m.IMAGE_SIZE).convert("L")) < 128
                  for R in range(m.NUM_SHAPES)])
np.savez_compressed(os.path.join(HERE, "shape_masks_tri15.npz"), masks=masks, image_size=m.IMAGE_SIZE)
print(masks.shape, "pixels per shape:", masks.sum((1, 2)).tolist())
