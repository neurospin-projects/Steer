"""Exp55: extract the frozen representations of one model once, at every preference (15-point grid + exact centroid). Clean images, no augmentation, eval mode, no gradient.
Writes <out>/features/<model>/<preference>__<block>.npy (all splits stacked: train 2,400 | val 200 | test 200 | held-out 3,000), <out>/labels.npz, <out>/tasks.json, and an audit record.
    python3 steer_v2/exp55_downstream/extract55.py --name A1 --ck <folder with weights> --family steer [--check]"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "steer_exp50"), os.path.join(HERE, "..", "exp47b_bottleneck"), os.path.join(HERE, "..", "exp30_synthetic_comparison")]
import eval47b as W                                               # noqa: E402

C = (1 / 3, 1 / 3, 1 / 3); GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(4, -1, -1) for j in range(4 - i, -1, -1)]
NAMED = {(1., 0., 0.): "R", (0., 1., 0.): "U1", (0., 0., 1.): "U2"}
PREFS = {"C": C} | {NAMED.get(g, "g" + "_".join(f"{v:g}" for v in g)): g for g in GRID}
SPLITS = ("train", "val", "test", "heldout")
TASKS = {"shape": dict(kind="multiclass", metric="accuracy", intended="R"), "deformation": dict(kind="multiclass", metric="accuracy", intended="U1"), "texture": dict(kind="multiclass", metric="accuracy", intended="U2")}


def digest(mods):
    h = hashlib.sha256()
    for k in sorted(mods):
        for n, t in sorted(mods[k].state_dict().items()):
            h.update(f"{k}.{n}".encode()); h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def rows():
    recs = json.load(open(os.path.join(W.DATA, "metadata.json"))); n, v = W.N_TRAIN, W.N_TEST
    return {"train": recs[:n], "val": recs[n:n + v], "test": recs[n + v:n + 2 * v], "heldout": json.load(open(os.path.join(W.DATA, "metadata_heldout.json")))}


@torch.no_grad()
def steer_blocks(m, plain, x1, x2, lam, dev):
    if not plain:
        return W.M42.feats(m, (x1, x2), lam, dev)
    o = {}
    for i in range(0, len(x1), 500):
        h1, h2 = m["enc_m1"](x1[i:i + 500].to(dev)), m["enc_m2"](x2[i:i + 500].to(dev))
        for k, z in dict(h1=h1, h2=h2, r1=m["proj_r1"](h1), u1=m["proj_u1"](h1), r2=m["proj_r2"](h2), u2=m["proj_u2"](h2)).items():
            o.setdefault(k, []).append(z)
    return {k: torch.cat(v) for k, v in o.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--ck", required=True); ap.add_argument("--family", default="steer", help="steer | simclr_both | clip | gmc | comm | factorcl_heads"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    dev, t0 = "cuda", time.time(); torch.set_num_threads(4); fd = os.path.join(a.out, "features", a.name); os.makedirs(fd, exist_ok=True); sp = rows()
    lab = {f"{t}|{s}": np.array([r[f] for r in rr]) for t, f in zip(TASKS, ("R", "U1", "U2")) for s, rr in sp.items()}; np.savez(os.path.join(a.out, "labels.npz"), **lab); json.dump(TASKS, open(os.path.join(a.out, "tasks.json"), "w"), indent=1)
    flat = [r for s in SPLITS for r in sp[s]]; I = [torch.cat(list(torch.utils.data.DataLoader(W.Imgs(W.DATA, flat, f"M{k}_path"), batch_size=250, num_workers=a.workers))) for k in (1, 2)]
    if a.family == "steer":
        m, cfg = W.load(a.ck, "final", dev); plain = cfg["arm"] == "off"; before = digest(m); assert not any(q.training for q in m.values()); prefs = {"C": C} if plain else PREFS
        Z = {p: steer_blocks(m, plain, *I, lam, dev) for p, lam in prefs.items()}
    else:
        import eval_fixed_methods as EF
        import pathlib
        EF.PHASES = {"exp30": pathlib.Path(a.ck).parent.parent}; m, cfg, plain = EF.load_method(a.family, a.seed, dev), {}, True; before = digest(m)
        R = EF.represent(a.family, m, {"all": tuple(I)}, dev)["all"]; Z = {"C": {k: torch.as_tensor(z) for k, z in R.items()}}
    assert digest(m) == before, "a pretrained weight changed"
    norms = {}
    for p, d in Z.items():
        for b, z in d.items():
            z = z.float().cpu().numpy(); assert np.isfinite(z).all(); np.save(os.path.join(fd, f"{p}__{b}.npy"), z); q = np.linalg.norm(z, axis=1)
            norms[f"{p}|{b}"] = [z.shape[1], float(q.min()), float(q.max())]
    split = np.cumsum([0] + [len(sp[s]) for s in SPLITS]).tolist(); trained = {k: cfg.get(k) for k in ("name", "configuration", "arm", "seed", "latent_dim", "proj_dim", "updates", "epochs", "routing", "lora_lr_mult", "lora_rank", "placement")}
    json.dump(dict(name=a.name, family=a.family, seed=a.seed, conditional=not plain, preferences={p: PREFS[p] for p in Z}, split_edges=split, splits=SPLITS, blocks=sorted(Z["C"]), dims_and_norm_range=norms, weights_sha256=before, weights_unchanged=True, training=trained), open(os.path.join(fd, "audit.json"), "w"), indent=1)
    print(f"{a.name}: {len(Z)} preferences, blocks { {b: norms[f'C|{b}'] for b in Z['C']} }, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
