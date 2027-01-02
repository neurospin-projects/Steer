"""Exp96: Vision & Touch, the 3,000 released h5 files read once into plain arrays, nothing down-sampled, files in the sorted order of the released loader.
    python3 cache96.py <folder with the h5 files> <out>      -> image.npy uint8 (N,50,128,128,3), force.npy float32 (N,50,50,6), proprio.npy float32 (N,50,8), contact.npy uint8 (N,50), flow.npy float32 (N,50),
                                                                vel.npy float32 (N,50,3), steps.npy (N, 50 or 49), files.json (name, trajectory, chunk), released_split.npy (1 = test file of the released loader)"""
import json, os, re, sys      # noqa: E401
from multiprocessing import Pool

import h5py
import numpy as np

R, O = sys.argv[1:3]; F = sorted(f for f in os.listdir(R) if f.endswith(".h5")); N = len(F); SH = dict(image=((50, 128, 128, 3), np.uint8), force=((50, 50, 6), np.float32), proprio=((50, 8), np.float32), contact=((50,), np.uint8), flow=((50,), np.float32), vel=((50, 3), np.float32), steps=((), np.uint8))


def one(i):
    with h5py.File(os.path.join(R, F[i]), "r") as z:
        im = z["image"][:]; fl = z["optical_flow"][:]
        if im.shape[1] == 3: im = im.transpose(0, 3, 2, 1)                        # noqa: E701  the released loader transposes (2, 1, 0)
        v = dict(steps=np.array(len(im), np.uint8), image=im, force=z["ee_forces_continuous"][:], proprio=z["proprio"][:, :8], contact=z["contact"][:].reshape(len(im), -1).sum(1) > 0, flow=np.abs(fl).reshape(len(fl), -1).mean(1), vel=z["ee_vel"][:])
    for k, a in v.items(): m = np.load(os.path.join(O, k + ".npy"), mmap_mode="r+"); m[i] = a if a.ndim == 0 or len(a) == 50 else np.concatenate([a, a[-1:]])      # noqa: E701,E702      15 files have 49 steps: last step repeated, never used
    return i


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True)
    for k, (s, t) in SH.items(): np.lib.format.open_memmap(os.path.join(O, k + ".npy"), mode="w+", dtype=t, shape=(N, *s)).flush()      # noqa: E701
    m = [re.match(r"(\d+_\d+(?:_?trpo)?)_triangle_\d+_journal_(\d+)_(\d+)_1000\.h5", f) for f in F]; tr = [f"{x[1]}_{x[2]}" for x in m]; names = sorted(set(tr)); idx = np.arange(N); np.random.default_rng(42).shuffle(idx); s = np.zeros(N, np.uint8); s[idx[N - int(.2 * N):]] = 1
    json.dump(dict(files=F, traj=[names.index(t) for t in tr], chunk=[int(x[3]) for x in m], names=names), open(os.path.join(O, "files.json"), "w")); np.save(os.path.join(O, "released_split.npy"), s)
    with Pool(20) as p:
        for j, i in enumerate(p.imap_unordered(one, range(N), chunksize=8)):
            if j % 500 == 0: print(j, flush=True)                              # noqa: E701
    print("done", N, "files", len(names), "trajectories")
