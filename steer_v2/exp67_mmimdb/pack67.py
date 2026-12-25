"""Exp67: original posters (JPEG bytes, not resized), plots and genres of the official split.json, in two files.   python3 pack67.py"""
import collections, json, os      # noqa: E401
from concurrent.futures import ThreadPoolExecutor

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); S = os.path.join(R, "pareto_ssl", "mmimdb"); O = os.path.join(R, "icml_outputs", "exp67", "data"); os.makedirs(O, exist_ok=True)
G = ["drama", "comedy", "romance", "thriller", "crime", "action", "adventure", "horror", "documentary", "mystery", "sci-fi", "music", "fantasy", "family", "biography", "war", "history", "animation", "musical", "western", "sport", "short", "film-noir"]      # genres_ of the official dataset/mmimdb.py
C = sorted(G)                                                        # MultiLabelBinarizer orders the classes alphabetically
sp = json.load(open(os.path.join(S, "split.json"))); meta, off = dict(classes=C), [0]; other = collections.Counter()
read = lambda i: (open(os.path.join(S, "dataset", f"{i}.jpeg"), "rb").read(), json.load(open(os.path.join(S, "dataset", f"{i}.json"))))      # noqa: E731
with open(os.path.join(O, "posters.bin"), "wb") as f, ThreadPoolExecutor(16) as ex:
    for s in ("train", "dev", "test"):
        ids, plots, Y = sp[s], [], []
        for b, m in ex.map(read, ids):
            f.write(b); off.append(off[-1] + len(b)); g = [x.lower() for x in m["genres"]]; other.update(x for x in g if x not in C); plots.append(m["plot"]); Y.append([int(c in g) for c in C])
        meta[s] = dict(ids=ids, plots=plots, y=Y); n = np.array([len(p) for p in plots]); print(s, len(ids), "plots per film: 1 for", int((n == 1).sum()), ", 2 or more for", int((n > 1).sum()), ", none for", int((n == 0).sum()), "| positives", dict(zip(C, np.sum(Y, 0).tolist())), flush=True)
np.save(os.path.join(O, "offsets.npy"), np.array(off)); json.dump(meta, open(os.path.join(O, "meta.json"), "w")); print("overlap between splits", [len(set(sp[a]) & set(sp[b])) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))], "| labels ignored by the official code", other.most_common(12), "| GB", off[-1] / 2 ** 30)
