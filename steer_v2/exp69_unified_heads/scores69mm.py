"""Exp69, second protocol, MM-IMDb: the same probes as before, now keeping what the intervals need.   python3 scores69mm.py --model 54E@42 --root <exp67 output> --out <dir>
  rank      rank of every test film for every genre (average precision depends only on it), 5 and 10 % (3 subsets) and all labels, 16 preferences
  released  predictions of CoMM's released multilabel probe on the four heads, with per-genre validation and test F1 (the baselines have them in exp67/eval/A)"""
import argparse, os, sys, time      # noqa: E401

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); sys.argv = ["eval67.py", "--model", a.model, "--root", a.root, "--track", "none"]; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp67_mmimdb")); t0 = time.time()
import eval67 as E                                                  # noqa: E402
import torch                                                        # noqa: E402

P, S = E.P, E.M.SPLITS; os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, a.model + ".npz"); Y, NT = E.Y, len(E.D.len["train"]); ix = torch.arange(len(E.C), device=E.dev); n = a.model.split("@")[0]; HD = E.REPS.get("heads"); use = dict(comm=("fused",), factorcl=("enc",), raw=("both", "both_clip"), shared=("enc",), P=("heads", "enc"), SimCLR=("enc", "heads")).get(n, ("heads",)); rows, sel, tst, rank, rel = [], [], [], [], {k: [] for k in ("test", "valid", "pred", "pref")}
for p, Z in E.features():
    for r in use:
        X = {s: P.join([Z[s][k] for k in E.REPS[r]]) for s in S}
        for fr, ks in ((.05, P.BUDGETS[.05]), (.10, P.BUDGETS[.10]), (1., (0,))):
            for k in ks:
                i = torch.as_tensor(P.subset(NT, fr, k), device=E.dev); Q = P.fit(X["train"][i], Y["train"][:, i], {s: X[s] for s in ("valid", "test")}, cv=None if fr == 1 else k); ys, ss = (Y["valid"], Q["valid"]) if fr == 1 else (Y["train"][:, i], Q["cv"]); q = P.ap(ys[:, None], ss); c = q.argmax(1); t = Q["test"][ix, c]; rows.append((p, r, fr, k)); sel.append((100 * q[ix, c]).cpu().numpy()); tst.append((100 * P.ap(Y["test"], t)).cpu().numpy()); rank.append(t.argsort(-1).argsort(-1).cpu().numpy().astype(np.uint16))
    if n in ("54E", "A1", "P"):
        f, g = E.released({s: torch.cat([torch.nn.functional.normalize(Z[s][k], dim=1) for k in HD], 1).float().cpu().numpy() for s in S}, E.a.jobs); [rel[k].append(g[k]) for k in ("test", "valid", "pred")]; rel["pref"].append(p)
    print(a.model, p, f"{time.time() - t0:.0f} s", flush=True)
np.savez_compressed(fp + ".tmp.npz", prefs=np.array(E.PREFS), classes=E.C, y=np.packbits(E.D.Y["test"].T.astype(bool), axis=1), n=len(E.D.Y["test"]), support_valid=E.D.Y["valid"].sum(0), row_pref=[q[0] for q in rows], row_rep=[q[1] for q in rows], row_frac=[q[2] for q in rows], row_subset=[q[3] for q in rows], sel_ap=np.stack(sel), test_ap=np.stack(tst), rank=np.stack(rank), **{f"released_{k}": np.array(v) for k, v in rel.items()}); os.replace(fp + ".tmp.npz", fp); print("DONE", a.model, len(rows), f"{time.time() - t0:.0f} s", flush=True)
