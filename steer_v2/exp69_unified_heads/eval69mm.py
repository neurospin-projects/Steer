"""Exp69, MM-IMDb: what Exp67 and Exp68B lack.   python3 eval69mm.py --model 54E@42 --root <exp67 output> --out <dir>
  heads25   four heads (or fused / enc for the baselines, already stored) at 25 % for the models without steering
  fixed     classifier fitted at the centroid, applied at the 16 preferences, heads and enc, 10 and 100 %: AP per genre
  released  CoMM's released multilabel probe on the four heads at the 16 preferences (macro and weighted F1), as track A of eval67.py"""
import argparse, json, os, sys, time      # noqa: E401

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); sys.argv = ["eval67.py", "--model", a.model, "--root", a.root, "--track", "none"]; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp67_mmimdb")); t0 = time.time()
import eval67 as E                                                  # noqa: E402
import torch                                                        # noqa: E402

P, S = E.P, E.M.SPLITS; os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, a.model + ".npz"); HD = E.REPS["heads"]; Y, NT = E.Y, len(E.D.len["train"]); ix = torch.arange(len(E.C), device=E.dev); X = {}; rel, per = {}, {}
for p, Z in E.features():
    X[p] = {r: {s: P.join([Z[s][k] for k in b]) for s in S} for r, b in (("heads", HD), ("enc", ("h1", "h2")))}
    f, g = E.released({s: torch.cat([torch.nn.functional.normalize(Z[s][k], dim=1) for k in HD], 1).float().cpu().numpy() for s in S}, E.a.jobs); rel[p] = f; per[p] = g["test"]; print(a.model, p, {k: round(v, 2) for k, v in f.items()}, f"{time.time() - t0:.0f} s", flush=True)
CE = len(E.PREFS) - 1; rows, o = [], {}
for r in ("heads", "enc"):
    for fr, ks in ((.10, P.BUDGETS[.10]), (1., (0,))) + (((.25, P.BUDGETS[.25]),) if len(X) == 1 else ()):
        for k in ks:
            i = torch.as_tensor(P.subset(NT, fr, k), device=E.dev); A = X[CE][r]; Q = P.fit(A["train"][i], Y["train"][:, i], {f"{s}|{p}": X[p][r][s] for p in X for s in ("valid", "test")}, cv=None if fr == 1 else k); ys, ss = (Y["valid"], Q[f"valid|{CE}"]) if fr == 1 else (Y["train"][:, i], Q["cv"]); q = P.ap(ys[:, None], ss); c = q.argmax(1)
            for p in X:
                rows.append((p, r, fr, k)); [o.setdefault(n, []).append(z.cpu().numpy()) for n, z in dict(valid_ap=100 * P.ap(Y["valid"], Q[f"valid|{p}"][ix, c]), test_ap=100 * P.ap(Y["test"], Q[f"test|{p}"][ix, c]), sel_ap=100 * q[ix, c], test_auc=100 * P.auroc(Y["test"], Q[f"test|{p}"][ix, c])).items()]
np.savez_compressed(fp, prefs=np.array(E.PREFS), classes=E.C, row_pref=[q[0] for q in rows], row_rep=[q[1] for q in rows], row_frac=[q[2] for q in rows], row_subset=[q[3] for q in rows], released=json.dumps(rel), released_per_genre=np.array([per[p] for p in sorted(per)]), **{k: np.stack(v) for k, v in o.items()}); print("DONE", a.model, f"{time.time() - t0:.0f} s", flush=True)
