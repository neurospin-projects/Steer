"""Exp75, MM-IMDb: E = encoders, H = trained heads, EH = both, for every model, with the average-precision probe (ranks kept for the intervals) and CoMM's released multilabel probe. Same blocks and normalisation for all models.
    python3 mm75.py --model 54E@42 --root <exp67 output> --out <dir>"""
import argparse, glob, os, sys, time      # noqa: E401

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); sys.argv = ["eval67.py", "--model", a.model, "--root", a.root, "--track", "none"]; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp67_mmimdb")); t0 = time.time()
import eval67 as E                                                  # noqa: E402
import torch                                                        # noqa: E402

P, S = E.P, E.M.SPLITS; os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, a.model + ".npz"); Y, NT = E.Y, len(E.D.len["train"]); ix = torch.arange(len(E.C), device=E.dev); n, sd = a.model.split("@"); nz = torch.nn.functional.normalize; lin = lambda w, k, z: z @ w[k + ".weight"].T + w[k + ".bias"]      # noqa: E731
if os.path.exists(fp):
    sys.exit(0)
ENC, HD = {"comm": (("fused",), ("p",)), "factorcl": (("h1", "h2"), ("cat",)), "SimCLR": (("h1", "h2"), ("u1", "u2"))}.get(n, (("h1", "h2"), ("r1", "u1", "r2", "u2")))


def heads(Z):
    if n == "comm":
        w = torch.load(os.path.join(a.root, "comm", f"comm_s{sd}", "head.pth"), map_location=E.dev, weights_only=True); bn = lambda k, z: (z - w[k + ".running_mean"]) / (w[k + ".running_var"] + 1e-5).sqrt() * w[k + ".weight"] + w[k + ".bias"]; [z.update(p=lin(w, "layer3", torch.relu(bn("bn2", lin(w, "layer2", torch.relu(bn("bn1", lin(w, "layer1", z["fused"])))))))) for z in Z.values()]      # noqa: E731
    if n == "factorcl":                                              # the five projections per modality that the released code evaluates
        w = torch.load(sorted(glob.glob(os.path.join(a.root, "factorcl", f"factorcl_s{sd}", "net_ep*.pth")))[-1], map_location=E.dev, weights_only=True); f = lambda k, z: lin(w, k + ".2", torch.relu(lin(w, k + ".0", z)))      # noqa: E731
        for z in Z.values():
            z["cat"] = torch.cat([f(f"linears_{q}.{i}", z[f"h{i + 1}"]) for i in (0, 1) for q in ("infonce_x1x2", "club_x1x2_cond", "infonce_x1x2_cond", "club_x1x2")] + [f(f"linears_infonce_x{i + 1}y", z[f"h{i + 1}"]) for i in (0, 1)], 1)
    return Z


if n == "factorcl":
    sys.path.insert(0, H); import safepool; E.pool = safepool.pool(E.FIT)      # noqa: E402,E702
rows, sel, tst, rank, rel = [], [], [], [], {k: [] for k in ("test", "valid", "pred", "pref", "rep", "weighted", "macro")}
for p, Z in E.features():
    with torch.no_grad():
        Z = heads(Z)
    for r, bl in dict(E=ENC, H=HD, EH=ENC + HD).items():
        X = {s: P.join([Z[s][k] for k in bl]) for s in S}
        for fr, ks in ((.05, P.BUDGETS[.05]), (.10, P.BUDGETS[.10]), (1., (0,))):
            for k in ks:
                i = torch.as_tensor(P.subset(NT, fr, k), device=E.dev); Q = P.fit(X["train"][i], Y["train"][:, i], {s: X[s] for s in ("valid", "test")}, cv=None if fr == 1 else k); ys, ss = (Y["valid"], Q["valid"]) if fr == 1 else (Y["train"][:, i], Q["cv"]); q = P.ap(ys[:, None], ss); c = q.argmax(1); t = Q["test"][ix, c]; rows.append((p, r, fr, k, X["train"].shape[1])); sel.append((100 * q[ix, c]).cpu().numpy()); tst.append((100 * P.ap(Y["test"], t)).cpu().numpy()); rank.append(t.argsort(-1).argsort(-1).cpu().numpy().astype(np.uint16))
        f, g = E.released({s: torch.cat([nz(Z[s][k], dim=1) for k in bl], 1).float().cpu().numpy() for s in S}, E.a.jobs); [rel[k].append(g[k]) for k in ("test", "valid", "pred")]; rel["pref"].append(p); rel["rep"].append(r); rel["weighted"].append(f["weighted_f1"]); rel["macro"].append(f["macro_f1"]); print(a.model, p, r, X["train"].shape[1], f"{time.time() - t0:.0f} s", flush=True)
np.savez_compressed(fp + ".tmp.npz", prefs=np.array(E.PREFS), classes=E.C, y=np.packbits(E.D.Y["test"].T.astype(bool), axis=1), n=len(E.D.Y["test"]), support_valid=E.D.Y["valid"].sum(0), row_pref=[q[0] for q in rows], row_rep=[q[1] for q in rows], row_frac=[q[2] for q in rows], row_subset=[q[3] for q in rows], row_dim=[q[4] for q in rows], sel_ap=np.stack(sel), test_ap=np.stack(tst), rank=np.stack(rank), **{f"released_{k}": np.array(v) for k, v in rel.items()}); os.replace(fp + ".tmp.npz", fp); print("DONE", a.model, len(rows), f"{time.time() - t0:.0f} s", flush=True)
