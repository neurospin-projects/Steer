"""Adaptive PCA (99.5 %) after training for the real-data models of steer_exp50: the rule of pca50c.py (no label, fitted on clean TRAINING pairs, one basis per head for all preferences, r1 and r2 share one basis).
The evaluators expect heads of 64 outputs, so the removed components are stored as exact zeros.   Saves <run>_pcafull (all 64 components: "before") and <run>_pca ("after").     python3 pca50mbc.py --dataset humor --config C"""
import argparse
import json
import os
import shutil
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp51_shared_variance")]
import train50mbc as M                                             # noqa: E402
from train51pca import fold, KEEP                                  # noqa: E402
from eval50 import PTS, OWN                                        # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--config", required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--tag", default=""); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args(); dev = "cuda"
d = M.E.PHASES["exp29"].parent / "steer_exp50mb" / "checkpoints" / a.dataset / f"steer_exp50mb{a.tag}_{a.config}_seed{a.seed}"; m, models = M.make(a.dataset, a.seed, dev); FILE = {"r1": "proj_v_r", "r2": "proj_t_r", "u1": "proj_v_u", "u2": "proj_t_u"}
for k, f in (("enc_m1", "enc_v"), ("enc_m2", "enc_t"), *((f"proj_{h}", f) for h, f in FILE.items())):
    m[k].load_state_dict(torch.load(d / f"{f}.pth", map_location=dev)); m[k].eval()
base = M.MB._ssl_loader(a.dataset, 128, num_workers=a.workers); clean = M.clean_batches(base, a.workers); S, n, Hc = {h: 0 for h in OWN}, {h: 0 for h in OWN}, {}
with torch.no_grad():
    for p, lam in PTS.items():
        for k in (1, 2):
            H = torch.cat([M.encode(m, k, xs[k - 1].to(dev), lam) for xs in clean]); Hc[k] = H[:200] if p == "C" else Hc.get(k)
            for h in (f"r{k}", f"u{k}"):
                if lam[("R", "U1", "U2").index(OWN[h])] > 0:
                    S[h] = S[h] + torch.cov(m[f"proj_{h}"](H).double().T, correction=0); n[h] += 1
    S = {h: s / n[h] for h, s in S.items()}; pca, B = {}, {}; D = 64
    for hs in (("r1", "r2"), ("u1",), ("u2",)):
        Q = torch.linalg.eigh(sum(S[h] for h in hs) / len(hs))[1].flip(1); cu = {h: torch.cumsum((Q.T @ S[h] @ Q).diagonal(), 0) / S[h].trace() for h in hs}; low = torch.stack(list(cu.values())).amin(0); k_ = lambda t: min(D, 1 + int((low < t).sum()))      # noqa: E731
        for h in hs:
            B[h] = Q; pca[h] = dict(k=k_(KEEP), retained=float(cu[h][k_(KEEP) - 1]), k_at={str(t): k_(t) for t in (.9, .95, .99, .995, .999)}, preferences=n[h])
    for end in ("_pcafull", "_pca"):
        out = d.parent / (d.name + end); out.mkdir(exist_ok=True); err = 0
        for f in ("enc_v.pth", "enc_t.pth", "club_v.pth", "club_t.pth"):
            shutil.copy(d / f, out / f)
        for h, f in FILE.items():
            b = B[h].clone(); b[:, D if end == "_pcafull" else pca[h]["k"]:] = 0; o = fold(m[f"proj_{h}"], b); x = Hc[int(h[1])]; err = max(err, float((o(x).double() - F.normalize(m[f"proj_{h}"](x).double() @ b, dim=1)).abs().max())); torch.save(o.state_dict(), out / f"{f}.pth")
        assert err < 1e-5, f"folding error {err}"
        meta = json.load(open(d / "train_meta.json")); meta["pca"] = pca | {"of": d.name, "folding_error": err}; json.dump(meta, open(out / "train_meta.json", "w"), indent=1); (out / "DONE").touch()
print(a.dataset, a.config, {h: (v["k"], round(100 * v["retained"], 2)) for h, v in pca.items()})
