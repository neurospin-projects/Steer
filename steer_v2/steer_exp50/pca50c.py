"""Adaptive PCA (99.5 %) after training, for a preference-conditioned model. No label is used, encoders are unchanged, and each head keeps ONE projection for all preferences.
Covariance of a head = mean of its covariances (each centred) over the evaluation preferences where the weight of its objective is not zero, on the 9,600 clean training images. As in Exp51: one common basis for r1 and r2, own basis for u1 and for u2;
k = smallest number keeping >= 99.5 % (of r1 AND of r2 for the shared heads).   Saves <run>_pcafull (128 components, the same function: "before") and <run>_pca (k components: "after").      python3 pca50c.py --run <name>
Also writes <run>/reference.json: how well the conditioning variable finds images of the same shape (label used for this number only), for k-means groups (B) and continuous neighbourhoods (C, D), on the same final heads."""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp51_shared_variance")]
from train51pca import fold, KEEP, load                            # noqa: E402
import train50c as X                                               # noqa: E402
from eval50 import PTS, OWN                                        # noqa: E402
from train50 import recover                                        # noqa: E402
import conditional as Q_                                           # noqa: E402
from probe_encoders import Imgs                                    # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--workers", type=int, default=16); a = ap.parse_args(); dev = "cuda"; root = X.E.PHASES["exp29"].parent / "checkpoints"
with torch.no_grad():
    m, cfg = load(str(root / a.run), "final", dev); recs = X.T.ExpandedTrain(X.DATA, str(X.E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")).records; assert len(recs) == 9600
    I = {k: torch.cat([x.half() for x in DataLoader(Imgs(X.DATA, recs, f"M{k}_path"), batch_size=300, num_workers=a.workers)]).to(dev) for k in (1, 2)}; S, n = {h: 0 for h in OWN}, {h: 0 for h in OWN}; Hc, rc = {}, {}
    for p, lam in PTS.items():
        for k in (1, 2):
            H = torch.cat([X.encode(m, k, I[k][i:i + 600].float(), lam) for i in range(0, 9600, 600)]); Hc[k] = H[:200] if p == "C" else Hc.get(k)
            if p == "C":
                rc[k] = m[f"proj_r{k}"](H)
            for h in (f"r{k}", f"u{k}"):
                if lam[("R", "U1", "U2").index(OWN[h])] > 0:
                    S[h] = S[h] + torch.cov(m[f"proj_{h}"](H).double().T, correction=0); n[h] += 1
    S = {h: s / n[h] for h, s in S.items()}; B, pca = {}, {}
    for hs in (("r1", "r2"), ("u1",), ("u2",)):
        ev, Q = torch.linalg.eigh(sum(S[h] for h in hs) / len(hs)); Q = Q.flip(1); cu = {h: torch.cumsum((Q.T @ S[h] @ Q).diagonal(), 0) / S[h].trace() for h in hs}; low = torch.stack(list(cu.values())).amin(0); k_ = lambda t: min(128, 1 + int((low < t).sum()))      # noqa: E731
        for h in hs:
            B[h] = Q; pca[h] = dict(k=k_(KEEP), retained=float(cu[h][k_(KEEP) - 1]), k_at={str(t): k_(t) for t in (.9, .95, .99, .995, .999)}, preferences=n[h])
    for end, d in (("_pcafull", {h: 128 for h in B}), ("_pca", {h: pca[h]["k"] for h in B})):
        o = {h: fold(m[f"proj_{h}"], B[h][:, :d[h]]) for h in B}; e = max(float((o[h](Hc[int(h[1])]).double() - F.normalize(m[f"proj_{h}"](Hc[int(h[1])]).double() @ B[h][:, :d[h]], dim=1)).abs().max()) for h in B); assert e < 1e-5, f"folding error {e}"
        p = root / (a.run + end); p.mkdir(parents=True, exist_ok=True)
        for q, v in m.items():
            torch.save((o[q[5:]] if q[:5] == "proj_" else v).state_dict(), p / f"{q}.pth")
        json.dump(cfg | dict(name=p.name, start=a.run, head_dims={f"proj_{h}": d[h] for h in d}, pca=pca, folding_error=e), open(p / "config.json", "w"), indent=1); (p / "DONE").touch()
with torch.no_grad():
    y = torch.as_tensor([q["R"] for q in recs], device=dev); g, info = recover(rc[1], rc[2]); order = torch.randperm(9600, generator=torch.Generator().manual_seed(0)).to(dev); ref = {}
    for k in (1, 2):                                                 # condition for the heads of modality k = r of the other one; batches of 128 images, as in training
        c, gk = rc[3 - k], torch.as_tensor(g[k], device=dev); hard, soft = [], []
        for b in order[:9600 // 128 * 128].view(-1, 128):
            j = torch.arange(128, device=dev); same = (y[b][:, None] == y[b][None]).double(); w = ((gk[b][:, None] == gk[b][None]) & (j[:, None] != j[None])).double(); ok = w.sum(1) > 0; hard.append((w * same).sum(1)[ok] / w.sum(1)[ok]); soft.append((Q_.neighbours(c[b], j) * same).sum(1))
        ref[f"M{k}"] = dict(same_shape_weight_groups=float(torch.cat(hard).mean()), same_shape_weight_continuous=float(torch.cat(soft).mean()), groups=info[f"K_for_{k}"])
json.dump(ref, open(root / a.run / "reference.json", "w"), indent=1); print("weight on images of the same shape:", ref)
print(a.run, {h: (v["k"], round(100 * v["retained"], 2)) for h, v in pca.items()})
