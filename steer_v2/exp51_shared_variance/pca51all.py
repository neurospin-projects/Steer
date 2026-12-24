"""Exp51 adaptive PCA on ALL FOUR heads, after linear or nonlinear removal (Exp51EXT B-linear strong, Exp51KERNEL, Exp51BAL). No training. Protocol: EXP51PCAX_protocol_*.md
Shared heads: the procedure of train51pca.py (its fold() and KEEP are imported): one common basis for r1 and r2 = eigenvectors of the mean of their two covariances on the 9,600 clean training images, each centred on its own modality;
k = smallest number of components keeping >= 99.5 % of the variance of r1 AND of r2; folded into the last linear layer, then L2 normalisation. No label is used. Encoders are copied unchanged.
Unique heads: same images, same 99.5 % rule, but one basis and one k for each head (u1 and u2 are never compared with each other, so they need no common space).
Two models are saved per source:  full = all 128 components (the same function as the source, in PCA coordinates: "before"),  adaptive = k components ("after").
Check: applied to B-linear strong, the shared heads must be those of the saved Exp51PCA model.      python3 steer_v2/exp51_shared_variance/pca51all.py"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from train51pca import fold, KEEP, E, load, DATA                   # noqa: E402

SRC = {"linear5": "exp51_full_linear5_s42", "kernel5": "exp51_kern_kernel5_s42", "gaussbal": "exp51_bal_gaussbal_s42", "combobal": "exp51_bal_combobal_s42", "contA": "exp51_cpt_control_s42", "contB": "exp51_cpt_compact_s42"}; REF = "exp51_pca_adaptive_s42"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sources", nargs="+", default=list(SRC)[:4], choices=list(SRC)); ap.add_argument("--workers", type=int, default=22); ap.add_argument("--tag", default=""); a = ap.parse_args(); from probe_encoders import Imgs
    dev, t0 = "cuda", time.time(); ck = lambda n: E.PHASES["exp29"].parent / "checkpoints" / n; E.set_seed(42); M = {}      # noqa: E731
    for c in a.sources:
        m, cfg = load(str(ck(SRC[c].replace("cpt_", f"cpt{a.tag}_"))), "final", dev); assert cfg["seed"] == 42; [v.eval() for v in m.values()]; M[c] = (m, cfg)
    m0 = M[a.sources[0]][0]
    for c, (m, _) in M.items():
        assert all(torch.equal(x, m0[k].state_dict()[n]) for k in ("enc_m1", "enc_m2") for n, x in m[k].state_dict().items()), f"encoders of {c} differ"
    recs = E.T.ExpandedTrain(DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")).records; assert len(recs) == 9600
    val = json.load(open(os.path.join(DATA, "metadata.json")))[E.N_TRAIN:E.N_TRAIN + 200]; enc = lambda rec, k: torch.cat([m0[f"enc_m{k}"](x.to(dev)) for x in DataLoader(Imgs(DATA, rec, f"M{k}_path"), batch_size=250, num_workers=a.workers)])      # noqa: E731
    Hc, Hv = {k: enc(recs, k) for k in (1, 2)}, {k: enc(val, k) for k in (1, 2)}; print(f"same encoders in all models; outputs ready {time.time() - t0:.0f} s", flush=True)
    for c, (m, cfg) in M.items():
        U = {}; R = {k: m[f"proj_r{k}"](Hc[k]).double() for k in (1, 2)}; S = {k: torch.cov(R[k].T, correction=0) for k in (1, 2)}; ev, Q = torch.linalg.eigh((S[1] + S[2]) / 2); ev, Q = ev.flip(0), Q.flip(1)
        kept = {k: torch.cumsum((Q.T @ S[k] @ Q).diagonal(), 0) / S[k].trace() for k in (1, 2)}; need = lambda t: 1 + int((torch.minimum(kept[1], kept[2]) < t).sum()); k_ = need(KEEP)      # noqa: E731
        pca = dict(rule=f"smallest k with >= {KEEP} of the variance in each head", k=k_, retained={f"r{k}": float(kept[k][k_ - 1]) for k in (1, 2)}, k_at={str(t): need(t) for t in (.9, .95, .99, .995, .999, .9999)}, eigenvalues=ev.tolist(), curve={f"r{k}": kept[k].tolist() for k in (1, 2)})
        for k in (1, 2):                                             # unique heads: own basis, own k
            Su = torch.cov(m[f"proj_u{k}"](Hc[k]).double().T, correction=0); eu, Qu = torch.linalg.eigh(Su); eu, Qu = eu.flip(0), Qu.flip(1); cu = torch.cumsum(eu, 0) / eu.sum(); n_ = lambda t: 1 + int((cu < t).sum()); U[k] = (Qu, n_(KEEP))      # noqa: E731
            pca[f"u{k}"] = dict(k=n_(KEEP), retained=float(cu[n_(KEEP) - 1]), k_at={str(t): n_(t) for t in (.9, .95, .99, .995, .999, .9999)}, eigenvalues=eu.tolist(), curve=cu.tolist()); print(f"{c}: u{k} k = {n_(KEEP)}, retained {100 * pca[f'u{k}']['retained']:.2f} %, k at other thresholds {pca[f'u{k}']['k_at']}", flush=True)
        print(f"{c}: k = {k_}, retained r1 {100 * pca['retained']['r1']:.2f} % r2 {100 * pca['retained']['r2']:.2f} %, k at other thresholds {pca['k_at']}", flush=True)
        for what, d in (("full", 128), ("adaptive", k_)):
            o = {f"r{k}": fold(m[f"proj_r{k}"], Q[:, :d]) for k in (1, 2)}; B = {f"r{k}": Q[:, :d] for k in (1, 2)} | {f"u{k}": U[k][0][:, :128 if what == "full" else U[k][1]] for k in (1, 2)}; o |= {f"u{k}": fold(m[f"proj_u{k}"], B[f"u{k}"]) for k in (1, 2)}
            e = max(float((o[h](Hv[int(h[1])]).double() - F.normalize(m[f"proj_{h}"](Hv[int(h[1])]).double() @ B[h], dim=1)).abs().max()) for h in o); assert e < 1e-5, f"folding error {e}"
            if c == "linear5":                                       # reference: shared heads compared with the saved model of Exp51PCA
                if what == "adaptive":
                    r, rc = load(str(ck(REF)), "final", dev); g = max(float((((x := o[f"r{k}"](Hv[k])) @ x.T) - ((y := r[f"proj_r{k}"](Hv[k])) @ y.T)).abs().max()) for k in (1, 2))      # Gram matrices: free of the sign of the eigenvectors
                    assert rc["pca"]["k"] == k_ and g < 1e-3 and abs(rc["pca"]["retained"]["r1"] - pca["retained"]["r1"]) < 1e-5, f"does not reproduce Exp51PCA: k {k_}, {rc['pca']['k']}, difference {g}"; print(f"REPRODUCES Exp51PCA: k = {k_}, largest cosine difference {g:.1e}", flush=True)
            p = ck(f"exp51_pca4{a.tag}_{c}_{what}_s42"); p.mkdir(parents=True, exist_ok=True)
            for n, v in m.items():
                torch.save((o[n[5:]] if n[:5] == "proj_" else v).state_dict(), p / f"{n}.pth")
            json.dump({k: v for k, v in cfg.items() if k not in ("val", "groups")} | dict(name=p.name, start=SRC[c], configuration=what, source_configuration=c, head_dims={f"proj_{h}": b.shape[1] for h, b in B.items()}, removal="none (projection only)", removal_weight=0, stage="adaptive PCA on the four heads", steps_done=0, folding_error=e, pca=pca, command=" ".join(sys.argv)), open(p / "config.json", "w"), indent=1); (p / "DONE").touch()
    print("DONE", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
