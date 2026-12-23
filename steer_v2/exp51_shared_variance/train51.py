"""Exp51 (B-linear): remove unique information from the shared heads with a within-group variance penalty. Start: Exp48 F. Protocol: EXP51_protocol_*.md
trainable  proj_r1, proj_r2 only (encoders and unique heads frozen, checked for zero change)
groups     k-means of the Exp48 diagnostics (K chosen by the silhouette, no labels) on the 9,600 training pairs at the START: groups for r1 come from r2, groups for r2 from r1; fixed
loss       InfoNCE(r1, r2) + alpha * [W(r1) / (V(r1) + eps) + W(r2) / (V(r2) + eps)],  W = mean ||r - its group mean||^2, V = mean ||r - mean||^2, on the L2-normalised head outputs of the batch
batches    group-balanced (8 per r2 group + random fill, 128), identical in both arms.   No factor label is read here.
    python3 steer_v2/exp51_shared_variance/train51.py --arm control | linear
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp48_conditional")]
import train48 as E                                                # noqa: E402
from common import load, DATA                                      # noqa: E402

HEADS, EPS = ("proj_r1", "proj_r2"), 1e-6


def variances(r, g):
    """within-group, between-group and total variance; groups with one member in the batch are left out of all three (W + B = V)."""
    u, ix, n = torch.unique(g, return_inverse=True, return_counts=True); k = n[ix] >= 2; r, ix = r[k], ix[k]
    s = torch.zeros(len(u), r.shape[1], device=r.device, dtype=r.dtype).index_add(0, ix, r); mu = s / n.clamp(min=1)[:, None]; c = r.mean(0)
    return ((r - mu[ix]) ** 2).sum(1).mean(), ((mu[ix] - c) ** 2).sum(1).mean(), ((r - c) ** 2).sum(1).mean(), int(n.min())


class Balanced(torch.utils.data.Sampler):
    def __init__(self, g, steps, batch, seed):
        self.g, self.steps, self.b, self.seed = g, steps, batch, seed

    def __len__(self): return self.steps

    def __iter__(self):
        rg = np.random.default_rng(self.seed); I = [np.where(self.g == c)[0] for c in np.unique(self.g)]; per = self.b // len(I)
        for _ in range(self.steps):
            b = np.concatenate([rg.choice(i, per, replace=False) for i in I]); rest = rg.choice(np.setdiff1d(np.arange(len(self.g)), b), self.b - len(b), replace=False); yield rg.permutation(np.concatenate([b, rest])).tolist()


class WithIndex(torch.utils.data.Dataset):
    def __init__(self, d): self.d = d
    def __len__(self): return len(self.d)
    def __getitem__(self, i): v = self.d[i]; return v[0][0], v[1][0], i


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=["control", "linear"], required=True); ap.add_argument("--start", default="exp48_red128_condmine_s42"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--snap", default="300"); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=20); ap.add_argument("--workers", type=int, default=11); ap.add_argument("--tag", default=""); a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    from diag48 import groups
    from evalfast import lin_cka
    from probe_encoders import Imgs
    dev, t0 = "cuda", time.time(); root = E.PHASES["exp29"].parent; name = f"exp51{a.tag}_{a.arm}_s{a.seed}"; ck = root / "checkpoints" / name; out = root / "exp51_shared_variance"
    if (ck / "DONE").exists():
        print("already trained", name); return
    E.set_seed(a.seed); m, cfg = load(str(root / "checkpoints" / a.start), "final", dev); assert cfg["arch"] == "red128" and cfg["unique"] == "condmine" and cfg["seed"] == a.seed, "starts from Exp48 F"
    for k, v in m.items():
        v.eval(); v.requires_grad_(k in HEADS)
    start = {k: {n: t.clone() for n, t in v.state_dict().items()} for k, v in m.items()}; params = [p for k in HEADS for p in m[k].parameters()]; n1 = len(list(m["proj_r1"].parameters()))
    ds = E.T.ExpandedTrain(DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")); assert len(ds) == 9600
    val = json.load(open(os.path.join(DATA, "metadata.json")))[E.N_TRAIN:E.N_TRAIN + 200]; pic = lambda rec, k: DataLoader(Imgs(DATA, rec, k), batch_size=250, num_workers=a.workers)      # noqa: E731
    with torch.no_grad():
        R0 = {k: torch.cat([m[f"proj_r{k}"](m[f"enc_m{k}"](x.to(dev))) for x in pic(ds.records, f"M{k}_path")]).cpu().numpy() for k in (1, 2)}; Hv = {k: torch.cat([m[f"enc_m{k}"](x.to(dev)) for x in pic(val, f"M{k}_path")]) for k in (1, 2)}
        r0v = {k: m[f"proj_r{k}"](Hv[k]).cpu().numpy() for k in (1, 2)}
    G, Gv, info_g = {}, {}, {}
    for k in (1, 2):                                               # groups for r_k come from the OTHER shared head
        M, K, sil = groups(R0[3 - k], 0); G[k] = M[K].labels_; Gv[k] = torch.tensor(M[K].predict(r0v[3 - k]), device=dev).long(); info_g[f"r{k}"] = dict(source=f"r{3 - k}", K=K, silhouette=sil[K], sizes=np.bincount(G[k]).tolist())
    print(name, "groups", {k: (v["source"], v["K"], round(v["silhouette"], 3), min(v["sizes"]), max(v["sizes"])) for k, v in info_g.items()}, f"{time.time() - t0:.0f} s", flush=True); g_ = {k: torch.tensor(v, device=dev).long() for k, v in G.items()}
    ck.mkdir(parents=True, exist_ok=True); np.savez(ck / "groups.npz", r1=G[1], r2=G[2])
    dl = DataLoader(WithIndex(ds), batch_sampler=Balanced(G[1], a.steps, E.B, a.seed * 1000 + 510), num_workers=a.workers, pin_memory=True, generator=torch.Generator().manual_seed(a.seed * 1000 + 511))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4); tb = SummaryWriter(str(out / "tb" / name)); tb.add_text("config", json.dumps(vars(a) | dict(groups=info_g))); hist, Z0 = [], {}

    @torch.no_grad()
    def diag(step):
        Z = {f"r{k}": m[f"proj_r{k}"](Hv[k]) for k in (1, 2)}; q = {}
        if not Z0:
            Z0.update(Z)
        for k in (1, 2):
            z = Z[f"r{k}"]; w, b, v, _ = variances(z, Gv[k]); s = torch.linalg.svdvals(z - z.mean(0)); p = s / s.sum(); q |= {f"val_variance_within/r{k}": w, f"val_variance_between/r{k}": b, f"val_variance_total/r{k}": v, f"val_within_over_total/r{k}": w / v, f"rep_erank/r{k}": torch.exp(-(p * torch.log(p + 1e-12)).sum()),
                                                     f"rep_mean_cos/r{k}": F.cosine_similarity(z, z.mean(0)[None]).mean(), f"rep_var_min/r{k}": z.var(0).min(), f"drift_1_minus_cos/r{k}": 1 - F.cosine_similarity(z, Z0[f"r{k}"]).mean(), f"drift_1_minus_cka/r{k}": 1 - lin_cka(z.cpu().numpy(), Z0[f"r{k}"].cpu().numpy())}
        S = Z["r1"] @ Z["r2"].T; same = Gv[1][:, None] == Gv[1][None]; dg = S.diagonal()[:, None]; q["val/L_InfoNCE"] = E.infonce_cross(Z["r1"], Z["r2"])
        q |= {"retrieval_matched/R1": ((S > dg).sum(1) < 1).float().mean(), "retrieval_matched/R10": ((S > dg).sum(1) < 10).float().mean(), "retrieval_same_group/P1": same[torch.arange(len(S)), S.argmax(1)].float().mean(),
              "retrieval_matched/R1_among_same_group": (((S > dg) & same).sum(1) < 1).float().mean(), "retrieval_matched/R1_among_same_group_chance": (1 / same.sum(1).float()).mean()}      # the instance signal left once the group is known
        dr = {k: max(float((v.state_dict()[n].float() - t.float()).abs().max()) for n, t in start[k].items()) for k, v in m.items()}
        for k, v in dr.items():
            q[f"parameter_max_change/{k}"] = v; assert k in HEADS or v == 0, f"frozen {k} changed"
        q = {k: float(v) for k, v in q.items()}
        for k, v in q.items():
            tb.add_scalar(k, v, step)
        return q

    def save(path, n):
        path.mkdir(parents=True, exist_ok=True)
        for k, v in m.items():
            torch.save(v.state_dict(), path / f"{k}.pth")
        json.dump(cfg | dict(name=path.name, exp51=vars(a), arm51=a.arm, stage="shared variance", steps_done=n, groups=info_g, val=vals, minutes=(time.time() - t0) / 60, command=" ".join(sys.argv)), open(path / "config.json", "w"), indent=1)

    vals = [dict(step=0, **diag(0))]; snaps = {int(x) for x in a.snap.split(",") if x and int(x) < a.steps}
    for step, (x1, x2, i) in enumerate(dl):
        with torch.no_grad():
            h1, h2 = m["enc_m1"](x1.to(dev, non_blocking=True)), m["enc_m2"](x2.to(dev, non_blocking=True))
        r1, r2 = m["proj_r1"](h1), m["proj_r2"](h2); i = i.to(dev); L = E.infonce_cross(r1, r2); (w1, b1, v1, c1), (w2, b2, v2, c2) = variances(r1, g_[1][i]), variances(r2, g_[2][i]); p1, p2 = w1 / (v1 + EPS), w2 / (v2 + EPS)
        gI, gP = torch.autograd.grad(L, params, retain_graph=True), torch.autograd.grad(p1 + p2, params)      # measured in both arms, applied only in `linear`
        for p, x, y in zip(params, gI, gP):
            p.grad = x + a.alpha * y if a.arm == "linear" else x
        opt.param_groups[0]["lr"] = a.lr * min(1.0, (step + 1) / max(1, a.warmup)); opt.step()
        q = {"loss/L_InfoNCE": L, "loss/total": L + (a.alpha * (p1 + p2) if a.arm == "linear" else 0), "penalty/r1": p1, "penalty/r2": p2, "train/lr": opt.param_groups[0]["lr"], "train/smallest_group_r1": c1, "train/smallest_group_r2": c2}
        for k, w, b, v, s in ((1, w1, b1, v1, slice(0, n1)), (2, w2, b2, v2, slice(n1, None))):
            x, y = (torch.cat([t.flatten() for t in g[s]]) for g in (gI, gP)); q |= {f"variance_within/r{k}": w, f"variance_between/r{k}": b, f"variance_total/r{k}": v, f"grad_infonce/r{k}": x.norm(), f"grad_penalty/r{k}": a.alpha * y.norm(), f"grad_cos_infonce_penalty/r{k}": F.cosine_similarity(x, y, 0)}
        q = {k: float(v) for k, v in q.items()}; step += 1
        if not all(math.isfinite(v) for v in q.values()):
            raise RuntimeError(f"non-finite value at step {step}: {q}")
        for k, v in q.items():
            tb.add_scalar(k, v, step)
        hist.append(dict(step=step, **{k: round(v, 5) for k, v in q.items()}))
        if step % 25 == 0 or step in snaps or step == a.steps:
            vals.append(dict(step=step, **diag(step)))
        if step in snaps:
            save(root / "checkpoints" / f"{name}_at{step}", step)
        if step % 100 == 0 or step == a.steps:
            v = vals[-1]; print(f"step {step} L {q['loss/L_InfoNCE']:.3f} within/total {q['penalty/r1']:.3f} {q['penalty/r2']:.3f} | val L {v['val/L_InfoNCE']:.3f} within/total {v['val_within_over_total/r1']:.3f} {v['val_within_over_total/r2']:.3f} matched R1 {v['retrieval_matched/R1']:.3f} same-group P1 {v['retrieval_same_group/P1']:.3f}"
                                f" | grad cos {q['grad_cos_infonce_penalty/r1']:+.2f} {q['grad_cos_infonce_penalty/r2']:+.2f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    save(ck, a.steps); json.dump(hist, open(ck / "train_log.json", "w")); tb.close(); (ck / "DONE").touch(); print("DONE", name, f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
