"""Exp51 PCA extension: deterministic purification of the shared heads. Start: Exp51EXT B-linear strong. Protocol: EXP51PCA_protocol_*.md
Encoders and unique heads frozen. One common PCA basis B for r1 and r2 (clean training images, no labels): eigenvectors of the mean of the two covariances, each centred on its own modality.
A head is reduced by folding B into its last linear layer: W -> B^T W, b -> B^T b, then the usual L2 normalisation. The result is exactly normalize(B^T r); there is no new module.
  adaptive   no training; k = smallest number of components keeping >= 99.5 % of the variance of r1 AND of r2
  dim32, dim16   first 32 / 16 components, then 1,000 updates of InfoNCE + 5 tr(S_W)/tr(S_V) on r1, r2
  cont128    all 128 components (a rotation: the same function as the start), then the same updates
Every model is thus saved in PCA coordinates, so that standardised probes treat all of them alike.
    python3 steer_v2/exp51_shared_variance/train51pca.py"""
import argparse
import copy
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
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp48_conditional")]
import train48 as E                                                # noqa: E402
from train51 import Balanced, WithIndex                            # noqa: E402
from train51full import penalties                                  # noqa: E402
from common import load, DATA                                      # noqa: E402

DIMS = {"cont128": 128, "dim32": 32, "dim16": 16}; HEADS = ("r1", "r2"); ALPHA, KEEP = 5.0, 0.995


def fold(head, B):
    """normalize(B^T r) as one ordinary head"""
    o = copy.deepcopy(head); L = o.net[2]; n = torch.nn.Linear(L.in_features, B.shape[1]).to(L.weight.device)
    with torch.no_grad():
        n.weight.copy_((B.T @ L.weight.double()).float()); n.bias.copy_((B.T @ L.bias.double()).float())
    o.net[2] = n; return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--start", default="exp51_full_linear5_s42"); ap.add_argument("--groups-from", default="exp48_red128_condmine_s42"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--snap", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=20); ap.add_argument("--per-group", type=int, default=128); ap.add_argument("--workers", type=int, default=22); ap.add_argument("--tag", default=""); a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    from diag48 import groups
    from probe_encoders import Imgs
    dev, t0 = "cuda", time.time(); root = E.PHASES["exp29"].parent; out = root / "exp51_shared_variance"; nm = lambda c: f"exp51_pca{a.tag}_{c}_s{a.seed}"; ck = lambda n: root / "checkpoints" / n      # noqa: E731
    if all((ck(nm(c)) / "DONE").exists() for c in (*DIMS, "adaptive")):
        print("already trained"); return
    E.set_seed(a.seed); m, cfg = load(str(ck(a.start)), "final", dev); f0, _ = load(str(ck(a.groups_from)), "final", dev); assert cfg["configuration"] == "linear5" and cfg["seed"] == a.seed, "starts from B-linear strong"
    for v in (*m.values(), *f0.values()):
        v.eval(); v.requires_grad_(False)
    for k in ("enc_m1", "enc_m2"):
        assert all(torch.equal(x, f0[k].state_dict()[n]) for n, x in m[k].state_dict().items()), "encoders differ from Exp48 F"
    start = {k: {n: t.clone() for n, t in v.state_dict().items()} for k, v in m.items()}; enc = lambda k, x: m[f"enc_m{k}"](x.to(dev, non_blocking=True))      # noqa: E731
    plain = E.T.ExpandedTrain(DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")); recs = plain.records; assert len(recs) == len(plain) == 9600
    val = json.load(open(os.path.join(DATA, "metadata.json")))[E.N_TRAIN:E.N_TRAIN + 200]; pic = lambda rec, k: DataLoader(Imgs(DATA, rec, k), batch_size=250, num_workers=a.workers)      # noqa: E731
    with torch.no_grad():
        Hc = {k: torch.cat([enc(k, x) for x in pic(recs, f"M{k}_path")]) for k in (1, 2)}; Hv = {k: torch.cat([enc(k, x) for x in pic(val, f"M{k}_path")]) for k in (1, 2)}; pool, order = {1: [], 2: []}, []
        for p_ in range(2):                                          # cached encoder outputs for the covariances, as in Exp51EXT
            for v1, v2 in DataLoader(plain, batch_size=256, num_workers=a.workers, generator=torch.Generator().manual_seed(a.seed * 1000 + 620 + p_)):
                for x1, x2 in zip(v1, v2):
                    pool[1].append(enc(1, x1)); pool[2].append(enc(2, x2))
            order += [torch.arange(i, min(i + 256, 9600)).repeat(2) for i in range(0, 9600, 256)]
        pool = {k: torch.cat(v) for k, v in pool.items()}; order = torch.cat(order); assert len(order) == len(pool[1]) == 38400
        # groups: the procedure and the source of Exp51 (r2 / r1 of Exp48 F)
        G, Gv, info = {}, {}, {}
        for k in (1, 2):
            q = lambda H: f0[f"proj_r{3 - k}"](H[3 - k]).cpu().numpy(); M, K, sil = groups(q(Hc), 0); G[k] = M[K].labels_; Gv[k] = torch.tensor(M[K].predict(q(Hv)), device=dev).long(); info[f"r{k}"] = dict(source=f"r{3 - k} of {a.groups_from}", K=K, silhouette=sil[K], sizes=np.bincount(G[k]).tolist())      # noqa: E731
        # common PCA basis, label-free
        R = {k: m[f"proj_r{k}"](Hc[k]).double() for k in (1, 2)}; S = {k: torch.cov(R[k].T, correction=0) for k in (1, 2)}; ev, Q = torch.linalg.eigh((S[1] + S[2]) / 2); ev, Q = ev.flip(0), Q.flip(1)
        kept = {k: torch.cumsum((Q.T @ S[k] @ Q).diagonal(), 0) / S[k].trace() for k in (1, 2)}; kstar = 1 + int((torch.minimum(kept[1], kept[2]) < KEEP).sum()); H0 = {c: {f"r{k}": fold(m[f"proj_r{k}"], Q[:, :d]) for k in (1, 2)} for c, d in {**DIMS, "adaptive": kstar}.items()}
        for c, d in {**DIMS, "adaptive": kstar}.items():             # folding = projecting the original r and normalising again
            e = max(float((H0[c][f"r{k}"](Hv[k]).double() - F.normalize(m[f"proj_r{k}"](Hv[k]).double() @ Q[:, :d], dim=1)).abs().max()) for k in (1, 2)); assert e < 1e-5, f"folding error {e}"; print(f"folding {c} (k = {d}): largest error {e:.1e}")
    pool_kept = {}
    with torch.no_grad():
        for k in (1, 2):
            C = torch.cov(m[f"proj_r{k}"](pool[k]).double().T, correction=0); pool_kept[k] = torch.cumsum((Q.T @ C @ Q).diagonal(), 0) / C.trace()
    pca = dict(rule=f"smallest k with >= {KEEP} of the variance in each head", k=kstar, retained={f"r{k}": float(kept[k][kstar - 1]) for k in (1, 2)}, retained_augmented={f"r{k}": float(pool_kept[k][kstar - 1]) for k in (1, 2)}, retained_16={f"r{k}": float(kept[k][15]) for k in (1, 2)}, retained_32={f"r{k}": float(kept[k][31]) for k in (1, 2)}, k_at={str(t): 1 + int((torch.minimum(kept[1], kept[2]) < t).sum()) for t in (.9, .95, .99, .995, .999, .9999)}, eigenvalues=ev.tolist(), curve={f"r{k}": kept[k].tolist() for k in (1, 2)})
    print("groups", {k: (v["K"], min(v["sizes"]), max(v["sizes"])) for k, v in info.items()}, "| PCA k =", kstar, {k: v for k, v in pca.items() if k.startswith(("retained", "k_at"))}, f"{time.time() - t0:.0f} s", flush=True)
    gp = {k: torch.tensor(G[k])[order].to(dev).long() for k in (1, 2)}; by = [torch.nonzero(gp[1] == c).squeeze(1) for c in torch.unique(gp[1])]; gc = torch.Generator(dev).manual_seed(a.seed * 1000 + 625); O = {c: {r: H0[c][r].requires_grad_(True) for r in HEADS} for c in DIMS}
    dl = DataLoader(WithIndex(plain), batch_sampler=Balanced(G[1], a.steps, E.B, a.seed * 1000 + 610), num_workers=a.workers, pin_memory=True, generator=torch.Generator().manual_seed(a.seed * 1000 + 611))
    opt = {c: torch.optim.AdamW([p for r in HEADS for p in O[c][r].parameters()], lr=a.lr, weight_decay=1e-4) for c in DIMS}; tb = {c: SummaryWriter(str(out / "tb" / nm(c))) for c in (*DIMS, "adaptive")}; hist, vals = {c: [] for c in DIMS}, {c: [] for c in (*DIMS, "adaptive")}
    for c in tb:
        tb[c].add_text("config", json.dumps(vars(a) | dict(configuration=c, alpha=ALPHA, pca={k: v for k, v in pca.items() if k not in ("eigenvalues", "curve")})))
    Z0 = {}

    @torch.no_grad()
    def diag(c, o, step):
        q, Z = {}, {r: o[r](Hv[int(r[1])]) for r in HEADS}; Z0.setdefault(c, Z)
        for r in HEADS:
            k = int(r[1]); p, V = penalties(o[r](pool[k]), gp[k], "W"); w = torch.linalg.eigvalsh(V).clamp(min=0).flip(0); pr = w / w.sum(); z = Z[r]
            q |= {f"pool_variance_within/{r}": p["W"], f"pool_variance_between/{r}": p["B"], f"pool_variance_total/{r}": p["V"], f"pool_within_over_total/{r}": p["linear"], f"eig_erank/{r}": torch.exp(-(pr * torch.log(pr + 1e-30)).sum()), f"eig_max/{r}": w[0], f"eig_median/{r}": w[len(w) // 2], f"eig_min/{r}": w[-1], f"eig_directions_below_1e-4/{r}": (w < 1e-4).float().sum(),
                  f"collapse_mean_cos/{r}": F.cosine_similarity(z, z.mean(0)[None]).mean(), f"collapse_dead_dimensions/{r}": (z.std(0) < 1e-4).float().sum(), f"drift_1_minus_cos/{r}": 1 - F.cosine_similarity(z, Z0[c][r]).mean()}; tb[c].add_histogram(f"eig_log10_spectrum/{r}", torch.log10(w.clamp(min=1e-12)), step)
        S_ = Z["r1"] @ Z["r2"].T; same = Gv[1][:, None] == Gv[1][None]; dg = S_.diagonal()[:, None]; q |= {"val/L_R": E.infonce_cross(Z["r1"], Z["r2"]), "retrieval_matched/R1": ((S_ > dg).sum(1) < 1).float().mean(), "retrieval_matched/R10": ((S_ > dg).sum(1) < 10).float().mean(), "retrieval_same_group/P1": same[torch.arange(len(S_)), S_.argmax(1)].float().mean()}
        dr = max(float((v.state_dict()[n].float() - t.float()).abs().max()) for k, v in m.items() for n, t in start[k].items()); assert dr == 0, "a frozen part changed"; q["frozen_max_parameter_change"] = dr; q = {k: float(v) for k, v in q.items()}
        for k, v in q.items():
            tb[c].add_scalar(k, v, step)
        vals[c].append(dict(step=step, **q))

    def save(c, o, n, path):
        path.mkdir(parents=True, exist_ok=True); d = o["r1"].net[2].out_features
        for k, v in m.items():
            torch.save((o[k[5:]] if k in ("proj_r1", "proj_r2") else v).state_dict(), path / f"{k}.pth")
        json.dump({k: v for k, v in cfg.items() if k not in ("val", "exp51full", "groups")} | dict(name=path.name, start=a.start, exp51pca=vars(a), configuration=c, shared_dim=d, removal="none (projection only)" if c == "adaptive" else "linear", removal_weight=0 if c == "adaptive" else ALPHA, stage="deterministic shared-head purification", steps_done=n, groups=info, pca=pca, val=vals[c], minutes=(time.time() - t0) / 60, command=" ".join(sys.argv)), open(path / "config.json", "w"), indent=1)

    diag("adaptive", H0["adaptive"], 0); save("adaptive", H0["adaptive"], 0, ck(nm("adaptive"))); tb["adaptive"].close(); (ck(nm("adaptive")) / "DONE").touch()
    for c in DIMS:
        diag(c, O[c], 0); save(c, O[c], 0, ck(nm(c) + "_at0"))
    for step, (x1, x2, _) in enumerate(dl, 1):
        with torch.no_grad():
            h1, h2 = enc(1, x1), enc(2, x2); ix = torch.cat([i[torch.randint(len(i), (a.per_group,), device=dev, generator=gc)] for i in by]); hc = {k: pool[k][ix] for k in (1, 2)}; gi = {k: gp[k][ix] for k in (1, 2)}
        log = step % 10 == 0 or step <= 20
        for c in DIMS:
            o = O[c]; L = E.infonce_cross(o["r1"](h1), o["r2"](h2)); q = {"loss/L_R": L}
            for r in HEADS:
                k = int(r[1]); P = penalties(o[r](hc[k]), gi[k], "W")[0]; ps = list(o[r].parameters()); gA, gR = torch.autograd.grad(L, ps, retain_graph=True), torch.autograd.grad(P["linear"], ps)
                for p, x, y in zip(ps, gA, gR):
                    p.grad = x + ALPHA * y.to(x.dtype)
                if log:
                    x, y = (torch.cat([t.flatten() for t in g]).double() for g in (gA, gR)); q |= {f"grad_infonce/{r}": x.norm(), f"grad_penalty_weighted/{r}": ALPHA * y.norm(), f"grad_cos_infonce_penalty/{r}": F.cosine_similarity(x, y, 0), f"within_over_total/{r}": P["linear"], f"variance_within/{r}": P["W"], f"variance_total/{r}": P["V"]}
            opt[c].param_groups[0]["lr"] = a.lr * min(1.0, step / max(1, a.warmup)); opt[c].step()
            if log:
                q = {k: float(v) for k, v in q.items()}
                if not all(math.isfinite(v) for v in q.values()):
                    raise RuntimeError(f"non-finite value in {c} at step {step}: {q}")
                for k, v in q.items():
                    tb[c].add_scalar(k, v, step)
                hist[c].append(dict(step=step, **{k: float(f"{v:.5g}") for k, v in q.items()}))
            if step % 50 == 0 or step in (a.snap, a.steps):
                diag(c, o, step)
            if step == a.snap:
                save(c, o, step, ck(f"{nm(c)}_at{step}"))
        if step % 100 == 0 or step == a.steps:
            print(f"step {step} ({(time.time() - t0) / 60:.1f} min) " + " | ".join(f"{c} L_R {hist[c][-1]['loss/L_R']:.3f} val {vals[c][-1]['val/L_R']:.3f} W/V {vals[c][-1]['pool_within_over_total/r1']:.4f} {vals[c][-1]['pool_within_over_total/r2']:.4f}" for c in DIMS if vals[c]), flush=True)
    for c in DIMS:
        save(c, O[c], a.steps, ck(nm(c))); json.dump(hist[c], open(ck(nm(c)) / "train_log.json", "w")); tb[c].close(); (ck(nm(c)) / "DONE").touch()
    print("DONE", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
