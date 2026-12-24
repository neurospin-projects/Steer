"""steer_exp50 diagnostic on finished checkpoints: does the removal penalty see the shape left in u1, u2?  Rules fixed before any result: STEER_EXP50_DIAG_protocol_*.md
No model is trained or saved. Labels are used for diagnosis only (oracle groups, probes).
1 penalty   per head at C, R, U1, U2 on training batches (128 pairs, two augmented views), with three references: learned (continuous), oracle (same shape), shuffled (learned, of another image)
2 residual  the same after projecting out the shape class means (what is left is not linearly readable from the means), with fresh linear and MLP probes
3 gradient  at C, head parameters: cosine between a descent step on the penalty and the direction that raises the loss of a fixed shape probe (linear, MLP), and of a fixed probe of the wanted factor
4 descent   at C, a throwaway copy of the head follows ONLY the penalty on frozen encoder features (learned / oracle / shuffled reference), then fresh probes
    python3 steer_v2/steer_exp50/diag50.py --ck <checkpoints dir> --out <dir>"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from torch.utils.data import DataLoader, RandomSampler

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import eval50 as V                                                 # noqa: E402
import train50c as X                                               # noqa: E402
import conditional as Q                                            # noqa: E402

W, E = V.W, X.E; PT = ("C", "R", "U1", "U2"); HEADS = X.HEADS; UN = {"u1": "U1", "u2": "U2"}; REF = ("learned", "oracle", "shuffled"); dev = "cuda"


def oracle(y, im):
    """equal weight on the other images of the same shape; a row without any gets equal weight on all other images (contributes 0 to B)"""
    other = im[:, None] != im[None]; p = ((y[:, None] == y[None]) & other).double(); p = torch.where(p.sum(1, keepdim=True) > 0, p, other.double()); return p / p.sum(1, keepdim=True)


def pen(z, p, im, med, h):
    return Q.penalty(z, p, im, med, "combo", Q.KIND[h])[0]


def ms(v):
    return dict(mean=float(np.mean(v)), sd=float(np.std(v)))


def fixed_probe(z, y, hidden):
    """a probe in torch, trained on clean training images, then frozen"""
    torch.manual_seed(0); mu, sd = z.mean(0), z.std(0) + 1e-6; d, c = z.shape[1], int(y.max()) + 1
    net = (torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.ReLU(), torch.nn.Linear(256, c)) if hidden else torch.nn.Linear(d, c)).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(1000):
        i = torch.randint(len(z), (512,), device=dev); opt.zero_grad(); F.cross_entropy(net((z[i] - mu) / sd), y[i]).backward(); opt.step()
    net.requires_grad_(False); return lambda q: net((q - mu) / sd)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ck", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n-jobs", type=int, default=16); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--runs", nargs="+", default=[f"steer_exp50_{c}_s42" for c in "ABCD"] + [f"steer_exp50_heads_{c}_s42" for c in "AB"]); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(4)
    todo = [r for r in a.runs if not os.path.exists(os.path.join(a.out, r + ".json"))]
    if not todo:
        return
    ds = E.MinedViews(X.DATA, str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"), np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", "mining9600_s42.npz"))["full"])
    code = {f: {v: j for j, v in enumerate(sorted({r[f] for r in ds.records}))} for f in ("R", "U1", "U2")}; Y = {f: torch.as_tensor([code[f][r[f]] for r in ds.records], device=dev) for f in code}
    g = torch.Generator().manual_seed(5); torch.manual_seed(5); np.random.seed(5); batches = []
    for v1, v2, i, *_ in DataLoader(ds, batch_size=E.B, sampler=RandomSampler(ds, generator=g), num_workers=a.workers, drop_last=True, generator=g):      # 75 batches: every image once
        batches.append((torch.cat([v1[0], v1[1]]).half(), torch.cat([v2[0], v2[1]]).half(), i.to(dev)))
    recs = json.load(open(os.path.join(W.DATA, "metadata.json"))); n, t = W.N_TRAIN, W.N_TEST; split = {"train": recs[:n], "val": recs[n:n + t], "test": recs[n + t:n + 2 * t], "heldout": json.load(open(os.path.join(W.DATA, "metadata_heldout.json")))}
    lab = {f: {s: np.array([r[f] for r in rr]) for s, rr in split.items()} for f in code}; I = {s: [torch.cat([x.half() for x in DataLoader(W.Imgs(W.DATA, rr, f"M{k}_path"), batch_size=250, num_workers=a.workers)]) for k in (1, 2)] for s, rr in split.items()}
    print(len(batches), "batches", flush=True)
    for run in todo:
        t0 = time.time(); m, _ = W.load(os.path.join(a.ck, run), "final", dev); [v.requires_grad_(False) for v in m.values()]; enc = lambda k, x, p: torch.cat([X.encode(m, k, x[i:i + 600].to(dev).float(), V.PTS[p]) for i in range(0, len(x), 600)])      # noqa: E731
        with torch.no_grad():
            HB = {(p, k): [enc(k, b[k - 1], p) for b in batches] for p in PT for k in (1, 2)}; HC = {(s, k): enc(k, I[s][k - 1], "C") for s in I for k in (1, 2)}
            gen = torch.Generator(dev).manual_seed(7); im = [torch.cat([b[2]] * 2) for b in batches]; P = {}
            for k in (1, 2):                                         # reference for the heads of modality k = r of the other one at the centroid
                L = [Q.neighbours(m[f"proj_r{3 - k}"](h), i) for h, i in zip(HB["C", 3 - k], im)]; P[k] = dict(learned=L, oracle=[oracle(Y["R"][i], i) for i in im], shuffled=[Q.shuffled(p, E.B, gen) for p in L])
            med = {h: Q.median_sqdist(m[f"proj_{h}"](HC["train", int(h[1])])) for h in HEADS}
            res = dict(run=run, penalty={h: {p: {r: ms([float(pen(m[f"proj_{h}"](x), q, i, med[h], h)) for x, q, i in zip(HB[p, int(h[1])], P[int(h[1])][r], im)]) for r in REF} for p in PT} for h in HEADS}, same_shape_weight={f"M{k}": float(np.mean([float((p * (Y["R"][i][:, None] == Y["R"][i][None])).sum(1).mean()) for p, i in zip(P[k]["learned"], im)])) for k in (1, 2)}, residual={}, gradient={}, descent={}, probes={})
        jobs, names = [], []

        def add(name, z, u):
            z = {s: q.cpu().numpy() for s, q in z.items()}
            for f in ("R", UN[u]):
                for kind in ("linear", "mlp"):
                    names.append((name, u, f, kind)); jobs.append((kind, z["train"], z["val"], {"x": {q: z[q] for q in V.TESTS}}, lab[f]))
        for u, own in UN.items():
            k = int(u[1]); net = m[f"proj_{u}"]; H = HB["C", k]
            with torch.no_grad():
                z = {s: net(HC[s, k]) for s in I}; add("start", z, u); ya = torch.as_tensor([code["R"][v] for v in lab["R"]["train"]], device=dev); yo = torch.as_tensor([code[own][v] for v in lab[own]["train"]], device=dev)
                ZB = [net(x) for x in H]; yb = torch.cat([Y["R"][i] for i in im]); cuts = []

                def cut(q):
                    q = q.double()
                    for D in cuts:
                        q = F.normalize(q - (q @ D.T) @ D, dim=1)
                    return q
                for _ in range(3):                                   # class means of clean and of augmented images; repeated, because normalising brings a little back
                    M = [torch.stack([q[y == c].mean(0) for c in range(len(code["R"]))]) for q, y in ((cut(torch.cat(ZB)), yb), (cut(z["train"]), ya))]; cuts.append(torch.linalg.svd(torch.cat([q - q.mean(0) for q in M]), full_matrices=False)[2][:2 * (len(M[0]) - 1)])
                add("residual", {s: cut(q) for s, q in z.items()}, u); mr = Q.median_sqdist(cut(z["train"])); res["residual"][u] = {r: ms([float(pen(cut(q), p, i, mr, u)) for q, p, i in zip(ZB, P[k][r], im)]) for r in REF}
            ps_ = copy.deepcopy(net).requires_grad_(True); ps = list(ps_.parameters()); flat = lambda gs: torch.cat([q.flatten() for q in gs]).double(); probe = {("shape", "linear"): (fixed_probe(z["train"], ya, False), "R"), ("shape", "mlp"): (fixed_probe(z["train"], ya, True), "R"), ("wanted", "mlp"): (fixed_probe(z["train"], yo, True), own)}      # noqa: E731
            gp = {r: [flat(torch.autograd.grad(pen(ps_(x), p, i, med[u], u), ps)) for x, p, i in zip(H, P[k][r], im)] for r in REF}
            gc = {q: torch.stack([flat(torch.autograd.grad(F.cross_entropy(fn(ps_(x)), Y[f][i]), ps)) for x, i in zip(H, im)]).mean(0) for q, (fn, f) in probe.items()}
            res["gradient"][u] = {r: dict(norm=float(torch.stack(v).mean(0).norm()), agreement_between_batches=float(np.mean([float(F.cosine_similarity(v[j], v[j + 1], 0)) for j in range(0, len(v) - 1, 2)])), **{f"raises_loss_of_{q[0]}_{q[1]}": float(F.cosine_similarity(-torch.stack(v).mean(0), c, 0)) for q, c in gc.items()}) for r, v in gp.items()}
            for r in REF:
                c = copy.deepcopy(net).requires_grad_(True); opt = torch.optim.Adam(c.parameters(), 3e-4); rg = np.random.default_rng(1)
                for _ in range(a.steps):
                    j = rg.integers(len(H)); opt.zero_grad(); q = c(H[j]); pen(q, P[k][r][j], im[j], Q.median_sqdist(q.detach()), u).backward(); opt.step()      # width follows the head: shrinking its output does not lower the penalty
                with torch.no_grad():
                    zz = {s: c(HC[s, k]) for s in I}; mm = Q.median_sqdist(zz["train"]); add("descent_" + r, zz, u); res["descent"].setdefault(u, {})[r] = {q: ms([float(pen(c(x), p, i, mm, u)) for x, p, i in zip(H, P[k][q], im)]) for q in REF} | dict(median_sqdist=mm)
        for (name, u, f, kind), o in zip(names, Parallel(n_jobs=a.n_jobs, backend="loky")(delayed(V.fit_job)(*j) for j in jobs)):
            res["probes"].setdefault(u, {}).setdefault(name, {})[f"{f}|{kind}"] = o["x"]
        res["median_sqdist"] = med; fp = os.path.join(a.out, run + ".json"); json.dump(res, open(fp + ".tmp", "w"), indent=1); os.replace(fp + ".tmp", fp); print("->", fp, f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
