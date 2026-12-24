"""Exp53 part 3: automatic checks of the repaired loader and encoder, and its statistics. Stops with an error code if a check fails.   python3 validate53.py --dataset humor --out <json>"""
import argparse
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

import data53 as D
import enc53 as N

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--out"); ap.add_argument("--quick", action="store_true", help="checks only, before a training"); a = ap.parse_args(); dev = "cuda"; bad, O = [], {}
data = D.Real(a.dataset, dev); m = N.make(data, 42, dev, False); N.mode(m, False)
with torch.no_grad():
    [p.normal_(0, .02) for v in m.values() for n, p in v.named_parameters() if n.split(".")[-1].startswith("A_")]      # adapters that do something


def check(name, ok, info=""):
    print("OK   " if ok else "WRONG", name, info, flush=True); O[name] = dict(ok=bool(ok), info=str(info)); bad.extend([] if ok else [name])


enc = lambda k, x, lam=(.2, .5, .3): N.encode(m, k, x, lam)      # noqa: E731
i = data.usable["test"][:256]
with torch.no_grad():
    for k in (1, 2):
        x = data.clean("test", k, i); z = enc(k, x); long = torch.cat([x, torch.zeros(len(x), 17, x.shape[2], device=dev)], 1); junk = long.clone(); junk[..., :-1] += 50 * (long[..., -1:] == 0); one = torch.cat([enc(k, data.clean("test", k, i[j:j + 1])) for j in range(64)])
        check(f"M{k}: adding padding does not change the output", (enc(k, long) - z).abs().max() < 1e-4, f"{float((enc(k, long) - z).abs().max()):.1e}"); check(f"M{k}: the content of padded positions is ignored", (enc(k, junk) - z).abs().max() < 1e-4, f"{float((enc(k, junk) - z).abs().max()):.1e}"); check(f"M{k}: a sample gives the same output alone and in a batch", (one - z[:64]).abs().max() < 1e-4, f"{float((one - z[:64]).abs().max()):.1e}")
        q = x.clone(); q[:, 0, :-1] += 1; check(f"M{k}: a valid position does change the output", (enc(k, q) - z).abs().max() > 1e-3); v = data.valid["test"][i]; check(f"M{k}: mask = positions from the first word on", bool((v.sum(1).cpu().numpy() == data.len["test"][i]).all() and (x[..., -1].bool() == v[:, :x.shape[1]]).all()))
    n = 512; j = np.random.default_rng(0).choice(data.usable["train"], n); inf = {(k, w): {} for k in (1, 2) for w in (1, 2)}; V = {(k, w): data.view("train", k, j, D.seed_of(9, w), inf[k, w]) for k in (1, 2) for w in (1, 2)}; M = {q: inf[q]["mask"] for q in inf}; val = inf[1, 1]["valid"]
    jac = lambda x, y: float(((x & y).sum(1) / (x | y).sum(1)).mean()); own = {}      # noqa: E731
    def exp_jac(x, y):                                               # the same numbers of kept frames, other positions
        r = torch.rand(x.shape, device=dev).masked_fill(~val, -1); s = r.argsort(1, descending=True).argsort(1) < x.sum(1, keepdim=True); return jac(s, y)
    for nm, x, y in (("modalities", M[1, 1], M[2, 1]), ("views of M1", M[1, 1], M[1, 2]), ("views of M2", M[2, 1], M[2, 2])):
        o, e = jac(x, y), exp_jac(x, y); d = lambda t: (t.sum(1) / val.sum(1)).cpu().numpy(); c = float(np.corrcoef(d(x), d(y))[0, 1]); own[nm] = dict(overlap=o, expected=e, corr_kept_fraction=c); check(f"independent masks between {nm}", abs(o - e) < .03 and abs(c) < .13, f"overlap {o:.3f}, expected {e:.3f}, correlation of the kept fractions {c:+.3f}")
    check("no augmented sequence is empty, and an observed frame always stays", all(bool(q.any(1).all()) for q in M.values()) and all(bool((M[k, w] & inf[k, w]["obs"]).any(1).all()) for k, w in M))
    check("only valid positions are used", all(not bool((q & ~val).any()) for q in M.values())); check("a view is reproducible, and another seed gives another view", torch.equal(V[1, 1], data.view("train", 1, j, D.seed_of(9, 1))) and not torch.equal(V[1, 1], data.view("train", 1, j, D.seed_of(8, 1))))
    c1, c2 = data.clean("train", 1, j[:4]), data.X["train", 1][torch.as_tensor(j[:4], device=dev)]; check("pairs: row b of every tensor is sample b", torch.equal(c1[..., :-1], c2[:, :c1.shape[1]]) and bool((data.view("train", 2, j, 1)[..., -1].sum(1) > 0).all()))
    e = np.flatnonzero(~data.obs["train", 1].any(1).cpu().numpy())[:8]
    if len(e):
        z = enc(1, data.clean("train", 1, e)); check("a sample without any observed video frame gives a finite output, the same for every length", bool(torch.isfinite(z).all()) and float((z - z[0]).abs().max()) < 1e-4, f"{float((z - z[0]).abs().max()):.1e}")
S = {s: set(data.group[s]) for s in D.SPLITS}; check("no video in two splits" if a.dataset != "humor" else "no sample id in two splits", not (S["train"] & S["valid"] or S["train"] & S["test"] or S["valid"] & S["test"]))
dup = {f"{x}-{y}": int(np.isin(data.key[y][1], data.key[x][1]).sum()) for x, y in (("train", "valid"), ("train", "test"), ("valid", "test"))}; O["samples whose text also occurs in the other split"] = dup; print("     identical text in two splits:", dup)
x = data.pair("train", j[:128], 3); N.mode(m, True); h = {k: N.encode(m, k, x[k], (1 / 3,) * 3) for k in (1, 2)}; l_ = -F.log_softmax(m["proj_r1"](h[1][:128]) @ m["proj_r2"](h[2][:128]).T / .1, 1).diag().mean() + sum(m[f"proj_u{k}"](h[k]).pow(3).sum() for k in (1, 2)); l_.backward(); gs = [p.grad for v in m.values() for p in v.parameters()]
check("finite loss and gradients, every parameter reached", math.isfinite(float(l_)) and all(g is not None and bool(torch.isfinite(g).all()) for g in gs), f"loss {float(l_):.2f}, {len(gs)} tensors")
src = open(D.__file__).read(); check("labels are never read by the views or the samplers", ".y" not in src[src.index("def clean"):], "source of data53.py")

# sampling
R = {}
for md in ("standard", "controlled"):
    q = [b for ep in range(3) for b in D.batches(data, md, 42, ep)]; e1 = D.batches(data, md, 42, 0); n_ = [data.len["train"][b] for b in q]; same = np.concatenate([(v[:, None] == v[None]).sum(1) for v in n_]); g = data.group["train"]; seen = np.bincount(np.concatenate(q), minlength=len(data.len["train"]))[data.usable["train"]]
    check(f"{md}: batches of {D.B} different samples, at most once per epoch, only usable ones", all(len(set(b)) == D.B for b in q) and len(np.unique(np.concatenate(e1))) == len(e1) * D.B and set(np.concatenate(q)) <= set(data.usable["train"])); check(f"{md}: same seed and epoch give the same batches", all(np.array_equal(u, v) for u, v in zip(e1, D.batches(data, md, 42, 0))))
    R[md] = dict(batches_per_epoch=len(e1), coverage_of_usable=len(e1) * D.B / len(data.usable["train"]), coverage_of_all=len(e1) * D.B / len(data.len["train"]), exact_length_batches=float(np.mean([len(set(v)) == 1 for v in n_])), length_range_mean=float(np.mean([np.ptp(v) for v in n_])), length_range_max=int(max(np.ptp(v) for v in n_)), negatives_of_equal_length=float(same.mean() - 1), length_only_loss=float(np.log(same).mean()), length_only_top1=float((1 / same).mean()), chance_loss=math.log(D.B), chance_top1=1 / D.B, times_seen_in_3_epochs=[int(seen.min()), float(seen.mean()), int(seen.max())], different_videos_in_batch=float(np.mean([len(set(g[b])) for b in q])))
    # the same matching when the two modalities are augmented: only the numbers of remaining frames are known
    kept = [[data.view("train", k, b, D.seed_of(5, t))[..., -1].sum(1).long().cpu().numpy() for k in (1, 2)] for t, b in enumerate(q)]; H = np.full((51, 51), .02); [np.add.at(H, (u, v), 1) for u, v in kept[::2]]; P = H / H.sum(); pmi = np.log(P / P.sum(1, keepdims=True) / P.sum(0, keepdims=True)); W = [torch.tensor(pmi[u][:, v]) for u, v in kept[1::2]]
    R[md]["length_only_loss_augmented"] = float(np.mean([-F.log_softmax(w, 1).diag().mean() for w in W])); R[md]["length_only_top1_augmented"] = float(np.mean([((w == w.max(1, keepdim=True).values).double() / (w == w.max(1, keepdim=True).values).sum(1, keepdim=True)).diag().mean() for w in W]))
    print("    ", md, {k: round(v, 3) if isinstance(v, float) else v for k, v in R[md].items()})
aug = {}
for k in (1, 2):
    I = inf[k, 1]; m1, o = I["mask"], I["obs"]; pool = lambda t: F.normalize((t[..., :-1] * t[..., -1:]).sum(1) / t[..., -1:].sum(1), dim=1); za, zb = pool(V[k, 1]), pool(V[k, 2]); sim = za @ zb.T; off = sim[~torch.eye(n, dtype=torch.bool, device=dev)]      # noqa: E731
    aug[f"M{k}"] = dict(valid_frames_removed=float(1 - (m1.sum(1) / val.sum(1)).mean()), observed_frames_removed=float(1 - ((m1 & o).sum(1) / o.sum(1)).mean()), observed_share_of_valid=float(o.sum() / val.sum()), observed_frames_left_median=float((m1 & o).sum(1).float().median()), one_observed_frame_left=float(((m1 & o).sum(1) == 1).float().mean()), signal_to_noise_db=float(10 * torch.log10(I["signal"] / I["noise"])), raw_similarity_views=float(sim.diag().mean()), raw_similarity_strangers=float(off.mean()), raw_view_retrieval_top1_of_512=float((sim.argmax(1) == torch.arange(n, device=dev)).float().mean()))
    print("    ", f"M{k}", {q: round(v, 3) for q, v in aug[f"M{k}"].items()})
L = data.len["train"]; O |= dict(sampling=R, augmentation=aug, masks=own, features=data.stats, samples={s: [len(data.len[s]), len(data.usable[s])] for s in D.SPLITS}, train_length_percentiles=np.percentile(L, [0, 5, 25, 50, 75, 95, 100]).tolist())
if a.out:
    json.dump(O, open(a.out, "w"), indent=1)
print("VALIDATE53", a.dataset, "FAIL: " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))
