"""Exp72 technical checks before any launch: (1) splits and batches, (2) views, (3) encoder = MultiBench LeNet, (4) several preferences in one pass = merged weights, outputs and gradients.   Losses, routed gradients and probe: check53.py on this pipeline (check72.py --losses)"""
import os
import runpy
import sys

import numpy as np
import torch
import torch.nn.functional as F

import pipe72 as P

P.install()
if "--losses" in sys.argv:                                            # the comparison of check53.py, unchanged, in double precision (the probe part of that file needs sequences and was validated there)
    f = os.path.join(P.H, "..", "exp53_realdata", "check53.py"); t = open(f).read().split("from sklearn.linear_model")[0]; u = "N.mode(m, False); S, Q, E"; v = "128, device=dev).repeat(2)\n"; assert t.count(u) == 1 and t.count(v) == 1
    if "--single" not in sys.argv: t = t.replace(u, "[z.double() for z in m.values()]; " + u).replace(v, v + "x = {k: z.double() for k, z in x.items()}\n")      # noqa: E701
    sys.argv = ["check53.py", "--dataset", "avmnist"]; exec(compile(t + '\nprint("LOSSES", "FAIL" if bad else "PASS")', f, "exec"), {"__name__": "__main__", "__file__": f}); sys.exit()
sys.path.insert(0, P.TR.D.ROOT); from pareto_ssl.multibench.image_backends import LeNet      # noqa: E402
bad = []


def ck(n, ok, info=""): print("OK   " if ok else "WRONG", n, info, flush=True); bad.extend([] if ok else [n])


d = P.TR.D.Real("avmnist"); G = {s: set(d.group[s]) for s in P.M.SPLITS}; ck("sizes", len(d.label["train"]) + len(d.label["valid"]) == 60000 and len(d.label["test"]) == 10000, {s: (len(d.label[s]), len(G[s])) for s in G}); ck("no recording in both training and validation", not G["train"] & G["valid"]); print("     digits per split", {s: np.bincount(d.label[s]).tolist() for s in G})
ta = {h for h in map(lambda r: r.tobytes(), d.X["test", 2].cpu().numpy())}; tr = {s: np.array([r.tobytes() in ta for r in d.X[s, 2].cpu().numpy()]) for s in ("train", "valid")}; ck("test recordings also in training: at most 2 (in the release)", len(set(d.group["train"][tr["train"]]) | set(d.group["valid"][tr["valid"]])) <= 2, {s: int(v.sum()) for s, v in tr.items()})
B = P.M.batches(d, "standard", 42, 0); B2 = P.M.batches(d, "standard", 42, 1); ck("batches: 128 different recordings", all(len(b) == 128 and len(set(d.group["train"][b])) == 128 for b in B)); u = np.concatenate(B); ck("no sample twice in an epoch; order changes; repeatable", len(set(u)) == len(u) and not np.array_equal(B[0], B2[0]) and np.array_equal(B[0], P.M.batches(d, "standard", 42, 0)[0]), f"{len(B)} batches, {100 * len(u) / len(d.label['train']):.1f} % of the samples per epoch")
x = d.pair("train", B[0], 5); y = d.pair("train", B[0], 5); ck("views: repeatable, a and b differ", all(torch.equal(x[k], y[k]) and (x[k][:128] - x[k][128:]).abs().mean() > .02 for k in x)); c = {k: d.clean("train", k, B[0]) for k in x}; print("     mean and spread, clean / view", {k: [round(float(v), 3) for v in (c[k].mean(), c[k].std(), x[k].mean(), x[k].std())] for k in x})
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt      # noqa: E402,E702
f, ax = plt.subplots(6, 8, figsize=(12, 9)); [ax[r, j].imshow(z[j, 0].cpu(), cmap="gray") for j in range(8) for r, z in enumerate((c[1], x[1][:128], x[1][128:], c[2], x[2][:128], x[2][128:]))]; [a.axis("off") for a in ax.flat]; [ax[0, j].set_title(str(d.label["train"][B[0][j]])) for j in range(8)]; f.savefig(os.environ.get("VIEWS", "/tmp/views72.png"), dpi=70)
for k, l in ((1, 3), (2, 5)):
    torch.manual_seed(1); e = P.Encoder(l).cuda().double(); r = LeNet(1, 6, l).cuda().double(); [q.load_state_dict(p.linear.state_dict()) for p, q in zip(e.convs, r.convs)]; z = x[k][:32].double(); ref = lambda t: F.normalize(e.out.linear(r(t)), dim=-1)      # noqa: E731
    with torch.no_grad():
        a, b = e(z), ref(z); e.eval(); r.eval(); ck(f"M{k}: equal to MultiBench's LeNet, training and evaluation mode", float((a - b).abs().max()) < 1e-10 and float((e(z) - ref(z)).abs().max()) < 1e-10, f"{sum(p.numel() for n, p in e.named_parameters() if not P.N.is_ad(n))} base, {sum(p.numel() for n, p in e.named_parameters() if P.N.is_ad(n))} adapter parameters")
        [p.normal_(0, .03 if "B_" in n else .1) for n, p in e.named_parameters() if P.N.is_ad(n)]
    bn, bo = torch.nn.BatchNorm2d(6).cuda().double(), torch.nn.BatchNorm2d(6).cuda().double(); t = [torch.randn(40, 6, 14, 14, dtype=torch.float64).cuda().mul(3).add(1).requires_grad_(True)]; h = torch.randn_like(t[0]); ga, gb = (torch.autograd.grad((f(t[0]) * h).sum(), [t[0], *q.parameters()]) for f, q in ((lambda v: P.norm(bn, v), bn), (bo, bo))); ck("batch norm = PyTorch: gradients and running statistics", max(float((i - j).abs().max() / j.abs().max()) for i, j in zip(ga, gb)) < 1e-10 and float((bn.running_var - bo.running_var).abs().max() + (bn.running_mean - bo.running_mean).abs().max()) < 1e-12)
    e.double(); r.double(); z = z.double(); L = [(1., 0., 0.), (0., 1., 1.), (.5, .25, .25), (1 / 3,) * 3]; m = {f"enc_m{k}": e}; o = P.encode_many(m, k, z, L); g = torch.randn_like(o); gb = torch.autograd.grad((o * g).sum(), [e.convs[1].linear.weight, e.convs[0].A_r, e.out.B_u]); dif, acc = 0, [0, 0, 0]
    for j, w in enumerate(L):
        W = [p.linear.weight + p.scale * (w[0] * p.A_r @ p.B_r + w[k] * p.A_u @ p.B_u).view(p.linear.weight.shape) for p in e.convs]; h = z
        for p, bn, v in zip(e.convs, e.bns, W):
            h = F.max_pool2d(F.relu(bn(F.conv2d(h, v, padding=p.linear.padding))), 2)
        h = F.normalize(F.linear(h.mean((2, 3)), e.out.linear.weight + e.out.scale * (w[0] * e.out.A_r @ e.out.B_r + w[k] * e.out.A_u @ e.out.B_u), e.out.linear.bias), dim=-1); dif = max(dif, float((h - o[j]).abs().max())); acc = [s + t for s, t in zip(acc, torch.autograd.grad((h * g[j]).sum(), [e.convs[1].linear.weight, e.convs[0].A_r, e.out.B_u]))]
    ck(f"M{k}: four preferences in one pass = merged weights, outputs and gradients", dif < 1e-9 and max(float((s - t).abs().max() / t.abs().max()) for s, t in zip(acc, gb)) < 1e-8, f"output {dif:.1e}; preferences differ by {float((o[0] - o[1]).norm(dim=-1).mean()):.2f}")
print("ALL OK" if not bad else f"FAILED {bad}")
