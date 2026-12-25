"""Exp65: why does training not improve the vision encoder? Inputs, embeddings and the training task, vision against text, untrained against specialist. Test split.   python3 vision65.py --dataset humor"""
import argparse, json, os, sys      # noqa: E401

import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "exp58_realdata_steer"), os.path.join(H, "..", "exp53_realdata")]
import data53 as D                                                  # noqa: E402
import enc53 as N                                                   # noqa: E402
import eval58 as EV                                                 # noqa: E402
import obj53 as O                                                   # noqa: E402
import probe53 as PR                                                # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); a = ap.parse_args(); ds = a.dataset; dev = "cuda"; d = D.Real(ds, dev); nz = lambda v: torch.nn.functional.normalize(v.double(), dim=1); out = {}      # noqa: E731
rank = lambda e: float(torch.exp(-(e / e.sum() * torch.log(e / e.sum() + 1e-30)).sum()))      # effective rank (entropy of the spectrum)   # noqa: E731
spec = lambda Z: torch.linalg.eigvalsh(torch.cov(Z.double().T)).clamp(min=0).flip(0)      # noqa: E731
for k, m in ((1, "vision"), (2, "text")):
    X, v, o = d.X["test", k], d.valid["test"], d.obs["test", k]; F = X[v]; F = F[torch.randperm(len(F), generator=torch.Generator(dev).manual_seed(0), device=dev)[:20000]].double(); e = spec(F); S = d.X["train", k][d.valid["train"]]
    seq = (X * v[..., None]).double(); mu = seq.sum(1) / v.sum(1, keepdim=True); within = (((seq - mu[:, None]) ** 2).sum(-1) * v).sum() / v.sum(); total = ((F - F.mean(0)) ** 2).sum(1).mean()
    r = dict(dimensions=X.shape[-1], constant_dimensions=int((S.std(0) < 1e-6).sum()), frames_mean=float(v.sum(1).float().mean()), valid_frames_without_content=float(1 - (o & v).sum() / v.sum()), samples_without_content=float(((o & v).sum(1) == 0).float().mean()), effective_rank_of_frames=rank(e), variance_in_first_5=float(e[:5].sum() / e.sum()), variance_within_sequences=float(within / total))
    for name in ("untrained", "specialist"):
        if name == "untrained":
            net = N.make(d, 42, dev, True); N.mode(net, False)
        else:
            f = os.path.join(EV.OUT, "exp53", "runs", ds, f"{m}_s42"); c = json.load(open(os.path.join(f, "config.json"))); net = N.load(N.make(d, 42, dev, c["plain"]), f); N.mode(net, False)
        with torch.no_grad():
            enc = lambda s, seed=None: torch.cat([N.encode(net, k, (d.clean(s, k, i) if seed is None else d.view(s, k, i, seed)), O.C) for i in np.array_split(np.arange(len(d.len[s])), max(1, len(d.len[s]) // 512))]); Z = {s: enc(s) for s in ("train", "test")}; A, B = nz(enc("test", 1)), nz(enc("test", 2)); C = nz(Z["test"])      # noqa: E731
        n = len(C); g = torch.Generator(dev).manual_seed(1); ix = torch.stack([torch.randperm(n, generator=g, device=dev)[:128] for _ in range(20)]); top = np.mean([float(((A[i] @ B[i].T).argmax(1) == torch.arange(128, device=dev)).double().mean()) for i in ix]); off = C @ C.T; e = spec(Z["test"]); e = e[e > 1e-12]
        J = {s: PR.join([z]) for s, z in Z.items()}; Y = {s: torch.as_tensor(d.y[s].T, device=dev) for s in Z}; M = PR.fit_eval(J["train"], Y["train"], {"test": (J["test"], Y["test"])})[0]["test"]["bal"][:, 1]; ln = torch.as_tensor(d.len["train"], device=dev).double(); t = PR.standard(J["train"]); w = torch.linalg.lstsq(torch.cat([t(J["train"]), torch.ones(len(ln), 1, device=dev, dtype=torch.float64)], 1), ln[:, None]).solution; q = torch.as_tensor(d.len["test"], device=dev).double(); p = (torch.cat([t(J["test"]), torch.ones(n, 1, device=dev, dtype=torch.float64)], 1) @ w)[:, 0]
        r[name] = dict(effective_rank=rank(e), variance_in_first_5=float(e[:5].sum() / e.sum()), mean_cosine_between_samples=float((off.sum() - n) / (n * (n - 1))), cosine_between_two_views=float((A * B).sum(1).mean()), view_retrieval_among_128=100 * float(top), length_R2=float(1 - ((p - q) ** 2).sum() / ((q - q.mean()) ** 2).sum()), balanced_accuracy=[100 * float(x) for x in M])
    out[m] = r
os.makedirs(os.path.join(H, "tables"), exist_ok=True); json.dump(out | dict(tasks=[str(t) for t in d.tasks]), open(os.path.join(H, "tables", f"vision_{ds}.json"), "w"), indent=1)
for m, r in out.items():
    print(ds, m, {k: round(v, 3) for k, v in r.items() if not isinstance(v, dict)}); [print("   ", n, {k: (np.round(np.mean(v), 1) if isinstance(v, list) else round(v, 3)) for k, v in r[n].items()}) for n in ("untrained", "specialist")]
