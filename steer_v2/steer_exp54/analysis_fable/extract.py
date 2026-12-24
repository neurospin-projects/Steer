"""Exp54 analysis, step 1 (read-only on the runs): representations of 54E / 54B at the 10 points of eval50 and on both edges.
Saved per run in a scratch folder: pre-normalisation output p, h, r, u (float32) for train / val / heldout / test, and the split of p into its base and adapter parts at the last layer.
    python3 extract.py --run steer_exp50_54E_s42 --out <scratch>"""
import argparse, json, os, sys, time                               # noqa: E401
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "..", "steer_exp50")]
import eval50 as V                                                 # noqa: E402
import train50c as X                                               # noqa: E402

W = V.W; dev = "cuda"
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); torch.set_num_threads(4); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
m, cfg = W.load(os.path.join(str(W.PHASES["exp29"].parent / "jeanzay" / "checkpoints"), a.run), "final", dev); FI = os.path.join(a.out, "images.pt")
recs = json.load(open(os.path.join(W.DATA, "metadata.json"))); n, v = W.N_TRAIN, W.N_TEST; split = {"train": recs[:n], "val": recs[n:n + v], "test": recs[n + v:n + 2 * v], "heldout": json.load(open(os.path.join(W.DATA, "metadata_heldout.json")))}
if not os.path.exists(FI):
    I = {s: [torch.cat(list(torch.utils.data.DataLoader(W.Imgs(W.DATA, rr, k), batch_size=250, num_workers=12))) for k in ("M1_path", "M2_path")] for s, rr in split.items()}; torch.save(I, FI)
    np.savez(os.path.join(a.out, "labels.npz"), **{f"{f}_{s}": np.array([r[f] for r in rr]) for f in ("R", "U1", "U2") for s, rr in split.items()})
I = torch.load(FI); print("images", round(time.time() - t0), "s", {s: x[0].shape[0] for s, x in I.items()}, flush=True)
G = (.1, .25, .4, .5, .6, .75, .9); PTS = dict(V.PTS) | {f"E1_{g}": (1 - g, g, 0.) for g in G} | {f"E2_{g}": (1 - g, 0., g) for g in G}


@torch.no_grad()
def run_net(enc, x, wr, wu, mode="full"):
    """per layer output; last = pre-normalisation. mode base: the adapters are off"""
    if mode == "base":
        wr = wu = 0.0
    out = []
    for q in enc.features:
        x = q.forward_mix(x, wr, wu) if hasattr(q, "forward_mix") else q(x)
        if hasattr(q, "forward_mix"):
            out.append(x.flatten(1).norm(dim=1).cpu())
    x = torch.flatten(enc.avgpool(x), 1); c = enc.classifier; b = F.linear(x, c.linear.weight, c.linear.bias); d = c.forward_mix(x, wr, wu) - b; return b + d, b, d, out


with torch.no_grad():
    for p, lam in PTS.items():
        o = {}
        for s, xs in I.items():
            for k in (1, 2):
                if (p[:2] == "E1" and k == 2) or (p[:2] == "E2" and k == 1):
                    continue
                wr, wu = lam[0], lam[k]; Q = {q: [] for q in ("p", "pb", "pd", "h", "r", "u")}
                for i in range(0, len(xs[k - 1]), 500):
                    x = xs[k - 1][i:i + 500].to(dev).float(); f, b, d, _ = run_net(m[f"enc_m{k}"], x, wr, wu); h = X.encode(m, k, x, lam); assert float((F.normalize(f, dim=1) - h).abs().max()) < 1e-4
                    for q, z in zip(Q, (f, b, d, h, m[f"proj_r{k}"](h), m[f"proj_u{k}"](h))):
                        Q[q].append(z.float().cpu().numpy())
                for q, z in Q.items():
                    if q in ("pb", "pd") and s != "heldout":
                        continue
                    o[f"{s}/{q}{k}"] = np.concatenate(z)
        np.savez(os.path.join(a.out, f"{a.run}_{p}.npz"), **o)
    # layer norms along dense paths on 500 held-out images, with adapters and with parts of them
    S = {}; T = np.round(np.arange(0, 1.0001, .05), 3)
    for k in (1, 2):
        x = I["heldout"][k - 1][:500].to(dev).float(); en = m[f"enc_m{k}"]
        for g in T:
            for path, (wr, wu) in {"edge": (1 - g, g), "R_only": (1 - g, 0.), "U_only": (0., g)}.items():
                f, b, d, ls = run_net(en, x, wr, wu); S[f"M{k}|{path}|{g}"] = dict(out=float(f.norm(dim=1).median()), base_last=float(b.norm(dim=1).median()), adapter_last=float(d.norm(dim=1).median()), layers=[float(q.median()) for q in ls])
        f, b, d, ls = run_net(en, x, 0., 0.); S[f"M{k}|none"] = dict(out=float(f.norm(dim=1).median()), layers=[float(q.median()) for q in ls]); h0 = F.normalize(f, dim=1)
        hs = {}
        for g in T:
            hs[g] = X.encode(m, k, x, (1 - g, g, 0.) if k == 1 else (1 - g, 0., g))
        S[f"M{k}|steps"] = {f"{T[i]}->{T[i + 1]}": float((hs[T[i]] - hs[T[i + 1]]).norm(dim=1).median()) for i in range(len(T) - 1)}
        S[f"M{k}|meancos_to_R"] = {str(g): float((hs[g] * hs[0.0]).sum(1).median()) for g in T}; S[f"M{k}|mean_resultant"] = {str(g): float(hs[g].mean(0).norm()) for g in T}
        S[f"M{k}|weights"] = {ln: dict(base=float(q.weight.norm()), R=float((s * Ar @ Br).norm()), U=float((s * Au @ Bu).norm())) for ln, q, s, Ar, Br, Au, Bu in [(f"conv{j}", c.conv, c.scale, c.A_r, c.B_r, c.A_u, c.B_u) for j, c in enumerate(en.features) if hasattr(c, "A_r")] + [("final", en.classifier.linear, en.classifier.scale, en.classifier.A_r, en.classifier.B_r, en.classifier.A_u, en.classifier.B_u)]}
json.dump(S, open(os.path.join(a.out, f"{a.run}_paths.json"), "w")); print("done", a.run, round(time.time() - t0), "s", flush=True)
