"""Exp86: 54E on AV-MNIST with the encoder penalty computed on CENTRED outputs ("54Ec"). Everything else is the unchanged trainer of Exp72.
    original   P_i = gamma_i [l_R W(h) + l_Ui B(h)] / (V(h) + eps)            h  = normalised encoder output
    54Ec       the same formula on  hc = normalise(h - mean of h over the batch, for each preference);  bandwidth (median distance) and calibration of gamma on hc as well
A common offset of the outputs, and their concentration around it, no longer change the penalty. No new loss, no new weight, no change of the network.
    FIX=centred python3 train86.py --config 54E --seed 42                    15 preferences per update
    FIX=centred M=5 python3 ../exp85_five_preferences/m85.py train86.py ...  5 of 15
    FIX=none: the original trainer;     python3 train86.py check"""
import glob
import json
import os
import runpy
import sys

import torch
import torch.nn.functional as F

H = os.path.dirname(os.path.abspath(__file__)); T72 = os.path.join(H, "..", "exp72_avmnist"); sys.path[:0] = [T72]; FIX = os.environ.get("FIX", "centred"); assert FIX in ("centred", "none")
import pipe72 as P                                                  # noqa: E402

O, S, Q = P.O, P.TR.S, P.O.Q; ORIG = O.shares, S.shares, Q.median_sqdist


def centred(h): h = h.double(); return F.normalize(h - h.mean(-2, keepdim=True), dim=-1)


def install():
    O.shares = lambda h, k, ctx: ORIG[0](centred(h), k, ctx); S.shares = lambda h, k, ctx: ORIG[1](centred(h), k, ctx); Q.median_sqdist = lambda z: ORIG[2](centred(z))


def check():
    """one preference at a time = all together, value and gradient; invariance to an offset and to the concentration it causes; sum rule W + B = V"""
    torch.manual_seed(0); n = 64; im = torch.arange(n).repeat(2); g = torch.randn(2 * n, 3).double(); z = torch.randn(3, 2 * n, 40).double(); z[..., :3] += g; nb = Q.neighbours(g, im); ctx = dict(im=im, nb={1: nb}, kernel="combo"); N = lambda q: F.normalize(q, dim=-1)      # noqa: E731
    out = {}
    for name in ("original", "centred"):
        if name == "centred": install()      # noqa: E701
        ctx["med"] = {"h1": Q.median_sqdist(N(z[0]))}; h = N(z).requires_grad_(True); V, W, B = O.shares(h, 1, ctx); a, = torch.autograd.grad((W / V).sum(), h); one = [S.shares(h[j], 1, ctx) for j in range(3)]; b, = torch.autograd.grad(sum(q[1] / q[0] for q in one), h)
        assert torch.allclose(V, torch.stack([q[0] for q in one])) and torch.allclose(a, b, atol=1e-10) and torch.allclose(W + B, V)
        far = N(z + 300 * F.normalize(torch.ones(40).double(), dim=0)); q = O.shares(far, 1, ctx); out[name] = [round(float(v), 4) for v in (V[0], (W / V)[0], q[0][0], (q[1] / q[0])[0])]
    print("V, W/V, then with a large offset:", out); assert abs(out["centred"][0] - out["centred"][2]) < .03 and out["original"][2] < .05; print("OK penalty")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]: check(); sys.exit()      # noqa: E701,E702
    if FIX == "centred": install()      # noqa: E701
    a = sys.argv[1:]; print(f"Exp86: penalty on {'centred' if FIX == 'centred' else 'original'} outputs, {len(S.GRID)} preferences per update", flush=True); sys.argv = [os.path.join(T72, "train72.py")] + a
    try: runpy.run_path(sys.argv[0], run_name="__main__")      # noqa: E701
    except SystemExit as e:
        if e.code: raise      # noqa: E701
    for f in glob.glob(os.path.join(P.TR.OUT, "exp58", "runs", "avmnist", f"{a[a.index('--config') + 1]}*_s{a[a.index('--seed') + 1]}", "config.json")):
        c = json.load(open(f)); c["penalty_outputs"] = FIX; json.dump(c, open(f, "w"), indent=1)
