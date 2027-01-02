"""Exp96, inference cost: time to compute the representation that is probed, batch 256, full precision, networks with starting weights (time does not depend on the weights).   python3 ../exp94_external_baselines/patch94.py time96.py -> tables/cost.json
STEER at ONE preference (its use after selection) and at all 16 (what the selection costs)"""
import json, os, time, types      # noqa: E401

import numpy as np
import torch

import pipe96 as P

H = os.path.dirname(os.path.abspath(__file__)); P.install("/tmp/none"); N, TR, D = P.N, P.TR, P.TR.D; dev = "cuda"; ds = "vtp"; d = D.Real(ds, dev); i = torch.arange(256).numpy(); x = [d.clean("test", k, i) for k in (1, 2)]; G = [tuple(v) for v in P.O.GRID][:15] + [P.O.C]


@torch.no_grad()
def clock(f, n=60):
    for _ in range(10): f()      # noqa: E701
    t = []
    for _ in range(n): torch.cuda.synchronize(); s = time.perf_counter(); f(); torch.cuda.synchronize(); t.append(time.perf_counter() - s)      # noqa: E701,E702
    return 1e3 * sorted(t)[n // 2] / 256


def steer(m, g, heads=True):
    def f():
        for k in (1, 2):
            h = P.encode_many(m, k, x[k - 1], g); heads and [m[f"proj_{q}{k}"](h) for q in "ru"]
    return f


o = {}
for n, blind, g, hd in (("54E", False, [P.O.C], True), ("54E, 16 preferences", False, G, True), ("P", True, [P.O.C], True), ("shared", True, [P.O.C], False)):
    m = N.make(d, 42, dev, blind); N.mode(m, False); o[n] = clock(steer(m, g, hd))
B = P.baselines(ds)
one = types.SimpleNamespace(len=dict(test=np.zeros(256)), dev=dev, clean=lambda s, k, i: x[k - 1], ds=ds)      # the same 256 samples, already on the GPU
for n in ("CrossSelf", "GMC", "FactorCL", "CoMM", "DeCUR", "FOCALnoTemp", "InfMasking"):
    m = B.build(n, d, 42, dev); m.eval()
    o[n] = clock(lambda: B.represent(n, m, one, "test", bs=256))      # the function used by eval96.py; for CoMM and InfMasking each modality alone, then both
print({k: round(v, 4) for k, v in o.items()}); json.dump(dict(unit="ms per sample, batch 256", gpu=torch.cuda.get_device_name(), ms=o), open(os.path.join(H, "tables", "cost.json"), "w"), indent=1)
