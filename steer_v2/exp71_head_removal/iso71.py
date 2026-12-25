"""Exp71: removal at the projection heads (the four penalties of C1, unchanged: within-group share for r1, r2; between-group share for u1, u2), with the destination of their gradient controlled.
heads      the four heads only: the encoder receives acquisition gradients only
adapters   the heads and the adapter family of the same objective: base protected
(everything, i.e. heads + adapters + base, is C1: already trained, seed 42)
Same method as iso70: one expression of train54.accumulate is replaced in memory. The coefficients of C1 are already calibrated on the heads, nothing to change there."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); [sys.path.insert(0, os.path.join(HERE, "..", q)) for q in ("exp70_adapter_removal",)]
from iso70 import swap      # noqa: E402

OLD = 'l_ = acq[o] + sum(coef[k] * pen[k] for k in pen if OF[k] == o and coef.get(k)); X._add(enc[o] + hd[o], torch.autograd.grad(w[o] * l_, enc[o] + hd[o], retain_graph=j < len(acq) - 1 or bool(act), allow_unused=True));'
NEW = 'rem = [coef[k] * pen[k] for k in pen if OF[k] == o and coef.get(k)]; more = j < len(acq) - 1 or bool(act); X._add(enc[o] + hd[o], torch.autograd.grad(w[o] * acq[o], enc[o] + hd[o], retain_graph=more or bool(rem), allow_unused=True)); ps = hd[o] + DEST71(m, enc[o]); rem and X._add(ps, torch.autograd.grad(w[o] * sum(rem), ps, retain_graph=more, allow_unused=True));'


def install(S, to):
    assert to in ("heads", "adapters")
    def dest(m, enc):
        ids = {id(p) for k in (1, 2) for n, p in m[f"enc_m{k}"].named_parameters() if S.is_ad(n)}; return [p for p in enc if id(p) in ids] if to == "adapters" else []      # noqa: E702
    S.DEST71 = dest; swap(S, "accumulate", [(OLD, NEW)])
