#!/usr/bin/env python
"""Unit tests for the PaLoRA preference-annealing schedule (approach 4).

Run:  python pareto_ssl/multibench/test_palora_annealing.py
"""
import sys
import torch

sys.path.insert(0, __file__.rsplit("/pareto_ssl/", 1)[0])
from pareto_ssl.multibench.benchmark_multibench import _anneal_preferences  # noqa: E402

DEV = "cpu"
FAILED = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{('  — ' + detail) if detail and not cond else ''}")
    if not cond:
        FAILED.append(name)


def main():
    print("PaLoRA annealing — unit tests\n")

    # ── tau == 0: every preference is exactly [0.5, 0.5] ─────────────────────
    for M in (2, 3, 5, 8):
        lam = _anneal_preferences(M, 0.0, 1.0, DEV)
        check(f"tau=0, M={M}: all preferences == [0.5, 0.5]",
              lam.shape == (M, 2) and torch.allclose(lam, torch.full((M, 2), 0.5)),
              str(lam.tolist()))

    # ── tau > 0: the two endpoints stay [0,1] and [1,0] ──────────────────────
    for tau in (1e-6, 0.001, 0.1, 0.5, 0.9, 1.0):
        for Q in (0.3, 1.0, 2.0):
            lam = _anneal_preferences(5, tau, Q, DEV)
            first_is_00_10 = torch.allclose(lam[0], torch.tensor([0.0, 1.0]))
            last_is_10_00 = torch.allclose(lam[-1], torch.tensor([1.0, 0.0]))
            check(f"tau={tau}, Q={Q}: endpoints remain [0,1] and [1,0]",
                  first_is_00_10 and last_is_10_00,
                  f"got {lam[0].tolist()} and {lam[-1].tolist()}")

    # ── rows always sum to 1 (valid preference simplex) ──────────────────────
    ok = True
    for tau in (0.0, 1e-9, 0.25, 0.5, 1.0):
        lam = _anneal_preferences(7, tau, 1.0, DEV)
        ok &= torch.allclose(lam.sum(dim=1), torch.ones(7), atol=1e-6)
        ok &= bool(torch.isfinite(lam).all())
    check("all rows sum to 1 and are finite (no 0**0 / NaN)", ok)

    # ── interior preferences DO anneal: centre -> base value ─────────────────
    mid = []
    for tau in (0.001, 0.25, 0.5, 0.75, 1.0):
        mid.append(float(_anneal_preferences(5, tau, 1.0, DEV)[1, 0]))
    check("interior preference moves monotonically from 0.5 toward its base value",
          all(mid[i] > mid[i + 1] for i in range(len(mid) - 1)) and abs(mid[-1] - 0.25) < 1e-6,
          str([round(x, 4) for x in mid]))

    # ── tau=1, Q=1 reproduces the base preferences exactly ───────────────────
    lam = _anneal_preferences(5, 1.0, 1.0, DEV)
    p = torch.linspace(0.0, 1.0, 5)
    base = torch.stack([p, 1.0 - p], dim=1)
    check("tau=1, Q=1 == base_preferences", torch.allclose(lam, base, atol=1e-6),
          str(lam.tolist()))

    # ── matches the reference formula for interior points ────────────────────
    ok = True
    for tau in (0.2, 0.6):
        g = tau / 1.0
        lam = _anneal_preferences(5, tau, 1.0, DEV)
        for m in range(1, 4):                       # interior only
            ref = base[m].pow(g)
            ref = ref / ref.sum()
            ok &= torch.allclose(lam[m], ref, atol=1e-6)
    check("interior rows match base.pow(gamma) / sum exactly", ok)

    print(f"\n{len(FAILED)} failure(s)" + (": " + ", ".join(FAILED) if FAILED else " — all good"))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
