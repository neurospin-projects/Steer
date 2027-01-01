"""Exp86-N (ordinary negatives) and Exp87-D (delayed steering): runs the unchanged trainers with one thing replaced in memory.
ABL=ordinary   every negative of L_U1 and L_U2 has weight 1, from the first to the last update. Kept: mined positives and their ramp (TriFeature), references, neighbour graph, penalty, calibration rule
ABL=delayed    until the end of the acquisition warm-up (15 % of the epochs) each update uses the centroid only and the adapters receive no gradient. They start at A = 0, so they add exactly zero: same model and objective as P. Afterwards: the original schedule at its current position
    ABL=.. python3 ablate.py trifeature_A1 | trifeature_54E | <train67.py | train72.py> <arguments>      ABL=.. python3 ablate.py check      ablate.py same <delayed snapshot> <P snapshot>"""
import glob
import json
import os
import runpy
import sys

import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__)); ABL = os.environ.get("ABL", ""); sys.path[:0] = [os.path.join(H, "..", q) for q in ("steer_exp50", "steer_exp50_lr", "steer_exp54", "exp48_conditional", "exp08_steer_preference", "exp07_final_benchmark")]; C = (1 / 3,) * 3; NOW = dict(blind=False, step=None, first=None)
AD = ("A_r", "B_r", "A_u", "B_u"); is_ad = lambda n: any(s in n for s in AD)      # noqa: E731


def ordinary(E, O=None):
    cu, cs = E.cond_unified, E.cond_simclr
    E.cond_unified = lambda za, zb, zp, Ri, Rp, bi, pi, s, rho, alpha: cu(za, zb, zp, Ri, Rp, bi, pi, s, 0.0, alpha); E.cond_simclr = lambda za, zb, w=None: cs(za, zb)
    if O is not None: aq = O.acquisition; O.acquisition = lambda m, x, prefs, ctx: aq(m, x, prefs, ctx | dict(w={1: None, 2: None}))      # noqa: E701,E702


def delayed(X, EP, encode, owners):
    """owners: (module, name) of the functions (m, groups, prefs, ...) that compute the routed gradient"""
    sch = X.schedule_prefs; EP_A = max(1, round(.15 * EP))

    def schedule(kind, grid, step, total):
        n = EP_A * (total // EP); NOW.update(blind=step < n, step=step, first=n); return [C] if step < n else sch(kind, grid, step, total)
    X.schedule_prefs = schedule

    def wrap(f):
        def g(m, groups, prefs, *a, **b):
            names = [(n, p) for k in (1, 2) for n, p in m[f"enc_m{k}"].named_parameters()]; ad = {id(p) for n, p in names if is_ad(n)}
            if NOW["blind"]: assert len(prefs) == 1; return f(m, {o: [p for p in v if id(p) not in ad] for o, v in groups.items()}, prefs, *a, **b)      # noqa: E701,E702
            if NOW["step"] == NOW["first"]:
                x = a[0] if isinstance(a[0], dict) else {1: a[0], 2: a[1]}; tr = {k: m[k].training for k in m}; [v.train(False) for v in m.values()]
                with torch.no_grad(): d = max(float((encode(m, k, x[k][:32], l_) - encode(m, k, x[k][:32], C)).abs().max()) for k in (1, 2) for l_ in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))      # noqa: E701
                [m[k].train(t) for k, t in tr.items()]; z = max(float(p.detach().abs().max()) for n, p in names if "A_r" in n or "A_u" in n); print(f"BLIND until update {NOW['first']}: largest adapter A {z}, largest output difference between preferences {d}", flush=True); assert z == 0 and d < 1e-5
            return f(m, groups, prefs, *a, **b)
        return g
    for mod, n in owners: setattr(mod, n, wrap(getattr(mod, n)))      # noqa: E701


def same(a, b):
    """largest and relative difference between the base and head weights of two snapshots"""
    cl = lambda n: n.replace(".conv.", ".").replace("classifier.linear.", "classifier."); o = {}      # noqa: E731
    for k in sorted({os.path.basename(f) for f in glob.glob(os.path.join(a, "*.pth"))} | ({"model"} if os.path.exists(os.path.join(a, "model.pt")) else set())):
        p, q = (torch.load(os.path.join(z, k), map_location="cpu", weights_only=True) for z in (a, b)); p = {cl(n): v for n, v in p.items() if not is_ad(n)}; q = {cl(n): v for n, v in q.items()}; c = [n for n in p if n in q and p[n].is_floating_point()]; assert c; d = sum(float(((p[n] - q[n]).double() ** 2).sum()) for n in c) ** .5; r = sum(float((q[n].double() ** 2).sum()) for n in c) ** .5; o[k] = dict(tensors=len(c), only_in_one=len(set(p) ^ set(q)), relative=d / r, largest=max(float((p[n] - q[n]).abs().max()) for n in c))
    return o


def check():
    import train48 as E; import obj53 as O; g = torch.Generator().manual_seed(0); nz = lambda *s: torch.nn.functional.normalize(torch.randn(*s, generator=g), dim=-1)      # noqa: E401,E702,E731
    n = 32; za, zb, zp, Ri, Rp = nz(n, 16), nz(n, 16), nz(n, 16), nz(2 * n, 16), nz(n, 16); i, p = torch.arange(n), (torch.arange(n) + 5) % n + n; w = E.kernel(Ri, .7); cu, cs = E.cond_unified, E.cond_simclr; want = float(cu(za, zb, zp, Ri, Rp, i, p, .7, 0., .6)[0]); usual = float(cu(za, zb, zp, Ri, Rp, i, p, .7, .6, .6)[0]); hand = float(cs(za, zb)); weighted = float(cs(za, zb, w)); ordinary(E, O)
    got = float(E.cond_unified(za, zb, zp, Ri, Rp, i, p, .7, .6, .6)[0]); got2 = float(E.cond_simclr(za, zb, w)); assert got == want != usual and got2 == hand != weighted
    print("OK ordinary negatives: mined term kept at its weight, other negatives all 1", dict(unified=(usual, got), simclr=(weighted, got2)))


def main():
    w, a = sys.argv[1], sys.argv[2:]
    if w == "same": print("RELATIVE DIFFERENCE TO P", json.dumps(same(*a))); return      # noqa: E701,E702
    if w == "check": sys.path.insert(0, os.path.join(H, "..", "exp53_realdata")); check(); return      # noqa: E701,E702
    assert ABL in ("ordinary", "delayed"); tri = w.startswith("trifeature_"); te = int(a[a.index("--test-epochs") + 1]) if "--test-epochs" in a else 0; import train50c as X; print(f"ablation {ABL}: {w} {a}", flush=True)      # noqa: E702
    if tri:
        import train54 as S; import train50f as L; enc = lambda m, k, x, l_: X.encode(m, k, x, l_)      # noqa: E401,E702,E731
        if ABL == "ordinary": ordinary(X.E)      # noqa: E701
        else: delayed(X, te or 200, enc, [(X, "accumulate"), (S, "accumulate")])      # noqa: E701
        c = w.split("_")[1]; M = S if c == "54E" else L; sys.argv = [M.__file__, "--config", c] + a; M.main()
    else:
        p = os.path.abspath(w); sys.path[:0] = [os.path.dirname(p), os.path.join(H, "..", "exp53_realdata")]; import train53 as TR; O = TR.O; assert TR.S.X is X      # noqa: E702
        if ABL == "ordinary": ordinary(O.E, O)      # noqa: E701
        else: delayed(X, te or 100, lambda m, k, x, l_: O.encode_many(m, k, x, [l_])[0], [(O, "step")])      # noqa: E701
        sys.argv = [p] + a
        try: runpy.run_path(p, run_name="__main__")      # noqa: E701
        except SystemExit as e:
            if e.code: raise      # noqa: E701
    o = os.path.realpath(os.environ["STEER_V2_OUT"]); sd = int(a[a.index("--seed") + 1])
    for f in glob.glob(os.path.join(o, "checkpoints", "*", "config.json")) + glob.glob(os.path.join(o, "checkpoints", "*", "snapshots", "*", "config.json")) + glob.glob(os.path.join(o, "exp*", "exp58", "runs", "*", "*", "config.json")):
        if os.path.realpath(f) != f: continue      # an older experiment reached through a link      # noqa: E701
        c = json.load(open(f))
        if c.get("seed") == sd and "ablation" not in c: c["ablation"] = ABL; json.dump(c, open(f, "w"), indent=1)      # noqa: E701,E702


if __name__ == "__main__":
    main()
