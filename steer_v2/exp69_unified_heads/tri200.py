"""Exp69: TriFeature on both test sets (3,000 held-out / 200 test).   -> tables/exp69_trifeature_both_test_sets.md"""
import lib69 as K
from tables69 import B2, tab, w
T = K.tasks("tri"); PV = {"centroid": K.CEN, "R": K.R, "U1": K.U1, "U2": K.U2}


def arr(m, rep, bud):
    """selection, held-out, test200"""
    a, b = K.L("tri", m, rep, bud), K.L("tri", m, rep, bud, "test200"); return a[0], a[1], b[1]


if __name__ == "__main__":
    from multiprocessing import Pool
    J = [(m, r, b) for m in ("P", "A1", "54E") for r in ("heads", "u1", "u2") for b, _ in B2]
    with Pool(9) as p: Z = dict(zip(J, p.starmap(arr, J)))      # noqa: E701
    A, S = [], []
    for b, bn in B2:
        for m in ("P", "A1", "54E"):
            V, H, t2 = Z[m, "heads", b]
            for nm, X in (("3,000 held-out", H), ("200 test", t2)):
                if m == "P": A.append([m, bn, nm] + [f"{X[:, 0].mean():.1f}"] + ["–"] * 3 + ["; ".join(f"{X[:, 0, t].mean():.1f}" for t in range(3))]); continue      # noqa: E701,E702
                g = K.loso(V, X, "v1"); c = X[:, K.CEN]; A.append([m, bn, nm, f"{c.mean():.1f}", f"{g.mean():.1f}", K.sg((g - c).mean(1)), K.sg((g - Z["P", "heads", b][1 if nm[0] == "3" else 2][:, 0]).mean(1)), "; ".join(f"{g[:, t].mean():.1f}" for t in range(3))])
            for h in ("u1", "u2"):
                X = Z[m, h, b]; pv = PV if m != "P" else {"centroid": 0}; S.append([m, bn, h] + [f"{X[1][:, pv[q], 0].mean():.1f} / {X[2][:, pv[q], 0].mean():.1f}" if q in pv else "–" for q in PV])
    w("exp69_trifeature_both_test_sets", "Exp69: TriFeature on both test sets", tab(["Model", "Labels", "Test set", "Centroid (P: only point)", "Selected", "Selected - centroid", "Selected - P", "Selected: shape; deformation; texture"], A), "## Shape in the unique heads (linear probe, 3,000 held-out / 200 test; chance 10 %)\n\nNonlinear probes of the same models: Exp54 report.\n\n" + tab(["Model", "Labels", "Head", "Centroid", "R", "U1", "U2"], S))
    print(open(K.H + "/tables/exp69_trifeature_both_test_sets.md").read())
