"""Exp95, detailed analysis of each genre: tables/exp95.json -> tables/genre95.json.   python3 genre95.py
No new rule. Steering and reproducibility: verdicts of Exp69. Scores of STEER: V1 consensus of the two other seeds. Supported: Holm over 23 genres, p < 0.05, and the three seeds agree.
Strongest competitor of a genre = highest mean on test films. This choice uses test films and works against STEER"""
import json, os      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(os.path.join(H, "tables", "exp95.json"))); A, M = np.array, np.mean; CL = R["genres"]; G = len(CL); PR = R["prefs"]
EXT = ("shared", "GMC", "CrossSelf", "factorcl", "comm", "DeCUR", "FOCALnoTemp", "InfMasking"); ROW = ("shared", "GMC", "CrossSelf", "factorcl", "comm", "SimCLR", "DeCUR", "FOCALnoTemp", "InfMasking", "P", "A1", "54E"); NM = dict(shared="CLIP", GMC="GMC", CrossSelf="Cross+Self", factorcl="FactorCL", comm="CoMM", SimCLR="SimCLR", DeCUR="DeCUR", FOCALnoTemp="FOCAL-noTemp", InfMasking="InfMasking", P="P", A1="A1") | {"54E": "STEER V2"}
HAVE = [m for m in ROW if m in R["models"]]; full = lambda m: m in ("A1", "54E") or len(R["base"][f"{m}|R0|f1"]["seeds"]) == 3; DONE = [m for m in HAVE if full(m)]; COMP = [m for m in EXT if m in DONE]; PROT = {"F1, released probe": "R0|f1", "AP, released probe": "R0|ap", "F1, our probe": "O|f1", "AP, our probe": "O|ap", "F1, our probe, tuned threshold": "O|f1c"}


def seeds(m, p): return A(R["steer"][f"{m}|{p}"]["score"]["genre"] if m in ("A1", "54E") else R["base"][f"{m}|{p}"]["seeds"])[:, :G]
def gap(m, p): return R["gap"][f"{p}|genre|{m}"]


def study(p):
    s, x, o = R["steer"][f"54E|{p}"], seeds("54E", p), []; L = A(R["land"][f"54E|{p}"]["test"])[:, :, :G]; mu = {m: seeds(m, p).mean(0) for m in DONE}; ix = {n: PR.index(n) for n in ("R", "U1", "U2", "centroid")}
    for g in range(G):
        top = max(COMP, key=lambda m: mu[m][g]); topS = max(COMP + ["SimCLR"], key=lambda m: mu[m][g]); d = gap(top, p); win = lambda c, q: all(gap(m, p)[q][g] if q != "mean" else gap(m, p)["mean"][g] > 0 for m in c); a, b = (v == "yes" for v in s["verdict"][g])      # noqa: E731
        o.append(dict(genre=CL[g], films=int(R["positives_test"][g]), means={m: float(mu[m][g]) for m in DONE}, sds={m: float(seeds(m, p)[:, g].std(ddof=1)) for m in DONE}, seeds={m: seeds(m, p)[:, g].tolist() for m in DONE}, at={n: float(L[:, i, g].mean()) for n, i in ix.items()}, best=[PR[i] for i in s["best"][g]], v1=PR[s["v1"][g]], regional=PR[s["regional"][g]], f1=float(x[:, g].mean()),
                      span=float(M(s["span"][g])), span_seeds=s["span"][g], span_ci=s["span_ci"][g], rho=s["rho"][g], state=s["state"][g], steering=s["verdict"][g][0], preference=s["verdict"][g][1], A=a, B=b, strongest=top, diff=d["mean"][g], ci=d["ci"][g], diff_seeds=d["seeds"][g], holm=d["holm"][g], word=d["word"][g],
                      rank=1 + sum(mu[m][g] > x[:, g].mean() for m in COMP), rank_simclr=1 + sum(mu[m][g] > x[:, g].mean() for m in COMP + ["SimCLR"]), strongest_simclr=topS, FC=win(("factorcl", "comm"), "mean"), FC_sup=win(("factorcl", "comm"), "supported"), ALL=win(COMP, "mean"), ALL_sup=win(COMP, "supported"), ALLS=win(COMP + ["SimCLR"], "mean"), ALLS_sup=win(COMP + ["SimCLR"], "supported"), sup=[m for m in COMP + ["SimCLR"] if gap(m, p)["supported"][g]], worse=[m for m in COMP + ["SimCLR"] if gap(m, p)["worse"][g]], beats=[m for m in COMP + ["SimCLR"] if gap(m, p)["mean"][g] > 0], gain_centroid=s["gain"]["genre-centroid"]["mean"][g]))
    return o


S = {n: study(p) for n, p in PROT.items()}; OUT = dict(completed=DONE, pending=[m for m in ROW if m not in DONE], partial={m: len(R["base"][f"{m}|R0|f1"]["seeds"]) for m in HAVE if not full(m)}, study=S)
# do genres choose different regions? distance between choices of different genres against the same genre in different seeds; permutation of the genres inside each seed
XYZ = np.array([(1 / 3,) * 3 if n == "centroid" else dict(R=(1, 0, 0), U1=(0, 1, 0), U2=(0, 0, 1)).get(n) or [float(v) / 100 for v in n.split("/")] for n in PR]); DI = .5 * np.abs(XYZ[:, None] - XYZ[None]).sum(2)      # distance of Exp69


def differ(use, p, B=5000):
    b = A(R["steer"][f"54E|{p}"]["best"])[use]; n = len(b); k = b.shape[1]; f = lambda b: M([DI[b[g, i], b[g, j]] for g in range(n) for i in range(k) for j in range(i)]); w = f(b); r = np.random.default_rng(0); nul = A([f(np.stack([r.permutation(b[:, j]) for j in range(k)], 1)) for _ in range(B)]); bt = M([DI[b[g, i], b[h, j]] for g in range(n) for h in range(n) if g != h for i in range(k) for j in range(k) if i != j]); return dict(within=float(w), between=float(bt), p=float((1 + (nul <= w + 1e-12).sum()) / (B + 1)), n=n)


OUT["differ"] = {n: {k: differ([g for g in range(G) if q(S[n][g])], p) for k, q in (("all", lambda o: True), ("A and B", lambda o: o["A"] and o["B"]), ("highest mean", lambda o: o["ALL"])) if sum(q(o) for o in S[n]) > 1} for n, p in PROT.items()}
if __name__ == "__main__": json.dump(OUT, open(os.path.join(H, "tables", "genre95.json"), "w"), indent=0, default=lambda v: v.item())      # noqa: E701
if __name__ == "__main__":
    print("completed", DONE, "pending", OUT["pending"], OUT["partial"])
    for n, o in S.items():
        N = lambda q: [f"{v['genre']}" for v in o if q(v)]; print(f"\n## {n}\nbeats CoMM", len(N(lambda v: 'comm' in v['beats'])), "FactorCL", len(N(lambda v: 'factorcl' in v['beats'])), "| highest (external)", N(lambda v: v["ALL"]), "| with SimCLR", N(lambda v: v["ALLS"]), "| supported vs all", N(lambda v: v["ALL_sup"]), "\nA&B", N(lambda v: v["A"] and v["B"]), "\nA", len(N(lambda v: v["A"])), "B", len(N(lambda v: v["B"])), "\nA&B&FC", N(lambda v: v["A"] and v["B"] and v["FC"]), "sup", N(lambda v: v["A"] and v["B"] and v["FC_sup"]), "| FC sup", N(lambda v: v["FC_sup"]), "\nA&B&ALL", N(lambda v: v["A"] and v["B"] and v["ALL"]), "with SimCLR", N(lambda v: v["A"] and v["B"] and v["ALLS"]), "\nworse", {v["genre"]: [NM[m] for m in v["worse"]] for v in o if v["worse"]}, "\ndiffer", OUT["differ"][n])      # noqa: E731
    print("\n" + " | ".join(["genre", "n"] + [NM[m] for m in DONE]))
    for v in S["F1, released probe"]: print(v["genre"], v["films"], *[f"{v['means'][m]:.1f}±{v['sds'][m]:.1f}" for m in DONE])      # noqa: E701
    print()
    for v in S["F1, released probe"]: print(v["genre"], "|", *[f"{v['at'][k]:.1f}" for k in ("R", "U1", "U2", "centroid")], "|", *v["best"], "| V1", v["v1"], "reg", v["regional"], f"| {v['f1']:.1f} span {v['span']:.1f} [{v['span_ci'][0]:.1f},{v['span_ci'][1]:.1f}] rho {v['rho']:.2f} {v['state']} {v['steering']}/{v['preference']} | {NM[v['strongest']]} {v['diff']:+.1f} [{v['ci'][0]:.1f},{v['ci'][1]:.1f}] {v['word']} | SimCLR-inclusive top {NM[v['strongest_simclr']]}")      # noqa: E701
