"""Exp47 Step B tables and prespecified verdicts (EXP47B_protocol_*.md).   python3 steer_v2/exp47b_bottleneck/analyze47b.py [--dir <eval dir>]"""
import argparse
import glob
import json
import os

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
CH = {"R": 1 / 15, "U1": .1, "U2": .1}; H = {"R": "h1", "U1": "h1", "U2": "h2"}
HEADS = {"r1": ("R", "U1"), "r2": ("R", "U2"), "u1": ("U1", "R"), "u2": ("U2", "R")}
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(P, "icml_outputs", "jeanzay", "exp47b_bottleneck", "eval")); a = ap.parse_args()
D = {}
for f in glob.glob(os.path.join(a.dir, "*_off_*.json")):
    d = json.load(open(f)); D[d["sigma"], d["lam"], d["seed"]] = d
seeds = sorted({k[2] for k in D}); key = lambda s: f"{s:g}"        # noqa: E731


def pt(sig, lam, seed, ev):
    return D[sig, lam, seed]["points"][lam][key(ev)]


def acc(sig, lam, seed, ev, r, f, k, t="heldout"):
    return pt(sig, lam, seed, ev)["probes"][f"{r}|{f}|{k}"][t]


def bits(sig, lam, seed, ev, r, f, t="heldout"):
    return max(pt(sig, lam, seed, ev)["probes"][f"{r}|{f}|{k}"][f"bits_{t}"] for k in ("linear", "mlp"))


L = ["# EXP47B tables: factor-only positives and a Gaussian channel on h", "", "Held-out 3000 [test 200]. Refitted probes. Bits = larger decoder lower bound (linear, MLP).",
     f"Evaluated runs: {len(D)} of {12 * max(1, len(seeds))}; seeds {seeds}.", ""]
V = {}
for sd in seeds:
    for sig in sorted({k[0] for k in D if k[2] == sd}):
        have = [l for l in ("R", "U1", "U2", "C") if (sig, l, sd) in D]; L += [f"## Trained with sigma {sig}, seed {sd}", ""]
        for ev in ((0.0, 0.25, 0.35) if sig == 0 else (sig, 0.0)):
            nm = "clean" if ev == 0 else f"noise {ev}"
            L += [f"### {nm}", "", "| model | rep | " + " | ".join(f"{f} {k}" for f in ("shape", "own unique") for k in ("linear", "MLP", "bits")) + " | erank | mean cos |", "|---|---|" + "---|" * 8]
            for l in have:
                d = D[sig, l, sd]; q = pt(sig, l, sd, ev)
                for r in d["reps"]:
                    u = "U" + r[1]; c = [f"{100 * acc(sig, l, sd, ev, r, f, k):.0f} [{100 * acc(sig, l, sd, ev, r, f, k, 'test'):.0f}]" if k != "b" else f"{bits(sig, l, sd, ev, r, f):.2f} [{bits(sig, l, sd, ev, r, f, 'test'):.2f}]"
                                         for f in ("R", u) for k in ("linear", "mlp", "b")]
                    L.append(f"| {l} | {r} | " + " | ".join(c) + f" | {q['geometry'][r]['erank']:.0f} | {q['geometry'][r]['mean_cos']:.2f} |")
            L.append("")
            for l in have:
                q = pt(sig, l, sd, ev)
                if q["retrieval"]:
                    L.append(f"- {l} retrieval r1 -> r2 / r2 -> r1: " + " / ".join(f"R@1 {100 * v['R1']:.1f}, R@10 {100 * v['R10']:.1f}, same shape {100 * v['shapeP1']:.0f}" for v in q["retrieval"].values()))
                L.append(f"- {l} dependence, fresh-critic AUC (HSIC / null): " + ", ".join(f"{k} {v['auc']:.3f} ({v['hsic_ratio']:.1f})" for k, v in q["dependence"].items()))
            L.append("")
        if len(have) < 4:
            L += ["Incomplete: no verdict.", ""]; continue
        evs = (sig,) if sig else (0.25, 0.35)                       # sigma 0 models read through the channel = control for training under noise
        for ev in evs:
            L += [f"### Specialist - centroid, bits on h at noise {ev}" + ("" if sig else " (trained WITHOUT noise: control)"), "", "| factor | specialist | centroid | gain | noise-free reference | kept |", "|---|---|---|---|---|---|"]; ok = {}
            for f, h in list(H.items()) + [("R", "h2")]:
                s, c = bits(sig, f, sd, ev, h, f), bits(sig, "C", sd, ev, h, f); ref = bits(0.0, f, sd, 0.0, h, f) if (0.0, f, sd) in D else float("nan")
                st, ct = bits(sig, f, sd, ev, h, f, "test"), bits(sig, "C", sd, ev, h, f, "test"); L.append(f"| {f}, {h} | {s:.2f} | {c:.2f} | {s - c:+.2f} [{st - ct:+.2f}] | {ref:.2f} | {100 * s / max(ref, 1e-6):.0f} % |")
                if (f, h) != ("R", "h2"):
                    ok[f] = (s - c >= 0.5, f == "R" or s >= 0.8 * ref)
            L.append("")
            if sig:
                V[f"s{sd}_sigma{sig}_specialisation"] = all(x for x, _ in ok.values()); V[f"s{sd}_sigma{sig}_retention"] = all(y for _, y in ok.values()); V[f"s{sd}_sigma{sig}_detail"] = {k: list(map(bool, v)) for k, v in ok.items()}
        if (0.0, "C", sd) not in D:
            continue
        L += ["### Centroid heads: keep the wanted factor, suppress the unwanted one", "", "Retained = above-chance accuracy / that of the clean encoder h of the sigma-0 centroid, minimum over probes for the wanted factor and maximum for the unwanted one.", "",
              "| head | channel | wanted | unwanted | verdict |", "|---|---|---|---|---|"]
        for hd, (w, u) in HEADS.items():
            for ev in ((sig, 0.0) if sig else (0.0,)):
                ret = lambda f, k: (acc(sig, "C", sd, ev, hd, f, k) - CH[f]) / (acc(0.0, "C", sd, 0.0, "h" + hd[1], f, k) - CH[f])      # noqa: E731
                rw, ru = min(ret(w, k) for k in ("linear", "mlp")), max(ret(u, k) for k in ("linear", "mlp")); v = ("kept" if rw >= .8 else "LOST") + ", " + ("suppressed" if ru <= .25 else "NOT suppressed")
                n = "clean" if ev == 0 else f"noise {ev}"; L.append(f"| {hd} | {n} | {w} {rw:.2f} | {u} {ru:.2f} | {v} |"); V[f"s{sd}_sigma{sig}_{hd}_{'clean' if ev == 0 else 'noisy'}"] = bool(rw >= .8 and ru <= .25)
        L.append("")
        if sig:
            V[f"s{sd}_sigma{sig}_PASS"] = V[f"s{sd}_sigma{sig}_specialisation"] and V[f"s{sd}_sigma{sig}_retention"] and all(V[f"s{sd}_sigma{sig}_{h}_noisy"] for h in HEADS)
            V[f"s{sd}_sigma{sig}_removed_in_clean_too"] = all(V[f"s{sd}_sigma{sig}_{h}_clean"] for h in HEADS)
out = os.path.dirname(os.path.abspath(a.dir)); L[4:4] = ["", "**Verdicts:** " + (", ".join(f"{k} = {v}" for k, v in V.items() if k.endswith(("PASS", "specialisation", "retention", "clean_too"))) or "none (incomplete)")]
open(os.path.join(out, "EXP47B_tables.md"), "w").write("\n".join(L) + "\n"); json.dump(V, open(os.path.join(out, "EXP47B_verdicts.json"), "w"), indent=1); print("\n".join(L[:8])); print(json.dumps(V, indent=1))
