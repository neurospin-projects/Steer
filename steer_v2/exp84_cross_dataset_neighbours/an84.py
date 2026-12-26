"""Exp84: tables.   python3 an84.py   -> tables/EXP84_table_*.md, exp84.json"""
import json, os, pickle, sys      # noqa: E401

import numpy as np
import torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "steer_exp50")); import conditional as Q      # noqa: E402,E702
X = os.path.join(H, "..", "..", "icml_outputs", "exp84"); T = os.path.join(H, "tables"); os.makedirs(T, exist_ok=True); SD = (42, 43, 44); dev = "cuda" if torch.cuda.is_available() else "cpu"
SRC = {"tri": ("TriFeature", "tri"), "mm": ("MM-IMDb", "mm"), "own_mosei_multitask": ("MOSEI, ours", "own_mosei"), "F_mosei_multitask": ("MOSEI, FactorCL pipeline", "F_mosei"), "C_mosei_multitask": ("MOSEI, CoMM pipeline", "C_mosei"), "av": ("AV-MNIST", "av")}; g = lambda s, m, d: pickle.load(open(os.path.join(X, f"{s}_{m}_s{d}.pkl"), "rb")); f3 = lambda v, d=3: f"{np.mean(v):.{d}f} ({', '.join(f'{x:.{d}f}' for x in v)})"      # noqa: E731
tab = lambda h, r: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, q)) + " |" for q in r]) + "\n"; OUT = {}      # noqa: E731


def seeds_overlap(D, k):
    """same batches in the three seeds: overlap of the neighbourhoods built from modality k, rescaled so that 0 = unrelated images, 1 = identical"""
    n = len(D[0]["batches"][0]); im = torch.arange(n, device=dev).repeat(2); o = []; gen = torch.Generator(dev).manual_seed(0)
    for t in range(min(12, len(D[0]["R"][k]))):
        P = [Q.neighbours(torch.as_tensor(d["R"][k][t].astype(np.float32), device=dev), im) for d in D]
        for a in range(3):
            for b in range(a): c = float(torch.minimum(P[a], Q.shuffled(P[b], n, gen)).sum(1).mean()); o.append((float(torch.minimum(P[a], P[b]).sum(1).mean()) - c) / (1 - c))      # noqa: E701,E702
    return float(np.mean(o))


R1, R2, R3 = [], [], []
for s, (nm, js) in SRC.items():
    J = json.load(open(os.path.join(H, "..", "exp78_consolidation", "tables", "json", js + ".json")))["budgets"]["all"]["models"]["54E"]; sp = np.array(J["span"]); rho = np.array(J["rho"], float)
    for m in ("P", "A1", "54E"):
        D = [g(s, m, d) for d in SD]; assert all(np.array_equal(D[0]["batches"][0], d["batches"][0]) for d in D); ce = 0 if m == "P" else 15; q = lambda d, k, st="ordinary": d["per_batch"][(st, *k) if isinstance(k, tuple) else (st, k)]; bv = lambda d, k, w="W", st="ordinary": 1 - q(d, (w, k), st)[:, ce] / q(d, ("V", k), st)[:, ce]; resc = lambda a, b: (a - b) / (1 - b); rec = dict(batch=len(D[0]["batches"][0]))      # noqa: E731
        sl = ("same length", "W", 1) in D[0]["per_batch"] and s not in ("av",)
        for k in (1, 2):
            b = [bv(d, k) for d in D]; rec[f"bv{k}"] = [float(v.mean()) for v in b]; rec[f"rand{k}"] = [float(bv(d, k, "W random").mean()) for d in D]; rec[f"snr{k}"] = [float(v.mean() / v.std(ddof=1)) for v in b]; rec[f"len{k}"] = [float(bv(d, k, "W", "same length").mean()) for d in D] if sl else None; rec[f"seed{k}"] = seeds_overlap(D, k); rec[f"views{k}"] = float(np.mean([resc(q(d, "overlap two views").mean(0)[k - 1], q(d, "overlap two views, random").mean(0)[k - 1]) for d in D])); rec[f"erank{k}"] = float(np.mean([d["geometry"][k]["erank"][ce] for d in D])); rec[f"var{k}"] = float(np.mean([d["geometry"][k]["var_h"][ce] for d in D]))
            G = {v: [x["gradient"][k, v]["learned"]["between_batches"] for x in D] for v in "CRU" if (k, v) in D[0]["gradient"]}; rec[f"grad{k}"] = {v: [float(y) for y in z] for v, z in G.items()}
        rec["mod"] = float(np.mean([resc(q(d, "overlap modalities").mean(), q(d, "overlap modalities, random").mean()) for d in D])); rec["top1"] = [float(q(d, "retrieval top-1").mean()) for d in D]; rec["top1_len"] = [float(q(d, "retrieval top-1", "same length").mean()) for d in D] if sl else None
        if m == "54E": rec["pref_range"] = [[float(z.min()), float(z.max())] for k in (1, 2) for z in [np.mean([(1 - q(d, ("W", k)).mean(0) / q(d, ("V", k)).mean(0)) for d in D], 0)]]; rec["span"] = sp.mean(-1).tolist() if sp.ndim > 1 else sp.tolist(); rec["rho"] = rho.tolist()      # noqa: E701,E702
        OUT[f"{s}|{m}"] = rec; N = rec["batch"]
        R1.append([nm, m, *[f3(rec[f"bv{k}"]) for k in (1, 2)], *[f"{np.mean(rec[f'rand{k}']):.3f}" for k in (1, 2)], *[f"{np.mean(rec[f'snr{k}']):.1f}" for k in (1, 2)], *[f"{np.mean(list(rec[f'grad{k}'].values())):.2f} ({min(map(min, rec[f'grad{k}'].values())):.2f} to {max(map(max, rec[f'grad{k}'].values())):.2f})" for k in (1, 2)]])
        R2.append([nm, m, N, f"{np.mean(rec['top1']):.1f} (chance {100 / N:.1f})", *[f"{rec[f'seed{k}']:.2f}" for k in (1, 2)], *[f"{rec[f'views{k}']:.2f}" for k in (1, 2)], f"{rec['mod']:.2f}", *[f"{rec[f'erank{k}']:.0f}" for k in (1, 2)], *[f"{rec[f'var{k}']:.2f}" for k in (1, 2)]])
        if sl: R3.append([nm, m, f"{np.mean(rec['top1']):.1f}", f"{np.mean(rec['top1_len']):.1f}", *[x for k in (1, 2) for x in (f"{np.mean(rec[f'bv{k}']):.3f}", f"{np.mean(rec[f'len{k}']):.3f}")], *[f"{np.mean([q(d, ('length difference, neighbours over random', k)).mean() for d in D]):.2f}" for k in (1, 2)]])      # noqa: E701
w = lambda n, t, b: open(os.path.join(T, f"EXP84_table_{n}.md"), "w").write(f"# Exp84: {t}\n\n{b}")      # noqa: E731
w("1_explained_share_and_gradient", "how much does the other modality explain, and is the gradient stable?", "Centroid, held-out pairs, three seeds. B/V: share of the kernel variance explained by the learned neighbours. Random: same weights of another image. Signal / noise: mean over standard deviation across batches. Gradient: cosine of the gradient of W/V on the encoder between two batches (at R and at the own U; P at its only point): mean and range.\n\n" + tab(["Dataset", "Model", "B/V, encoder 1", "B/V, encoder 2", "Random 1", "Random 2", "Signal / noise 1", "2", "Gradient between batches 1", "2"], R1))
w("2_neighbour_reliability", "label-free reliability of the neighbourhoods", "Overlaps rescaled: 0 = unrelated images, 1 = identical neighbourhoods. Proxies, not recovery of a shared factor.\n\n" + tab(["Dataset", "Model", "Pairs per batch", "Retrieval top-1, %", "Overlap between seeds, reference 1", "2", "Between two views 1", "2", "Between modalities", "Effective rank 1", "2", "Variance of h 1", "2"], R2))
w("3_sequence_length", "control of sequence length", "Same length: batches made of samples of similar length. Last columns: difference of log length between neighbours, divided by that of random pairs (1 = no relation).\n\n" + tab(["Dataset", "Model", "Top-1", "Top-1, same length", "B/V 1", "B/V 1, same length", "B/V 2", "B/V 2, same length", "Length difference, encoder 1", "2"], R3))
rows = [[nm, f"{np.mean([np.mean(OUT[f'{s}|A1'][f'bv{k}']) for k in (1, 2)]):.3f}", f"{np.mean([np.mean(OUT[f'{s}|A1'][f'len{k}']) for k in (1, 2)]):.3f}" if OUT[f"{s}|A1"]["len1"] else "–", f"{np.mean([list(OUT[f'{s}|A1'][f'grad{k}'].values()) for k in (1, 2)]):.2f}", f"{np.mean(OUT[f'{s}|54E']['span']):.1f} ({min(OUT[f'{s}|54E']['span']):.1f} to {max(OUT[f'{s}|54E']['span']):.1f})", f"{np.nanmean(OUT[f'{s}|54E']['rho']):.2f}", "; ".join(f"{a:.2f} to {b:.2f}" for a, b in OUT[f"{s}|54E"]["pref_range"])] for s, (nm, _) in SRC.items()]
w("4_reliability_and_steering", "reliability next to steering", "A1: state without the penalty. Span and rank correlation of 54E: Exp78, four heads, 100 % of the labels, mean over the tasks (range); units differ between datasets. Six rows, four datasets: no test and no causal claim.\n\n" + tab(["Dataset", "B/V in A1", "B/V in A1, same length", "Gradient agreement in A1", "Span of 54E", "Rank correlation between seeds", "B/V of 54E over the 16 preferences, encoder 1; 2"], rows)); R5 = []
for s in ("tri", "av"):
    for m in ("P", "A1", "54E"):
        D = [g(s, m, d) for d in SD]; c = 0 if m == "P" else 15; z = lambda k, q: [float((1 - d["per_batch"]["ordinary", q, k][:, c] / d["per_batch"]["ordinary", "V", k][:, c]).mean()) for d in D]; pu = lambda k, q="purity": float(np.mean([np.mean(d["per_batch"]["ordinary", q, k]) for d in D])); R5 += [[SRC[s][0], m, k, f"{pu(k):.3f}", f"{pu(k, 'purity random'):.3f}", f3(z(k, "W label")), f3(z(k, "W"))] for k in (1, 2)]; OUT[f"{s}|{m}"]["label"] = {k: dict(purity=pu(k), chance=pu(k, "purity random"), bv=z(k, "W label")) for k in (1, 2)}      # noqa: E731
w("5_same_label_neighbours", "neighbours with the same label", "TriFeature: shape. AV-MNIST: the digit (on AV-MNIST the image and the sound of a pair show the same digit in 44 % of the pairs only, Exp72). Purity: weight of the learned neighbours on images with the same label.\n\n" + tab(["Dataset", "Model", "Encoder", "Purity, learned", "Purity, random", "B/V, neighbours with the same label", "B/V, learned neighbours"], R5)); json.dump(OUT, open(os.path.join(T, "exp84.json"), "w"), indent=1); print(open(os.path.join(T, "EXP84_table_4_reliability_and_steering.md")).read()); print("\n".join(open(os.path.join(T, "EXP84_table_2_neighbour_reliability.md")).read().split("\n")[4:]))
