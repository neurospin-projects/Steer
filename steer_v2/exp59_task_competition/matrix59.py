"""Exp59: does MOSEI have competing tasks? Task x specialist matrix, fixed representation (no choice of representation; only C by cross-validation inside the labelled rows).
Rule, fixed before computing these tables: a task PREFERS a specialist (shared, vision, text) if it beats both others by at least 1 point with 95 % paired intervals above 0 (videos resampled). MOSEI has competing tasks if two tasks prefer different specialists.   python3 matrix59.py"""
import os, sys      # noqa: E401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "exp58_realdata_steer")); from analyze58 import Cells      # noqa: E402
S = Cells("mosei_multitask"); T = ["happy", "sad", "anger", "disgust", "fear", "surprise", "sentiment"]; o = []; LOW, ALL = (.05, .1), (1.,)
def e(m, rep, fr): return S.end(m, fr, reps=(rep,))
def dif(a, b, t): x = 100 * (S.bal(a[t], t) - S.bal(b[t], t)); return x, *(100 * np.quantile(S.bal(a[t], t, S.W) - S.bal(b[t], t, S.W), [.025, .975]))
def table(title, cols, spec, fr):
    E = {n: e(m, r, fr) for n, (m, r) in cols.items()}; o.extend(["", f"### {title}", "| task | " + " | ".join(cols) + " | preferred | margin over the second (95 % interval) |", "|" + "---|" * (len(cols) + 3)]); wins = {}
    for n in T + ["mean"]:
        if n == "mean": o.append("| **mean** | " + " | ".join(f"{S.value(E[c]):.1f}" for c in cols) + " | | |"); continue      # noqa: E701
        t = S.tasks.index(n); v = {c: 100 * S.bal(E[c][t], t) for c in cols}; r = sorted(spec, key=lambda c: -v[c]); x = [dif(E[r[0]], E[c], t) for c in r[1:]]; ok = all(d >= 1 and lo > 0 for d, lo, _ in x); wins[n] = r[0] if ok else None
        o.append(f"| {n} | " + " | ".join(f"{v[c]:.1f}" for c in cols) + f" | {r[0] if ok else 'none'} | {r[0]} - {r[1]}: {x[0][0]:+.1f} ({x[0][1]:+.1f}, {x[0][2]:+.1f}) |")
    w = {x for x in wins.values() if x}; o.append(f"\nDifferent preferred specialists: {sorted(w) or 'none'} -> competing tasks: **{'yes' if len(w) > 1 else 'no'}**")
def pair(title, a, b, fr):
    A, B = e(*a, fr), e(*b, fr); o.append(f"| {title} | " + " | ".join("{:+.1f} ({:+.1f}, {:+.1f})".format(*dif(A, B, S.tasks.index(n))) for n in T) + f" | {S.diff(A, B)} |")
mm = {"shared": ("shared_controlled", "enc"), "vision": ("vision_mm", "enc"), "text": ("text_mm", "enc"), "joint": ("joint", "enc"), "vision + text": ("unique_mm", "enc"), "untrained": ("untrained", "enc"), "raw": ("raw", "cat")}
sh = {"shared, vision side": ("shared_controlled", "h1"), "shared, text side": ("shared_controlled", "h2"), "vision": ("vision", "h1"), "text": ("text", "h2"), "joint, vision side": ("joint", "h1"), "joint, text side": ("joint", "h2"), "untrained vision": ("untrained", "h1"), "untrained text": ("untrained", "h2"), "raw vision": ("raw", "m1"), "raw text": ("raw", "m2")}
for lab, fr in (("5 and 10 % labels", LOW), ("100 % labels", ALL)):
    table(f"Individual modalities, one encoder of 40 dimensions, {lab}", sh, ("shared, vision side", "shared, text side", "vision", "text"), fr); table(f"Matched multimodal, both encoders, 80 dimensions, {lab}", mm, ("shared", "vision", "text"), fr)
    o.extend(["", f"### Direct comparisons, {lab}", "| difference | " + " | ".join(T) + " | mean |", "|" + "---|" * (len(T) + 2)])
    for t, a, b in (("vision encoder: vision - shared", sh["vision"], sh["shared, vision side"]), ("text encoder: text - shared", sh["text"], sh["shared, text side"]), ("multimodal: (vision + text) - shared", mm["vision + text"], mm["shared"]), ("multimodal: (vision + text) - joint", mm["vision + text"], mm["joint"]), ("multimodal: shared - joint", mm["shared"], mm["joint"]), ("adding vision: (vision + text) - text encoder alone", mm["vision + text"], sh["text"])): pair(t, a, b, fr)      # noqa: E701
print("\n".join(o)); open(os.path.join(HERE, "tables", "matrix_mosei.md"), "w").write("\n".join(o).strip() + "\n")
