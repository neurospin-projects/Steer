"""Exp64 part C: compact table from tables/shortcut_<family>_<dataset>.json (mean over seeds, vision to text).   python3 shortcut_table64.py [C_sarcasm ...]"""
import glob, json, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); names = sys.argv[1:] or sorted(os.path.basename(p)[9:-5] for p in glob.glob(os.path.join(H, "tables", "shortcut_*.json")))


def mean(xs):
    xs = [x for x in xs if x is not None]; return f"{np.mean(xs):.2f}" if xs else "–"


for n in names:
    J = json.load(open(os.path.join(H, "tables", f"shortcut_{n}.json"))); G = {}
    for k, v in J.items(): a = k.split("@"); G.setdefault((a[0], a[-1]), []).append(v)      # noqa: E701,E702
    print(f"\n## {n}\n\n| Model | Preference | Seeds | Length R2 vision | Length R2 text | Loss, true pairs | Chance | Length share of the gain | Content gain | Top-1, random candidates | Top-1, same length | chance |\n|" + "---|" * 12)
    for (m, p), L in G.items():
        s = [(x.get("shared") or {}).get("vision_to_text") or {} for x in L]; g = lambda *q: mean([__import__("functools").reduce(lambda d, i: d.get(i) if isinstance(d, dict) else None, q, x) for x in s])      # noqa: E731
        print(f"| {m} | {p} | {len(L)} | {mean([x['length'].get('h1') for x in L])} | {mean([x['length'].get('h2') for x in L])} | {g('losses', 'true')} | {g('chance_loss')} | {g('length_share')} | {g('content_gain', 'value')} | {g('random', 'top1')} | {g('equal', 'top1')} | {g('random', 'chance_top1')} |")
