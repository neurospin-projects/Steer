"""Collect exp02 <arch>/summary.json files into one table (summary.txt + summary.json).

    python steer_v2/exp02_architecture_audit/summarize.py <icml_outputs/exp02_architecture_audit/<date>_<tag>>
"""

import json
import sys
from pathlib import Path

FACTORS = ("shape", "deformation", "texture")
ORDER = ("alexnet", "smallcnn", "resnet18", "mlp")

root = Path(sys.argv[1])
summ = {p.parent.name: json.load(open(p)) for p in sorted(root.glob("*/summary.json"))}
diag = {p.parent.name: json.load(open(p)) for p in sorted(root.glob("*/diagnostics.json"))}
archs = [a for a in ORDER if a in summ] + [a for a in summ if a not in ORDER]
lines = []
for k in sorted({key.split("/")[0] for s in summ.values() for key in s}, reverse=True):
    lines += ["", f"== {'full supervision' if k == 'k0' else k[1:] + '-shot'}   mean +- sd(seeds)   [chance]"]
    lines.append(f"{'arch':9s}{'rep':7s}" + "".join(f"{f:>18s}" for f in FACTORS))
    for arch in archs:
        for rep in ("m1", "m2", "concat"):
            cells = [summ[arch].get(f"{k}/{f}/{rep}") for f in FACTORS]
            lines.append(f"{arch:9s}{rep:7s}" + "".join(
                f"{c['mean']*100:10.2f} +-{c['sd_seeds']*100:5.2f}" if c else f"{'-':>18s}" for c in cells))
    any_arch = summ[archs[0]]
    lines.append(f"{'chance':16s}" + "".join(f"{any_arch[f'{k}/{f}/m1']['chance']*100:18.2f}" for f in FACTORS))
lines += ["", "params / eff-rank(test, m1, m2), mean over seeds"]
for arch in archs:
    d = diag.get(arch, [])
    if d:
        lines.append(f"{arch:9s}{d[0]['n_params']:>12,}   {sum(x['eff_rank_m1'] for x in d)/len(d):6.1f}  {sum(x['eff_rank_m2'] for x in d)/len(d):6.1f}")
open(root / "summary.txt", "w").write("\n".join(lines) + "\n")
json.dump(summ, open(root / "summary.json", "w"), indent=2)
print("\n".join(lines))
