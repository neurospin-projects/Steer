"""Table 1 of Exp62: published against reproduced, with the references the papers do not report.   python3 table62.py   -> tables/exp62.md"""
import glob, json, os      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "..", "icml_outputs", "exp62", "runs"); out = []; ms = lambda v: f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else f"{v[0]:.1f}"      # noqa: E731
PUB = {("mosei", "factorcl_ssl"): "74.5 ± 0.1 (74.88)", ("mosei", "factorcl_simclr"): "71.9 ± 0.3 (71.03)", ("mosei", "factorcl_sup"): "77.8 ± 0.3 (77.34)", ("mosei", "comm"): "none (extension)", ("mosi", "factorcl_ssl"): "51.2 ± 1.6 (52.91)", ("mosi", "factorcl_ssl_paperwidth"): "51.2 ± 1.6 (52.91)", ("mosi", "factorcl_simclr"): "47.8 ± 1.8 (46.21)", ("mosi", "factorcl_sup"): "69.1 ± 0.6 (70.69)", ("mosi", "comm"): "67.5 ± 1.3", ("humor", "factorcl_ssl"): "60.5 ± 0.8 (60.50)", ("humor", "factorcl_simclr"): "50.1 ± 1.9 (50.09)", ("humor", "factorcl_sup"): "63.5 ± 0.8 (63.52)", ("humor", "comm"): "63.1 ± 0.65", ("sarcasm", "factorcl_ssl"): "55.8 ± 0.9 (55.80)", ("sarcasm", "factorcl_simclr"): "53.5 ± 2.9 (53.48)", ("sarcasm", "factorcl_sup"): "69.9 ± 1.9 (69.86)", ("sarcasm", "comm"): "63.9 ± 3.0"}
out += ["| Dataset | Method | Published | Reproduced (last epoch) | per seed | Untrained network, same probe | Balanced accuracy | Best epoch on test (oracle) | Constant answer | Runs with a constant answer | Minutes |", "|" + "---|" * 11]
for ds in ("mosei", "mosi", "humor", "sarcasm"):
    for m in ("factorcl_simclr", "factorcl_ssl", "factorcl_ssl_paperwidth", "comm", "factorcl_sup"):
        F = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, ds, m + "_s4?", "result.json")))]
        if not F:
            continue
        c = m == "comm"; v = [100 * r["trained"]["acc1"] if c else r["trained"]["accuracy"] for r in F]; u = [100 * r["untrained"]["acc1"] if c else r["untrained"]["accuracy"] for r in F]; col = "–" if c else f"{sum(r['trained']['predicted_positive'] in (0, 100) or min(r['trained']['predicted_positive'], 100 - r['trained']['predicted_positive']) < .5 for r in F)}/{len(F)}"
        out.append(f"| {ds} | {m} | {PUB[ds, m]} | {ms(v)} | {' / '.join(f'{x:.1f}' for x in v)} | {ms(u)} | {'same' if c else ms([r['trained']['balanced'] for r in F])} | {ms([100 * r['best_epoch_on_test'] for r in F]) if c else '–'} | {'50.0' if c else format(F[0]['trained']['larger_class'], '.1f')} | {col} | {np.mean([r.get('train_minutes', r.get('minutes')) for r in F]):.0f} |")
os.makedirs(os.path.join(H, "tables"), exist_ok=True); open(os.path.join(H, "tables", "exp62.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
