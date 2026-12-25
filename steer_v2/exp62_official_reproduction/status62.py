"""One line per finished official run.   python3 status62.py [runs folder]"""
import glob
import json
import os
import sys

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "exp62", "runs")
for f in sorted(glob.glob(os.path.join(R, "*", "*", "result.json"))):
    r = json.load(open(f)); t, u = r["trained"], r["untrained"]; c = r["method"] == "comm"; v = lambda q: 100 * q["acc1"] if c else q["accuracy"]      # noqa: E731
    print(f"{r['dataset']:8s} {os.path.basename(os.path.dirname(f)):28s} trained {v(t):5.1f}  untrained {v(u):5.1f}  " + (f"balanced (CoMM probe), best epoch on test {100 * r['best_epoch_on_test']:.1f}" if c else f"balanced {t['balanced']:5.1f}  larger class {t['larger_class']:.1f}  answers positive {t['predicted_positive']:.0f} %") + f"  {r.get('train_minutes', r.get('minutes')):.1f} min")
