"""evaluation of steer_exp50 at intermediate preferences of the edges R-U1 and R-U2 (selective steering, protocol STEER_EXP54 section 6).   python3 eval54.py --run <run> --out <folder>"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "steer_exp50"))
import eval50 as V                                                 # noqa: E402

G = (.1, .25, .4, .5, .6, .75, .9); P = {k: V.PTS[k] for k in ("C", "R", "U1", "U2")} | {f"E1_{g}": (1 - g, g, 0.) for g in G} | {f"E2_{g}": (1 - g, 0., g) for g in G}      # E<encoder>_<weight of the unique objective>

if __name__ == "__main__":
    V.PTS.clear(); V.PTS.update(P); V.main()
