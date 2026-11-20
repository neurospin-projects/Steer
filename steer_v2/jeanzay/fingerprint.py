"""Fingerprint the V1 code that STEER V2 Experiment 1 depends on, without importing it.

Parses the files with ast and hashes the exact source of every object the
experiment uses, so a Jean-Zay checkout can be compared with the local one even
when unrelated parts of benchmark.py differ.

    python3 steer_v2/jeanzay/fingerprint.py                 # print
    python3 steer_v2/jeanzay/fingerprint.py --write F.json  # save the reference
    python3 steer_v2/jeanzay/fingerprint.py --check F.json  # compare, exit 1 on mismatch
"""

import argparse
import ast
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.environ.get(
    "STEER_V1_ROOT", os.path.join(os.path.dirname(__file__), "..", "..")))

# file -> names (functions, classes, or module-level assignments)
NEEDED = {
    "pareto_ssl/benchmark.py": ["_probe", "_kshot_subsample"],
    "pareto_ssl/networks.py": ["AlexNetEncoder"],
    "pareto_ssl/datasets.py": ["PairProbeDataset", "TASKS", "N_TRAIN", "N_TEST",
                               "_NORM", "_EVAL", "_remap", "PAIR", "set_pair",
                               "pair_path_keys"],
}


def fingerprints(root):
    out = {}
    for rel, names in NEEDED.items():
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            for n in names:
                out[f"{rel}:{n}"] = "MISSING_FILE"
            continue
        src = open(path).read()
        tree = ast.parse(src)
        found = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                found[node.name] = node
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        found[t.id] = node
        for n in names:
            node = found.get(n)
            if node is None:
                out[f"{rel}:{n}"] = "MISSING"
            else:
                seg = ast.get_source_segment(src, node)
                out[f"{rel}:{n}"] = hashlib.sha256(seg.encode()).hexdigest()[:16]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write")
    ap.add_argument("--check")
    a = ap.parse_args()
    fp = fingerprints(ROOT)
    if a.write:
        json.dump(fp, open(a.write, "w"), indent=2)
        print(f"wrote {len(fp)} fingerprints to {a.write}")
    elif a.check:
        ref = json.load(open(a.check))
        bad = [k for k in ref if fp.get(k) != ref[k]]
        for k in ref:
            print(f"  {'OK  ' if k not in bad else 'DIFF'} {k}  {fp.get(k)}  (ref {ref[k]})")
        if bad:
            print(f"FAIL: {len(bad)} object(s) differ from the local reference")
            sys.exit(1)
        print("OK: all V1 objects used by exp01 match the local reference")
    else:
        for k, v in fp.items():
            print(f"{v}  {k}")


if __name__ == "__main__":
    main()
