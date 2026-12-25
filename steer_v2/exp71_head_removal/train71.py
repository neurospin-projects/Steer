"""Exp71, prepared, NOT launched. Trifeature only: the head penalties do not exist in the trainer of the real datasets.
    python3 train71.py --to heads|adapters --seed 42 [--branch …]        -> icml_outputs/checkpoints/steer_exp50_h71heads_54B_s42   (54B without the encoder penalty = C1 with the new destination)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); [sys.path.insert(0, os.path.join(HERE, "..", q)) for q in ("steer_exp50", "steer_exp54")]; i = sys.argv.index("--to"); to = sys.argv[i + 1]; del sys.argv[i:i + 2]
import iso71      # noqa: E402
import train54 as S      # noqa: E402

iso71.install(S, to); sys.argv += ["--config", "54B", "--no-encoder", "--tag", f"_h71{to}"]; S.main()
