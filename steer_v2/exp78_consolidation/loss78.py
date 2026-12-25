"""Exp74's own gain and damage at each vertex for A1, 54E, Exp70, Exp71: analyze74.py with a longer list of models and its own output folder.   python3 loss78.py      -> tables/losses/"""
import os
import sys

H = os.path.dirname(os.path.abspath(__file__)); f = os.path.join(H, "..", "exp74_heldout_losses", "analyze74.py"); s = open(f).read(); i = s.index("R, J = [], {}"); j = s.index("lk = [["); s = s[:j] + "\n" + s[s.index("for q in rows: print("):].split("\n")[0] + "\n"
for a, b in (('for m in ("54E", "A1"):', 'for m in ("A1", "54E", "E70", "E71"):'), ('T = os.path.join(H, "tables")', f'T = {os.path.join(H, "tables", "losses")!r}'), ("R, J = [], {}", 'SRC = SRC[:2]; R, J = [], {}')):
    assert s.count(a) == 1, a; s = s.replace(a, b)      # noqa: E702
exec(compile(s, f, "exec"), {"__name__": "__main__", "__file__": f})
