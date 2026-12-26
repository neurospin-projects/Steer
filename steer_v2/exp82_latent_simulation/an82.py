"""Exp82: tables.   python3 an82.py   -> tables/EXP82_table_*.md"""
import json, os      # noqa: E401
H = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(H, "tables"); os.makedirs(T, exist_ok=True); D = json.load(open(os.path.join(H, "..", "..", "icml_outputs", "exp82", "sim82.json")))
VAR = {"1": "share", "2": "share", "3": "noise", "4": "d", "5": "rsu", "6": "ruu", "7": "share", "8": "inter"}; KN = {"linear": "Linear", "gauss": "Gaussian", "poly2": "Squared", "combo": "Composite"}
rows, sec = [], []
for name, L in D.items():
    v = VAR.get(name.split()[0]) or {"10 fraction": "frac", "10 n, fixed fraction": "n", "10 n, 8 neighbours": "n", "10 dimension": "dim"}[name]
    for c in L:
        x = c["cfg"][v]; pr = c.get("linear_share_given_reference"); rows.append([name.split(" ", 1)[1], v, f"{x:.4g}", "–" if pr is None else f"{pr:.3f}", *[f"{c['res'][k]['share']:.3f} / {c['res'][k]['est_share']:.3f} ± {c['res'][k]['sd']:.3f}" for k in KN]]); q = c["res"]["combo"]; sec.append([name.split(" ", 1)[1], f"{x:.4g}", f"{q['share']:.3f}", f"{q['unique']:.3f}", f"{1 - q['share'] - q['unique']:+.3f}", f"{q['V']:.3f}", f"{q['est_V']:.3f}", f"{q['W']:.3f}", f"{q['est_W']:.3f}", f"{q['abs_err']:.3f}"])
tab = lambda h, r: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(q) + " |" for q in r]) + "\n"      # noqa: E731
open(os.path.join(T, "EXP82_table_1_true_and_estimated_shared_share.md"), "w").write("# Exp82: true and estimated shared share B/V\n\nLatent variables with known generators, 200 repetitions. Each cell: true share of S in the kernel space / estimate ± SD over repetitions. n = pairs of the batch; frac = effective neighbours / other pairs. Column 4: share of the variance explained by the reference in the population, linear kernel, when it is known in closed form.\n\n" + tab(["Study", "Parameter", "Value", "Given the reference", *KN.values()], rows))
open(os.path.join(T, "EXP82_table_2_composite_kernel_terms.md"), "w").write("# Exp82: composite kernel, all terms\n\nShared: B_S/V. Unique: V_U/V (share explained by U1 alone). Remainder: interaction (negative when S and U1 are correlated and the two shares overlap).\n\n" + tab(["Study", "Value", "Shared", "Unique", "1 - shared - unique", "V", "V est.", "W", "W est.", "Mean abs. error of B/V"], sec)); print(len(rows))
