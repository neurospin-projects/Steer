"""Exp69 report: text of report_text.md with the generated tables inserted at <<…>>.   python3 report69.py"""
import os, re      # noqa: E401
import lib69 as K
T = lambda n: open(os.path.join(K.H, "tables", n + ".md")).read(); OUT = "EXP69_report_selecting_a_preference_works_on_TriFeature_on_real_data_spans_are_stable_only_on_MMIMDb_and_bring_no_gain_per_task.md"      # noqa: E731
row = lambda s: s.startswith("|") and not s.startswith("|---")      # noqa: E731


def merged(name, cols, model, lab):
    """one table for all datasets from the sections '## dataset, model, labels'"""
    o = []; hd = None
    for sec in T(name).split("\n## ")[1:]:
        h, _, body = sec.partition("\n"); m = re.fullmatch(rf"(.*), {model}, {re.escape(lab)}", h)
        if m:
            r = [[c.strip() for c in x.strip("|").split("|")] for x in body.splitlines() if row(x)]; hd = [r[0][c] for c in cols]; o += [[m[1]] + [q[c] for c in cols] for q in r[1:]]
    return "\n".join(["| " + " | ".join(x) + " |" for x in [["Dataset"] + hd, ["---"] * (len(hd) + 1)] + o])


F = {"verdicts": lambda: "\n".join(x for x in T("exp69_verdicts").splitlines() if x.startswith("|")), "regions": lambda: merged("exp69_regions", range(8), "54E", "5-10 %"), "seeds": lambda: merged("exp69_seeds", (0, 1, 2, 3, 4, 5, 6), "54E", "5-10 %"), "tri": lambda: T("exp69_trifeature_both_test_sets").split("\n\n", 1)[1], "control": lambda: "\n".join(x for x in T("exp69_control_head_choice").split("## Tri")[0].splitlines() if x.startswith("|"))}
s = open(os.path.join(K.H, "report_text.md")).read(); s = re.sub(r"<<(\w+)>>", lambda m: F[m[1]](), s); open(os.path.join(K.H, OUT), "w").write(s); print(OUT, len(s))
