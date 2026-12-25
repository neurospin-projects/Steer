"""Exp70: the encoder penalty of 54E reaches only the preference-conditioned adapters. The trainers are not edited: single expressions of their functions are replaced in memory, and the program stops if an expression is not found exactly once.
1 destination   penalty gradient -> both adapter families of its encoder (each scaled by its preference weight), no longer the base
2 calibration   gamma_i from gradients on the parameters the penalty can move: R adapters at the vertex R, U adapters at the vertex Ui (54E: on the base)
Unchanged: acquisition losses and their exclusive routing, penalty formula, ratio rule, ramp, optimiser, schedule, preferences"""
import inspect

ADAPTERS = 'if any(s in n for s in ("A_r", "B_r", "A_u", "B_u"))'


def swap(mod, fn, pairs):
    src = inspect.getsource(getattr(mod, fn))
    for old, new in pairs:
        assert src.count(old) == 1, f"{mod.__name__}.{fn}: expression found {src.count(old)} times: {old}"; src = src.replace(old, new)
    exec(compile(src, f"<{mod.__name__}.{fn}, Exp70>", "exec"), mod.__dict__)


def install(S, O=None):
    """S: train54 (Trifeature, and the calibration of every dataset);  O: obj53 (real data)"""
    swap(S, "endpoints", [('b = base(m, k); ga, gp', 'b = family(m, k, "r" if v == "R" else "u"); ga, gp')])
    swap(S, "accumulate", [('ps = [p for k in act for p in m[f"enc_m{k}"].parameters()]', f'ps = [p for k in act for n, p in m[f"enc_m{{k}}"].named_parameters() {ADAPTERS}]')])
    if O is not None:
        swap(O, "step", [('[p for p in m[f"enc_m{k}"].parameters() if p.requires_grad]', f'[p for n, p in m[f"enc_m{{k}}"].named_parameters() {ADAPTERS}]')])
