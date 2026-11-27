"""Exp09 step 3: implementation-equivalence checks BEFORE any training (CPU, a few seconds).

Reference = the Exp08 code exactly as trained and reported (common.py + train.py at commit 1480ec0,
read with `git show`); candidate = the current code with configurable dimensions. Checks:
  1. at 512/256 the candidate builds the SAME modules: identical state-dict keys, shapes and, under the
     same seed, identical initial values (cond / fixed / off)
  2. same weights + same batch -> identical objective, critic loss and gradients (max abs diff = 0)
     at the annealed cond grid, every vertex, the centroid and the uniform (off) loss
  3. gradient routing at every size: which modules receive gradient at each vertex / centroid
     (all four heads at the centroid; zero-weighted heads and the zero-weighted modality's encoder at a vertex)
  4. checkpoint save -> common.load restores h exactly and sets the LoRA scale alpha / rank = 2.0
  5. fixed dimensions: h = latent, fused `none` = 3 x d_head, `cat4` = 4 x d_head at every lambda;
     fuse() equals the Exp08 inline fusion
  6. parameter counts per configuration
Writes icml_outputs/exp09_training_capacity/<date>_equivalence/{equivalence.json,EXP09_equivalence_check_new_code_identical_to_exp08_at_512x256.md}; exits 1 on failure.

    python3 steer_v2/exp09_training_capacity/equivalence.py
"""
import importlib
import json
import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
E8 = os.path.join(ROOT, "steer_v2", "exp08_steer_preference")
REF_COMMIT = "1480ec0"
sys.path[:0] = [os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT)), os.path.join(ROOT, "steer_v2")]
SIZES = [(512, 256), (128, 64), (64, 32), (32, 16)]
torch.set_num_threads(4)


def import_pair():
    """(reference common, reference train), (candidate common, candidate train) as separate module objects."""
    tmp = tempfile.mkdtemp()
    for f in ("common.py", "train.py"):
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF_COMMIT}:steer_v2/exp08_steer_preference/{f}"],
                             check=True, capture_output=True, text=True).stdout
        open(os.path.join(tmp, f), "w").write(src)
    mods = []
    for d in (tmp, E8):
        for k in ("common", "train"):
            sys.modules.pop(k, None)
        sys.path.insert(0, d)
        mods.append((importlib.import_module("common"), importlib.import_module("train")))
        sys.path.remove(d)
    return mods


def main():
    (oc, ot), (nc, nt) = import_pair()
    from lib.paths import out_dir
    R, ok = {"reference_commit": REF_COMMIT}, True
    x = torch.randn(4, 3, 224, 224, generator=torch.Generator().manual_seed(1))
    views = [(x, x.flip(-1)), (x.flip(-2), x)]
    prefs = {"cond_grid": ot.anneal_simplex(ot.GRID, 0.6, 1.0, mode="power"), **{n: [nc.PREFS[n]] for n in ("R", "U1", "U2", "C")}}

    # 1 + 2: 512/256 equivalence against the Exp08 code
    eq = {}
    for arm in ("cond", "fixed", "off"):
        torch.manual_seed(0); mo = oc.build(arm, "cpu")
        torch.manual_seed(0); mn = nc.build(arm, "cpu", 512, 256)
        so = {f"{k}.{n}": p for k, v in mo.items() for n, p in v.state_dict().items()}
        sn = {f"{k}.{n}": p for k, v in mn.items() for n, p in v.state_dict().items()}
        same_keys = list(so) == list(sn) and all(so[k].shape == sn[k].shape for k in so)
        init_diff = max(float((so[k].float() - sn[k].float()).abs().max()) for k in so) if same_keys else None
        for v in list(mo.values()) + list(mn.values()):
            v.eval()
        loss_d, grad_d, crit_d = 0.0, 0.0, 0.0
        for pn, pl in (prefs.items() if arm != "off" else [("C_uniform", [nc.PREFS["C"]])]):
            uni = arm == "off"
            for v in list(mo.values()) + list(mn.values()):
                v.zero_grad()
            lo, _ = ot.objective(mo, views, pl, uni, "cpu"); ln, _ = nt.objective(mn, views, pl, uni, "cpu")
            lo.backward(); ln.backward()
            loss_d = max(loss_d, abs(float(lo) - float(ln)))
            for k in mo:
                for (a, pa), (b, pb) in zip(mo[k].named_parameters(), mn[k].named_parameters()):
                    if pa.grad is not None or pb.grad is not None:
                        ga = pa.grad if pa.grad is not None else torch.zeros_like(pa)
                        gb = pb.grad if pb.grad is not None else torch.zeros_like(pb)
                        grad_d = max(grad_d, float((ga - gb).abs().max()))
            import torch.optim as optim
            co = optim.Adam(list(mo["club_1"].parameters()) + list(mo["club_2"].parameters()), lr=0.0)
            cn = optim.Adam(list(mn["club_1"].parameters()) + list(mn["club_2"].parameters()), lr=0.0)
            crit_d = max(crit_d, abs(ot.critic_step(mo, co, views, pl, "cpu") - nt.critic_step(mn, cn, views, pl, "cpu")))
        eq[arm] = dict(same_keys_and_shapes=same_keys, init_max_abs_diff=init_diff, loss_max_abs_diff=loss_d,
                       grad_max_abs_diff=grad_d, critic_max_abs_diff=crit_d)
        ok &= same_keys and init_diff == 0 and loss_d == 0 and grad_d == 0 and crit_d == 0
    R["equivalence_512_256"] = eq

    # 3-6 at every size
    R["sizes"] = {}
    for lat, pr in SIZES:
        S = {}
        for arm in ("cond", "off"):
            torch.manual_seed(0); m = nc.build(arm, "cpu", lat, pr)
            for v in m.values():
                v.eval()
            S[f"n_params_{arm}"] = {k: sum(p.numel() for p in v.parameters()) for k, v in m.items()}
            S[f"n_params_{arm}_trainable_rep"] = sum(S[f"n_params_{arm}"][k] for k in m if not k.startswith("club"))
            route = {}
            for pn in (("C",) if arm == "off" else ("R", "U1", "U2", "C")):
                for v in m.values():
                    v.zero_grad()
                l, _ = nt.objective(m, views, [nc.PREFS[pn]], arm == "off", "cpu"); l.backward()
                route[pn] = {k: float(sum(p.grad.abs().sum() for p in v.parameters() if p.grad is not None)) > 0
                             for k, v in m.items() if not k.startswith("club")}
            S[f"grad_routing_{arm}"] = route
            ok &= all(route["C"].values())                       # centroid / uniform: every module learns
            if arm == "cond":
                exp = {"R": {"proj_u1": False, "proj_u2": False}, "U1": {"proj_r1": False, "proj_r2": False, "proj_u2": False, "enc_m2": False},
                       "U2": {"proj_r1": False, "proj_r2": False, "proj_u1": False, "enc_m1": False}}
                S["routing_matches_expected"] = all(route[p][k] == v for p, d in exp.items() for k, v in d.items()) and \
                    all(route[p][k] for p, d in exp.items() for k in route[p] if k not in d)
                ok &= S["routing_matches_expected"]
            # 4 restoration
            with tempfile.TemporaryDirectory() as ck:
                for k, v in m.items():
                    torch.save(v.state_dict(), os.path.join(ck, f"best_{k}.pth"))
                json.dump(dict(arm=arm, latent_dim=lat, proj_dim=pr, lora_alpha=nc.LORA_ALPHA, lora_rank=nc.LORA_RANK),
                          open(os.path.join(ck, "config.json"), "w"))
                ml, _ = nc.load(ck, "best", "cpu")
                a = nc.reference_embeddings(m, x, x); b = nc.reference_embeddings(ml, x, x)
                S[f"restore_max_abs_diff_{arm}"] = max(float((a[k][i] - b[k][i]).abs().max()) for k in a for i in (0, 1))
                if arm == "cond":
                    S["lora_scale_after_load"] = ml["enc_m1"].classifier.scale
                    ok &= ml["enc_m1"].classifier.scale == 2.0
                ok &= S[f"restore_max_abs_diff_{arm}"] == 0
            # 5 fixed dimensions + fusion identity
            if arm == "cond":
                dims = {}
                with torch.no_grad():
                    f1, f2 = nc.trunk(m["enc_m1"], x), nc.trunk(m["enc_m2"], x)
                    for pn, lam in nc.PREFS.items():
                        (p1, q1), (p2, q2) = nc.mix(lam)
                        h1, h2 = nc.head(m["enc_m1"], f1, p1, q1), nc.head(m["enc_m2"], f2, p2, q2)
                        Rh, U1, U2, four = nc.fuse(m, h1, h2)
                        inline = torch.nn.functional.normalize((m["proj_r1"](h1) + m["proj_r2"](h2)) / 2, dim=-1)
                        dims[pn] = dict(h=h1.shape[1], none=nc.readout(Rh, U1, U2, lam, "none").shape[1],
                                        cat4=torch.cat(four, -1).shape[1], dim=nc.readout(Rh, U1, U2, lam, "dim").shape[1],
                                        fuse_vs_inline=float((Rh - inline).abs().max()))
                S["dims_by_pref"] = dims
                ok &= all(d["h"] == lat and d["none"] == 3 * pr and d["cat4"] == 4 * pr and d["fuse_vs_inline"] == 0 for d in dims.values())
        R["sizes"][f"{lat}x{pr}"] = S
    R["PASSED"] = bool(ok)

    out = out_dir("exp09", "equivalence")
    json.dump(R, open(out / "equivalence.json", "w"), indent=2)
    L = ["# EXP09 equivalence check — new code identical to Exp08 at 512x256 (before any training)", "", f"Reference: Exp08 code at commit {REF_COMMIT}. **{'PASSED' if ok else 'FAILED'}**", "",
         "## 512/256 vs Exp08 (same seed, same weights, same batch)", "", "| arm | keys+shapes | init diff | loss diff | grad diff | critic diff |", "|---|---|---|---|---|---|"]
    for arm, e in eq.items():
        L.append(f"| {arm} | {e['same_keys_and_shapes']} | {e['init_max_abs_diff']} | {e['loss_max_abs_diff']} | {e['grad_max_abs_diff']} | {e['critic_max_abs_diff']} |")
    L += ["", "## Per size", "", "| size | params cond (enc m1 / head / total excl. CLUB) | params off total | restore cond / off | LoRA scale | routing as expected | h / none / cat4 / dim@C |", "|---|---|---|---|---|---|---|"]
    for k, S in R["sizes"].items():
        pc = S["n_params_cond"]
        d = S["dims_by_pref"]["C"]
        L.append(f"| {k} | {pc['enc_m1']:,} / {pc['proj_r1']:,} / {S['n_params_cond_trainable_rep']:,} | {S['n_params_off_trainable_rep']:,} | "
                 f"{S['restore_max_abs_diff_cond']} / {S['restore_max_abs_diff_off']} | {S['lora_scale_after_load']} | {S['routing_matches_expected']} | "
                 f"{d['h']} / {d['none']} / {d['cat4']} / {d['dim']} |")
    L += ["", "Gradient routing (cond, module receives gradient?):", ""]
    r = R["sizes"]["64x32"]["grad_routing_cond"]
    mods = list(r["C"])
    L += ["| pref | " + " | ".join(mods) + " |", "|---|" + "---|" * len(mods)]
    for p, d in r.items():
        L.append(f"| {p} | " + " | ".join("yes" if d[k] else "**no**" for k in mods) + " |")
    open(out / "EXP09_equivalence_check_new_code_identical_to_exp08_at_512x256.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
