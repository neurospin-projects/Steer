"""TGCC staged checks (Tests 1-5). Run inside a job (GPU unless stated). Each prints a JSON block and a PASS/FAIL line.

    python checks.py infra                    Test 1: host, CPUs, RAM, GPU, CUDA_VISIBLE_DEVICES, filesystem write speed
    python checks.py data                     Test 3: one SSL batch + split sizes per real dataset; synthetic files present
    python checks.py restore --dataset humor  Test 4: load an Exp31 checkpoint with probe.py's loader, read-out self-test,
                                              encoder outputs at the 3 vertices + centroid (finite, preference-dependent)
    python checks.py step --dataset mosei --steps 5 [--routing exclusive]
                                              Test 5: complete STEER V2 optimiser steps (critic step, 15 preferences with
                                              routed accumulation, clip, ONE update) on real batches of 128; GPU memory at
                                              the start of every preference and after every update, forward / total time
Environment (Test 2) is verify_env.py; resume (Test 6) is resume_check.sh; evaluation (Test 7) is compare_probe.py.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp31_real_world"), os.path.join(HERE, "..", "exp33_real_world_audit")]


def infra(a):
    import torch
    out = dict(host=platform.node(), cpus_affinity=len(os.sched_getaffinity(0)), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
               slurm={k: v for k, v in os.environ.items() if k.startswith(("SLURM_JOB", "SLURM_CPUS", "SLURM_GPUS", "SLURM_MEM", "BRIDGE"))})
    out["ram_gb"] = round(int(open("/proc/meminfo").read().split("MemTotal:")[1].split()[0]) / 2 ** 20, 1)
    try:
        out["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version,pci.bus_id", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        out["topology"] = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[:6]
    except Exception as e:                                                       # noqa: BLE001
        out["nvidia_smi"] = f"unavailable: {e}"
    out["torch_sees_gpus"] = torch.cuda.device_count()
    for k in ("STEER_BASE", "STEER_TMP", "STEER_V2_OUT"):
        d = os.environ.get(k)
        if d:
            os.makedirs(d, exist_ok=True)
            f = os.path.join(d, f".write_test_{os.getpid()}")
            t = time.time(); open(f, "wb").write(os.urandom(256 * 2 ** 20)); os.sync() if hasattr(os, "sync") else None
            out[f"write_MBps_{k}"] = round(256 / (time.time() - t), 1); os.remove(f)
    print(json.dumps(out, indent=1))
    print("INFRA PASS" if out["torch_sees_gpus"] >= 1 or a.cpu else "INFRA FAIL: no GPU visible to torch in this job")


def data(a):
    import train_mb_v2 as TR
    MB = TR.MB
    out, ok = {}, True
    for ds in ("mosei", "mosei_multitask", "humor", "avmnist"):
        try:
            a1, a2 = next(iter(MB._ssl_loader(ds, 8, num_workers=0)))
            v = TR.ssl_val_loader(ds, 8)
            out[ds] = dict(m1_shape=list(a1[0].shape), m2_shape=list(a1[1].shape), view2_m1=list(a2[0].shape),
                           train_ssl_batches_of_8=len(MB._ssl_loader(ds, 8, num_workers=0)), valid_ssl_batches_of_8=len(v))
        except Exception as e:                                                   # noqa: BLE001
            out[ds] = f"FAILED: {type(e).__name__}: {e}"; ok = False
    base = os.environ.get("STEER_V2_OUT", "")
    out["synthetic_train_present"] = os.path.isdir(os.path.join(base, "exp07_final_benchmark_ssl", "dataset", "trifeature_v2_A_C"))
    out["sealed_set_present_on_tgcc"] = any("sealed" in d for _, ds_, _ in os.walk(base) for d in ds_)
    print(json.dumps(out, indent=1))
    print("DATA PASS" if ok and not out["sealed_set_present_on_tgcc"] else "DATA FAIL")


def restore(a):
    import torch
    import common33 as C
    model = a.model
    d = C.registry(a.dataset)[model][0].format(seed=a.seed)
    M = C.load(d, a.dataset, "cuda")
    st = C.self_test(M, a.dataset, "cuda")
    scales = sorted({float(m.scale) for e in (M["enc_v"], M["enc_t"]) for _, m in C.lora_layers(e)})
    H = {}
    for nm, lam in list(C.VERTICES.items()) + [("C", C.CENTROID)]:
        hv, ht, y = C.extract(M, a.dataset, "valid", lam, "cuda", max_n=512)
        H[nm] = (hv, ht)
    diff = {f"{p}-{q}": float((H[p][0] - H[q][0]).abs().max()) for p, q in (("R", "U1"), ("R", "U2"), ("U1", "C"))}
    fin = all(torch.isfinite(x).all() for h in H.values() for x in h)
    out = dict(ckpt=d, conditioned=M["cond"], lora_scales=scales, readout_selftest=st, finite=bool(fin), m1_output_change_between_points=diff,
               meta_lora_alpha=M["meta"].get("lora_alpha"))
    print(json.dumps(out, indent=1))
    ok = fin and scales == [1.0] and (not M["cond"] or max(diff.values()) > 0)
    print("RESTORE PASS" if ok else "RESTORE FAIL")


def step(a):
    import numpy as np
    import torch
    import train_mb_v2 as TR
    torch.manual_seed(0); np.random.seed(0)
    dev = "cuda"
    models = TR.build(a.dataset, dev)
    enc_v, enc_t, heads, cv, ct = models
    G = TR.groups(enc_v, enc_t, heads)
    trainable = [p for e in (enc_v, enc_t) for p in e.parameters() if p.requires_grad] + [p for h in heads.values() for p in h.parameters()]
    opt = torch.optim.AdamW([{"params": [p for e in (enc_v, enc_t) for p in e.parameters() if p.requires_grad], "lr": 3e-4},
                             {"params": [p for h in heads.values() for p in h.parameters()], "lr": 3e-4}], weight_decay=1e-4)
    opt_c = torch.optim.Adam(list(cv.parameters()) + list(ct.parameters()), lr=3e-4)
    grid = TR.MB.simplex_grid(5)
    class A_: lam_club = 0.25; loss_weight = "pref"                              # noqa: E701,E702
    mem_pref, fwd_t = [], [0.0]
    orig = TR.objective_terms

    def wrapped(*args, **kw):                      # memory at the START of every preference = after the previous one released
        torch.cuda.synchronize(); mem_pref.append(torch.cuda.memory_allocated() / 2 ** 20); t = time.time()
        r = orig(*args, **kw); torch.cuda.synchronize(); fwd_t[0] += time.time() - t
        return r
    TR.objective_terms = wrapped
    loader = TR.MB._ssl_loader(a.dataset, 128, num_workers=4)
    it = iter(loader)
    rows = []
    for s in range(a.steps):
        a1, a2 = next(it)
        t0 = time.time()
        v_a, t_a, v_b, t_b = (x.float().to(dev) for x in (a1[0], a1[1], a2[0], a2[1]))
        torch.cuda.synchronize(); t_data = time.time() - t0
        torch.cuda.reset_peak_memory_stats(); mem_pref.clear(); fwd_t[0] = 0.0
        t1 = time.time()
        with torch.no_grad():                      # critic step on detached head outputs, as train_mb_v2
            cu_v, cr_v, cu_t, cr_t = [], [], [], []
            for w_r, w_u1, w_u2 in grid:
                hv, ht = TR.fwd(enc_v, v_a, w_r, w_u1), TR.fwd(enc_t, t_a, w_r, w_u2)
                cu_v.append(heads["v_u"](hv)); cr_v.append(heads["v_r"](hv)); cu_t.append(heads["t_u"](ht)); cr_t.append(heads["t_r"](ht))
        opt_c.zero_grad()                          # exactly train_mb_v2's critic step (chunked, clipped)
        TR.critic_backward(cv, torch.cat(cu_v), torch.cat(cr_v), a.critic_chunk); TR.critic_backward(ct, torch.cat(cu_t), torch.cat(cr_t), a.critic_chunk)
        torch.nn.utils.clip_grad_norm_(list(cv.parameters()) + list(ct.parameters()), 1.0); opt_c.step()
        opt.zero_grad()
        loss, comps = TR.step_accumulate(models, (v_a, t_a, v_b, t_b), grid, G, A_, a.routing)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step()
        torch.cuda.synchronize()
        rows.append(dict(step=s, loss=loss, finite=bool(np.isfinite(loss) and all(torch.isfinite(p).all() for p in trainable)),
                         t_data_s=round(t_data, 4), t_step_s=round(time.time() - t1, 4), t_forward_s=round(fwd_t[0], 4),
                         peak_alloc_MiB=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1), peak_reserved_MiB=round(torch.cuda.max_memory_reserved() / 2 ** 20, 1),
                         alloc_after_update_MiB=round(torch.cuda.memory_allocated() / 2 ** 20, 1),
                         alloc_at_pref_start_MiB=[round(x, 1) for x in mem_pref], n_prefs=len(mem_pref)))
    TR.objective_terms = orig
    nb = len(loader)
    st = [r["t_step_s"] for r in rows[1:]] or [rows[0]["t_step_s"]]
    out = dict(dataset=a.dataset, routing=a.routing, gpu=torch.cuda.get_device_name(0), batch=128, prefs_per_update=len(grid),
               steps=rows, batches_per_epoch=nb, step_s_median=float(np.median(st)),
               est_epoch_min=round(float(np.median(st)) * nb / 60, 2), est_run_h=round(float(np.median(st)) * nb * TR.EPOCHS[a.dataset] / 3600, 2),
               fragmentation_reserved_minus_alloc_MiB=round(rows[-1]["peak_reserved_MiB"] - rows[-1]["peak_alloc_MiB"], 1))
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, f"step_{a.dataset}_{a.routing}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "steps"}, indent=1))
    print(json.dumps(rows[-1], indent=1))
    ok = all(r["finite"] for r in rows) and all(r["n_prefs"] == 15 for r in rows)
    print("STEP PASS" if ok else "STEP FAIL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["infra", "data", "restore", "step"])
    ap.add_argument("--dataset", default="humor"); ap.add_argument("--model", default="V2_exclusive"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=5); ap.add_argument("--routing", default="exclusive"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--critic-chunk", type=int, default=128)
    ap.add_argument("--out", default=os.path.join(os.environ.get("STEER_V2_OUT", "."), "tgcc_checks"))
    a = ap.parse_args()
    {"infra": infra, "data": data, "restore": restore, "step": step}[a.what](a)
