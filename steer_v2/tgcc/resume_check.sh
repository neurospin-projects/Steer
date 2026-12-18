#!/bin/bash
# Test 6 -- interruption / resumption. Same seed and arguments: A = 3 uninterrupted epochs; B = stopped after epoch 2, then
# resumed from its bundle. Outputs go to an ISOLATED root ($STEER_BASE/icml_outputs_tests), never the validated checkpoints.
#   (inside a GPU job) bash steer_v2/tgcc/resume_check.sh [dataset=humor]
set -e
DS=${1:-humor}
export STEER_V2_OUT="$STEER_BASE/icml_outputs_tests/resume_${SLURM_JOB_ID:-$$}"     # per job: duplicate submissions cannot delete each other's files
TR="$STEER_ROOT/steer_v2/exp31_real_world/train_mb_v2.py"
A=(--dataset "$DS" --seed 42 --mode cond --routing exclusive --lam-club 0.25 --epochs 3 --max-batches 6 --ckpt-every 1)
rm -rf "$STEER_V2_OUT/exp31_real_world/checkpoints/$DS/"*_rsA_* "$STEER_V2_OUT/exp31_real_world/checkpoints/$DS/"*_rsB_*   # test outputs only
python "$TR" "${A[@]}" --tag _rsA --no-resume
python "$TR" "${A[@]}" --tag _rsB --no-resume --stop-after-epoch 2
python "$TR" "${A[@]}" --tag _rsB
python - "$STEER_V2_OUT/exp31_real_world/checkpoints/$DS" <<'PY'
import sys, os, json, torch
d = sys.argv[1]; a, b = [os.path.join(d, f"steerv2_exclusive_pref_lc0.25_rs{x}_seed42") for x in "AB"]
L = lambda p: torch.load(p, map_location="cpu")
diff = {f: max(float((L(os.path.join(a, f))[k].float() - L(os.path.join(b, f))[k].float()).abs().max()) for k in L(os.path.join(a, f)))
        for f in ("enc_v.pth", "enc_t.pth", "proj_v_r.pth", "proj_v_u.pth", "proj_t_r.pth", "proj_t_u.pth")}
la, lb = json.load(open(os.path.join(a, "train_log.json"))), json.load(open(os.path.join(b, "train_log.json")))
dl = max(abs(x[k] - y[k]) for x, y in zip(la, lb) for k in ("loss", "L_R", "L_U1", "L_U2", "val_L_R", "val_L_U1", "val_L_U2"))
m = max(diff.values())
verdict = "IDENTICAL" if m == 0 and dl == 0 else ("EQUIVALENT (float-level)" if m < 1e-4 and dl < 1e-4 else "DIFFERENT")
print(json.dumps(dict(max_weight_diff=diff, max_log_diff=dl, epochs=(len(la), len(lb)), cwes_saved=os.path.exists(os.path.join(a, "cwes", "train_meta.json")),
                      resume_bundle_removed=not os.path.exists(os.path.join(b, "resume.pt"))), indent=1))
print(f"RESUME CHECK: {verdict} (max |weight diff| {m:.3e}, max |log diff| {dl:.3e})")
PY
