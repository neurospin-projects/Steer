#!/bin/bash
# Run ON JEAN-ZAY (login node), read-only -- submits nothing, trains nothing:
#     cd $SCRATCH/icml_v2 && bash steer_v2/jeanzay/check_exp30_31.sh
# Checks everything submit_exp30.sh / submit_exp31.sh depend on and prints PASS / FAIL per item, then a summary.
cd "$SCRATCH/icml_v2" || { echo "FAIL  \$SCRATCH/icml_v2 missing"; exit 1; }
NF=0
ok()   { echo "PASS  $1"; }
bad()  { echo "FAIL  $1"; NF=$((NF + 1)); }
chk()  { if [ -e "$2" ]; then ok "$1"; else bad "$1  ($2)"; fi; }
O=icml_outputs; CK=$O/checkpoints

echo "================ Exp30: synthetic comparison ================"
for f in steer_v2/exp30_synthetic_comparison/train_v1_method.py steer_v2/exp30_synthetic_comparison/eval_fixed_methods.py \
         steer_v2/exp30_synthetic_comparison/eval_adaptive_readout.py steer_v2/exp30_synthetic_comparison/analyze_exp30.py \
         steer_v2/exp28_steer_v2_reference/simplex_diagnostics.py steer_v2/jeanzay/exp30_synthetic_comparison.slurm steer_v2/jeanzay/submit_exp30.sh; do
  chk "code: $f" "$f"; done
grep -q 'u1_loss == "ntxent" and a.mine_mode is None' steer_v2/exp08_steer_preference/train.py && ok "train.py has the exp30 arms" || bad "train.py is an old version (push again)"
for f in __init__.py benchmark.py datasets.py networks.py losses.py factorcl.py pareto_config.yaml; do chk "V1 snapshot: pareto_ssl/$f" "v1_snapshot/pareto_ssl/$f"; done
chk "CoMM fusion code: v1_snapshot/CoMM/models/mmfusion.py" v1_snapshot/CoMM/models/mmfusion.py
chk "CoMM utils: v1_snapshot/CoMM/utils.py" v1_snapshot/CoMM/utils.py
chk "dataset trifeature_v2_A_C" "$O/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C/metadata.json"
chk "extra 7,200 training pairs" "$O/exp14_datascale/dataset/trifeature_v2_A_C_train_extra7200/metadata_train_extra.json"
for s in 42 43 44; do chk "mining asset s$s" "steer_v2/exp22_mined_positives/assets/mining9600_s$s.npz"; done
[ -d "$O/exp14_datascale/sealed_final_eval" ] && bad "the sealed final evaluation set is on Jean-Zay (must not be)" || ok "sealed set absent from Jean-Zay"
for n in exp27_cond_d9600excl exp14_cond_d9600 exp27_cond_d9600unifull exp27_cond_d9600unifullexcl exp29_off_unifull_C exp29_fixed_unifullexcl_C; do
  for s in 42 43 44; do chk "reused checkpoint ${n}_s$s" "$CK/${n}_s$s/cwes_enc_m1.pth"; done; done
for s in 42 43 44; do
  for n in exp27_cond_d9600excl exp14_cond_d9600; do chk "reused diagnostics ${n}_s$s" "$O/exp28_steer_v2_reference/20261215_diagnostics/${n}_s${s}_cwes.json"; done; done
echo "-- env_steer imports (python) --"
(
  source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" 2>/dev/null || { echo "FAIL  cannot activate env_steer"; exit 1; }
  export STEER_V1_ROOT="$SCRATCH/icml_v2/v1_snapshot" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs" PYTHONNOUSERSITE=1
  python - <<'EOF'
import importlib, sys, os
def t(name, f):
    try:
        f(); print(f"PASS  {name}")
    except Exception as e:
        print(f"FAIL  {name}: {type(e).__name__}: {str(e)[:160]}")
t("import einops", lambda: importlib.import_module("einops"))
t("import joblib / sklearn / scipy", lambda: [importlib.import_module(m) for m in ("joblib", "sklearn", "scipy")])
sys.path[:0] = [os.environ["STEER_V1_ROOT"], "steer_v2/exp08_steer_preference", "steer_v2/exp30_synthetic_comparison", "steer_v2/exp28_steer_v2_reference"]
t("import V1 benchmark (pareto_ssl.benchmark)", lambda: importlib.import_module("pareto_ssl.benchmark"))
def mm():
    import pareto_ssl.benchmark as B
    B._make_mmfusion("cpu")
t("build CoMM MMFusion (GMC / CoMM)", mm)
t("import train_v1_method", lambda: importlib.import_module("train_v1_method"))
t("import eval_fixed_methods", lambda: importlib.import_module("eval_fixed_methods"))
t("import eval_adaptive_readout", lambda: importlib.import_module("eval_adaptive_readout"))
t("import simplex_diagnostics", lambda: importlib.import_module("simplex_diagnostics"))
EOF
) | while read -r l; do echo "$l"; done

echo "================ Exp31: STEER V2 on MultiBench ================"
MBR="$SCRATCH/icml_v2/v1_snapshot"
for f in steer_v2/exp31_real_world/train_mb_v2.py steer_v2/exp31_real_world/verify_mb_routing.py steer_v2/jeanzay/exp31_real_world.slurm steer_v2/jeanzay/submit_exp31.sh; do
  chk "code: $f" "$f"; done
for f in pareto_ssl/__init__.py pareto_ssl/networks.py pareto_ssl/losses.py pareto_ssl/factorcl.py pareto_ssl/benchmark.py pareto_ssl/multibench/__init__.py \
         pareto_ssl/multibench/benchmark_multibench.py pareto_ssl/multibench/probe.py pareto_ssl/multibench/affect_data.py \
         pareto_ssl/multibench/image_backends.py pareto_ssl/multibench/mosei_multitask.py pareto_ssl/multibench/multitask_registry.py \
         pareto_ssl/multibench/mb_transformer.py pareto_ssl/multibench/multibench_config.yaml CoMM/models/mmfusion.py; do
  chk "V1 code (v1_snapshot): $f" "$MBR/$f"; done
bash steer_v2/jeanzay/mb_catalog_jz.sh > "$SCRATCH/icml_v2/mb_catalog_jz.json" 2> /tmp/mbcat_$$.txt && ok "MultiBench data under ${MB_DATA_DIR:-$SCRATCH/data/multibench}" \
  || { while read -r l; do bad "MultiBench data $l"; done < /tmp/mbcat_$$.txt; }
rm -f /tmp/mbcat_$$.txt
echo "-- env_steer imports + dataset paths (python, from v1_snapshot) --"
(
  cd "$MBR" || exit 1
  source "${STEER_ENV:-$SCRATCH/env_steer}/bin/activate" 2>/dev/null || { echo "FAIL  cannot activate env_steer"; exit 1; }
  export STEER_V1_ROOT="$MBR" STEER_V2_OUT="$SCRATCH/icml_v2/icml_outputs" PYTHONNOUSERSITE=1 MB_DATA_CATALOG="$SCRATCH/icml_v2/mb_catalog_jz.json"
  python - <<EOF
import importlib, os, sys
def t(name, f):
    try:
        r = f(); print(f"PASS  {name}" + (f"  -> {r}" if r else ""))
    except Exception as e:
        print(f"FAIL  {name}: {type(e).__name__}: {str(e)[:200]}")
sys.path.insert(0, "$SCRATCH/icml_v2/steer_v2/exp31_real_world")
for m in ("einops", "yaml", "tqdm", "torchvision", "sklearn", "torch.utils.tensorboard"):
    t(f"import {m}", lambda m=m: importlib.import_module(m) and None)
t("import train_mb_v2 (V2 trainer on the V1 MultiBench code)", lambda: importlib.import_module("train_mb_v2") and None)
import pareto_ssl.multibench.benchmark_multibench as MB
for ds in ("mosei", "mosei_multitask", "humor", "avmnist"):
    def p(ds=ds):
        path = MB._image_root(ds) if MB.is_image_dataset(ds) else MB._affect_path(ds)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return path
    t(f"data path {ds}", p)
def build(ds):
    import train_mb_v2 as T
    m = T.build(ds, "cpu"); return f"{sum(p.numel() for p in m[0].parameters()):,} vision-encoder params, forward_mix={hasattr(m[0], 'forward_mix')}"
for ds in ("mosei", "avmnist"):
    t(f"build STEER V2 encoders for {ds}", lambda ds=ds: build(ds))
t("import V1 probe", lambda: importlib.import_module("pareto_ssl.multibench.probe") and None)
t("CUDA visible on this node (expected False on a login node)", lambda: str(__import__("torch").cuda.is_available()))
EOF
) | while read -r l; do echo "$l"; done

echo "================ summary ================"
echo "(python checks above print their own PASS / FAIL lines; shell-level failures: $NF)"
