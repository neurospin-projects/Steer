#!/bin/bash
# Writes task files (one command per line) into $STEER_BASE/tasks/. Run on TGCC: STEER_CLUSTER=tgcc bash steer_v2/tgcc/make_tasks.sh
source "$(dirname "$0")/../cluster/cluster_env.sh"
T="$STEER_BASE/tasks"; mkdir -p "$T"
S="$STEER_ROOT/steer_v2"; X="$STEER_BASE/icml_outputs_tests"
CK="$STEER_V2_OUT/exp31_real_world/checkpoints"; REF="$STEER_V2_OUT/exp31_real_world/20261216_probes"
# ---- Test 0: crash isolation (each line is its own task, so one segfault does not hide the others; -X faulthandler
#      prints the Python stack of a segfault). Module python = the interpreter of python3/3.11.4 without our venv.
MPY=/ccc/products/python3-3.11.4/gcc--11.1.0__openmpi--4.0.1/cuda-12.2/bin/python3
{
echo "python -c \"print('python ok')\""
echo "python -X faulthandler -c \"import numpy, scipy, sklearn; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'sklearn', sklearn.__version__)\""
echo "python -X faulthandler -c \"import torch; print('torch', torch.__version__, torch.version.cuda)\""
echo "env -u PYTORCH_CUDA_ALLOC_CONF python -X faulthandler -c \"import torch; print('no-expandable: n_gpu', torch.cuda.device_count())\""
echo "python -X faulthandler -c \"import torch; print('with expandable_segments: n_gpu', torch.cuda.device_count())\""
echo "env -u PYTORCH_CUDA_ALLOC_CONF python -X faulthandler -c \"import torch; x=torch.randn(1024,1024,device='cuda'); print('cuda matmul ok', float((x@x).sum()), torch.cuda.get_device_name(0))\""
echo "ccc_mprun -n 1 -c 36 env -u PYTORCH_CUDA_ALLOC_CONF python -X faulthandler -c \"import torch; print('via ccc_mprun: n_gpu', torch.cuda.device_count())\""
echo "env -u PYTORCH_CUDA_ALLOC_CONF $MPY -X faulthandler -c \"import torch; print('module python without venv: n_gpu', torch.cuda.device_count())\""
echo "env -u PYTORCH_CUDA_ALLOC_CONF python -X faulthandler $S/tgcc/checks.py infra"
echo "python -X faulthandler $S/tgcc/checks.py infra"
} > "$T/t0_diag.txt"
# ---- Test 0b: the pip environment (plan B), WITHOUT the launcher and WITH it; submit with STEER_LAUNCH= (empty) so the
#      first lines really run outside ccc_mprun, the last line wraps itself
{
echo "python -c \"import sys; print(sys.prefix)\"; echo LD_LIBRARY_PATH=\$LD_LIBRARY_PATH; echo PYTHONPATH=\$PYTHONPATH"
echo "python -X faulthandler -c \"import torch; print('pip torch', torch.__version__, torch.version.cuda, torch.__file__)\""
echo "python -X faulthandler -c \"import torch; x=torch.randn(2048,2048,device='cuda'); print('cuda ok', torch.cuda.get_device_name(0), 'sm_70' in torch.cuda.get_arch_list(), float((x@x).abs().sum()))\""
echo "python -X faulthandler $S/tgcc/verify_env.py"
echo "python -X faulthandler $S/tgcc/checks.py infra"
echo "ccc_mprun -n 1 -c 36 python -X faulthandler -c \"import torch; print('pip torch via ccc_mprun: n_gpu', torch.cuda.device_count())\""
} > "$T/t0b_pip.txt"
# ---- Test 1: infrastructure only (submitted twice: without and with an explicit GPU request)
echo "python $S/tgcc/checks.py infra" > "$T/t1_infra.txt"
# ---- Tests 2-7 (sequential, one GPU): environment, data, restoration, 15-preference steps, routing, resume, evaluation
{
echo "python $S/tgcc/verify_env.py"
echo "python $S/tgcc/checks.py data"
echo "python $S/tgcc/checks.py restore --dataset humor --model V2_exclusive"
echo "python $S/tgcc/checks.py restore --dataset avmnist --model V2_exclusive"
for ds in humor mosei avmnist mosei_multitask; do echo "python $S/tgcc/checks.py step --dataset $ds --steps 6 --routing exclusive"; done
echo "python $S/tgcc/checks.py step --dataset mosei --steps 6 --routing none"
for ds in humor mosei avmnist; do echo "python $S/exp31_real_world/verify_mb_routing.py --dataset $ds"; done
echo "bash $S/tgcc/resume_check.sh humor"
echo "python pareto_ssl/multibench/probe.py --enc_dir $CK/humor/steerv2_exclusive_pref_lc0.25_seed42 --dataset humor --approach 5 --mode validation --film_mode simplex_enc_decomp_R --readout none --probe_fit train --no_cka --out_dir $X/probe_humor_excl_s42 && python $S/tgcc/compare_probe.py $X/probe_humor_excl_s42/readout_none/probefit_train/probe_validation.json $REF/humor/steerv2_exclusive_pref_lc0.25_seed42_ronone/readout_none/probefit_train/probe_validation.json"
echo "python pareto_ssl/multibench/probe.py --enc_dir $CK/avmnist/steerv2_plain_lc0.25_seed42 --dataset avmnist --approach 5 --mode validation --film_mode simplex_enc_decomp_R --readout none --probe_fit train --no_cka --out_dir $X/probe_avmnist_plain_s42 && python $S/tgcc/compare_probe.py $X/probe_avmnist_plain_s42/readout_none/probefit_train/probe_validation.json $REF/avmnist/steerv2_plain_lc0.25_seed42_ronone/readout_none/probefit_train/probe_validation.json"
} > "$T/t2to7_checks.txt"
# ---- concurrency benchmark: 3 identical 15-preference step benchmarks sharing ONE GPU (submit with --parallel 3);
#      compare step_s_median with the single-copy mosei result of t2to7 to choose how many tasks to pack per GPU
for i in 1 2 3; do echo "python $S/tgcc/checks.py step --dataset mosei --steps 6 --routing exclusive --out $X/concurrency3/copy$i"; done > "$T/t5_concurrency3.txt"
# ---- Exp33 smoke (small sizes, all scripts, then the analysis)
E="$S/exp33_real_world_audit"; O="$STEER_V2_OUT/exp33_real_world_audit/${EXP33_DATE:-20261218}"
{
echo "python $E/downstream.py --dataset mosei --model V2_exclusive --seed 42 --out $O/smoke/downstream --max-train 1500 --blocks landscape,transfer,ablation,lowlabel --jobs 8"
echo "python $E/downstream.py --dataset avmnist --model V2_plain --seed 42 --out $O/smoke/downstream --max-train 1500 --blocks landscape,lowlabel --jobs 8"
echo "python $E/downstream.py --dataset mosei --model V1_paper --seed 42 --out $O/smoke/downstream --max-train 1500 --blocks landscape --jobs 8"
echo "python $E/encoder_diag.py --dataset mosei --model V2_exclusive --seed 42 --out $O/smoke/encoder --val-batches 2 --train-batches 2 --n-rep 200 --side 4"
echo "python $E/encoder_diag.py --dataset avmnist --model V2_exclusive --seed 42 --out $O/smoke/encoder --val-batches 2 --train-batches 2 --n-rep 200 --side 4"
echo "python $E/routing_audit.py --dataset mosei --model V2_exclusive --seed 42 --out $O/smoke/routing --n-batches 1"
echo "python $E/analyze_exp33.py --root $O/smoke"
} > "$T/exp33_smoke.txt"
# ---- Exp33 full, one task file per (dataset, part); priorities 1 (encoder, routing) / 2-3 (downstream) / protocol
for ds in mosei mosei_multitask humor avmnist; do
  cap=$([ $ds = avmnist ] && echo "--comp-train-cap 20000")
  grep "^$ds " "$S/jeanzay/exp33_jobs.txt" | while read -r d m s; do echo "python $E/encoder_diag.py --dataset $d --model $m --seed $s --out $O/encoder"; done > "$T/exp33_encoder_$ds.txt"
  grep "^$ds " "$S/jeanzay/exp33_jobs.txt" | while read -r d m s; do echo "python $E/downstream.py --dataset $d --model $m --seed $s --out $O/downstream --jobs 12 $cap"; done > "$T/exp33_downstream_$ds.txt"
  grep -E "^$ds V2_(exclusive|unrestricted) " "$S/jeanzay/exp33_jobs.txt" | while read -r d m s; do echo "python $E/routing_audit.py --dataset $d --model $m --seed $s --out $O/routing"; done > "$T/exp33_routing_$ds.txt"
  grep "^$ds " "$S/jeanzay/exp33_protocol_jobs.txt" | while read -r d m s; do
    for fit in valid train; do for ro in dim none; do
      echo "python pareto_ssl/multibench/probe.py --enc_dir \$(python $E/registry33.py $d $m $s) --dataset $d --approach 5 --mode validation --film_mode simplex_enc_decomp_R --readout $ro --probe_fit $fit --no_cka --out_dir $O/protocol/$d/${m}_s${s}/fit_${fit}/ro_${ro}"
    done; done; done > "$T/exp33_protocol_$ds.txt"
done
wc -l "$T"/*.txt
