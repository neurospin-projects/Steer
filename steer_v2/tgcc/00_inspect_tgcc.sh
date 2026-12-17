#!/bin/bash
# READ-ONLY inspection of TGCC Irene from the LOGIN node (no job, no GPU, nothing written except the report file).
#   bash 00_inspect_tgcc.sh            -> prints everything and saves it to ~/tgcc_inspect_<date>.txt (a few KB in HOME)
OUT="$HOME/tgcc_inspect_$(date +%Y%m%d_%H%M).txt"
{
sec() { echo; echo "=================== $*"; }
sec "identity / paths";   echo "user=$USER host=$(hostname)"; id; env | grep -E '^CCC|^ALL_CCC|^OWN_CCC' | sort
sec "projects";           ccc_myproject 2>&1
sec "compuse";            ccc_compuse 2>&1
sec "quota";              ccc_quota 2>&1
sec "partitions";         ccc_mpinfo 2>&1
sec "datadir modules (project shared dirs)"; module avail dfldatadir 2>&1 | head -20; module avail datadir 2>&1 | head -20
sec "python / pytorch / cuda modules"; module avail python3 pytorch cuda 2>&1 | head -60
sec "pytorch/2.4.0 definition"; module show pytorch/2.4.0 2>&1 | head -60
sec "pytorch flavours";   module help pytorch/2.4.0 2>&1 | head -40
sec "ccc_msub options";   ccc_msub -h 2>&1 | head -120
sec "ccc_mprun options";  ccc_mprun -h 2>&1 | head -60
sec "job listing / control commands"; for c in ccc_mpp ccc_mdel ccc_mpeek ccc_mstat ccc_mpinfo squeue sacct sbatch; do printf '%-10s %s\n' "$c" "$(command -v $c || echo MISSING)"; done
sec "queue limits (QoS)"; sacctmgr -n show qos format=name,maxwall,maxjobspu,maxsubmitpu,maxtrespu%40 2>&1 | head -30
sec "partition limits";   scontrol show partition v100l 2>&1 | head -20; scontrol show partition v100xl 2>&1 | head -20; scontrol show partition v100 2>&1 | head -20
sec "outbound network from login (pip reachability)"; timeout 10 python3 -c "import urllib.request;print(urllib.request.urlopen('https://pypi.org/simple/pip/',timeout=8).status)" 2>&1 | tail -1
sec "TGCC docs on the machine"; ls /ccc/products 2>/dev/null | head; ls -d /usr/share/doc/ccc* 2>/dev/null; command -v machine.info && machine.info 2>&1 | head -80
} 2>&1 | tee "$OUT"
echo; echo "saved -> $OUT"
