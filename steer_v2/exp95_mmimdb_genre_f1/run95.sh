#!/bin/bash
# Exp95: pull new scores, redo analysis, tables, figures and report. Methods finished since the last run enter by themselves
cd "$(dirname "$0")" || exit 1; R=jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2; rsync -a --exclude '*.tmp*' $R/icml_outputs/exp95/ ../../icml_outputs/exp95/
[ "$1" = text ] || OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore ../../general_env/bin/python ana95.py | tail -1
python3 tab95.py > /dev/null && python3 fig95.py && python3 rep95.py && rsync -a report95.tex tables figures $R/tmp_tex95/ && ssh -o BatchMode=yes jeanzay 'bash -l -c "cd \$SCRATCH/icml_v2/tmp_tex95; module load texlive/20240312 2>/dev/null; for i in 1 2; do pdflatex -interaction=nonstopmode report95.tex > l.txt; done; grep -E \"^!|undefined|Output written\" l.txt | head -5"' && rsync -a $R/tmp_tex95/report95.pdf EXP95_report_the_F1_advantage_on_MMIMDb_depends_on_the_released_probe.pdf
