#!/bin/bash
# Copies the scores of Exp70, 71, 72, 75, 77 from Jean Zay. MM-IMDb models get the short names E70, E71 locally. Nothing is deleted; existing files are kept.
R=jeanzay:/lustre/fsn1/projects/rech/miu/ulq59dy/icml_v2/icml_outputs; O=/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs; T=$O/exp7071/raw; mkdir -p $T/exp70 $T/exp71 $O/exp7071/tri $O/exp77 $O/exp72/cells $O/exp75
rsync -a --exclude features --exclude '*tmp*' $R/exp7071/tri/ $O/exp7071/tri/; rsync -a --exclude '*tmp*' $R/exp77/ $O/exp77/; rsync -a --exclude '*tmp*' $R/exp72/cells/ $O/exp72/cells/; rsync -a --ignore-existing --exclude '*tmp*' $R/exp75/ $O/exp75/
rsync -a --include '*_s4?/' --include 'E7?_s4?.npz' --exclude '*' $R/exp69/tri/ $O/exp69/tri/
for e in 70 71; do rsync -a --exclude '*tmp*' $R/exp$e/eval $T/exp$e/ 2>/dev/null; rsync -a --include '*/' --include '*.json' --exclude '*' $R/exp$e/exp58/runs/mmimdb/ $T/exp$e/runs/ 2>/dev/null; n=$([ $e = 70 ] && echo iso || echo h71)
  for d in exp69/mm exp69/mmscores exp75/mm exp68b/eval exp74/mm; do mkdir -p $T/$d; rsync -a --include "54E_$n@*" --exclude '*' $R/$d/ $T/$d/ 2>/dev/null; for f in $T/$d/54E_$n@*; do [ -e "$f" ] && mkdir -p $O/$d && cp -n "$f" "$O/$d/$(basename "$f" | sed "s/54E_$n/E$e/")"; done; done
  for t in A B; do for f in $T/exp$e/eval/$t/54E_$n@*; do [ -e "$f" ] && cp -n "$f" "$O/exp67/eval/$t/$(basename "$f" | sed "s/54E_$n/E$e/")"; done; done; done
rsync -a --include 'E7?@*' --exclude '*' $R/exp74/tri/ $O/exp74/tri/ 2>/dev/null
for r in iso_54E h71heads_54B; do for s in 42 43 44; do mkdir -p $O/exp7071/logs; rsync -a $R/checkpoints/steer_exp50_${r}_s$s/train_log.json $O/exp7071/logs/tri_${r}_s$s.json 2>/dev/null; rsync -a $R/checkpoints/steer_exp50_${r}_s$s/config.json $O/exp7071/logs/tri_${r}_s${s}_config.json 2>/dev/null; done; done
rm -f $O/exp75/mm/54E_iso@* $O/exp75/mm/54E_h71@*   # copies under the long names made by the general rsync above; the originals stay in $T
echo "tri $(ls $O/exp7071/tri | wc -l) av $(ls $O/exp72/cells | grep -c 54E) swap $(ls $O/exp77 | grep -c json) mm E70 $(ls $O/exp69/mmscores | grep -c E70) E71 $(ls $O/exp69/mmscores | grep -c E71)"
rsync -a $R/exp78/ $O/exp78/
# Exp79 (CLIP = shared, GMC): scores only
for d in exp58/cells exp63 exp64/F/exp58/cells exp64/C/exp58/cells exp64/F/exp63 exp64/C/exp63 exp69/nn; do rsync -a --ignore-existing --include '*/' --include '*shared@*' --include '*GMC@*' --exclude '*' $R/$d/ $O/$d/; done
rsync -a --include 'GMC@*' --exclude '*' $R/exp69/mmscores/ $O/exp69/mmscores/; for t in A B; do rsync -a --include 'GMC@*' --exclude '*' $R/exp67/eval/$t/ $O/exp67/eval/$t/; done
echo "exp79: own $(ls $O/exp58/cells/*/ | grep -cE 'exp58__(shared|GMC)@') F, C $(ls $O/exp64/[FC]/exp58/cells/*/ | grep -cE '(shared|GMC)@') nn $(ls $O/exp69/nn/*/ | grep -cE '(shared|GMC)@') av $(ls $O/exp72/cells | grep -c GMC) mm $(ls $O/exp75/mm | grep -cE '(shared|GMC)@')"
