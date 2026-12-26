#!/bin/bash
# View of the scores for the unchanged Exp78 functions: links to the original files, and the 5-preference runs under the names E70 (A1, m = 5) and E71 (54E, m = 5), which those functions already accept. The real Exp70/71 files are left out of the view.
O=$(cd "$(dirname "$0")/../../icml_outputs" && pwd); N=$O/exp85; V=$N/view; [ -e "$V" ] && { echo "view exists"; exit 0; }; mkdir -p "$V"
D="exp58 exp64 exp67 exp68b exp69 exp72 exp75 exp7071 exp74"; for x in "$O"/*; do b=$(basename "$x"); case " $D exp85 " in *" $b "*) ;; *) ln -s "$x" "$V/$b";; esac; done
for d in exp58/cells exp64/F/exp58/cells exp64/C/exp58/cells exp67/eval exp68b/eval exp69/tri exp69/mm exp69/mmscores exp69/nn exp69/real exp72/cells exp75 exp74; do [ -d "$O/$d" ] || continue
  (cd "$O/$d" && find . -type f ! -name '*E70*' ! -name '*E71*' ! -name '*54E_iso*' ! -name '*54E_h71*' -print) | while read -r f; do mkdir -p "$V/$d/$(dirname "$f")"; ln -s "$O/$d/$f" "$V/$d/$f"; done
  (cd "$N/$d" 2>/dev/null && find . -type f \( -name '*A1@*' -o -name '*54E@*' -o -name 'A1m5_*' -o -name '54Em5_*' \) -print) | while read -r f; do g=$(sed -E 's/54Em5_/E71_/; s/A1m5_/E70_/; s/54E@/E71@/; s/A1@/E70@/' <<< "$f"); mkdir -p "$V/$d/$(dirname "$g")"; ln -s "$N/$d/$f" "$V/$d/$g"; done; done
for s in 42 43 44; do for p in A1:E70 54E:E71; do a=${p%:*}m5_s$s; b=${p#*:}_s$s; mkdir -p "$V/exp7071/tri/$b/cells"; for f in "$N/tri/$a/cells/"*; do ln -s "$f" "$V/exp7071/tri/$b/cells/$(basename "$f" | sed "s/$a/$b/")"; done; for f in labels.npz tasks.json; do ln -s "$N/tri/$a/$f" "$V/exp7071/tri/$b/$f"; done; done; done
echo "links $(find "$V" -type l | wc -l), E70 $(find "$V" -name '*E70*' | wc -l), E71 $(find "$V" -name '*E71*' | wc -l), broken $(find "$V" -xtype l | wc -l)"
