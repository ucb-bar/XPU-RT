#!/bin/bash
# Rebuild results/runs.jsonl from every saved run stdout (runs/<cell>/<arm>_b<k>[r].txt).
source /scratch2/dima/vsros_sweep/k1/env.sh
out=$VS/results/runs.jsonl.new; : > $out
for d in $VS/runs/${PFX:-k1v}_*/; do c=$(basename $d)
  for f in $d/xpurt_b*.txt $d/ros_b*.txt; do [ -f $f ] || continue
    b=$(basename $f .txt); arm=${b%%_*}; rep=${b#*_b}
    $PY $VS/scripts/parse_run.py $XPURT_ROOT/data/toplevel/vsros_k1/networks_$c.json $arm $f $rep $c >> $out
  done; done
mv $out $VS/results/runs.jsonl; wc -l $VS/results/runs.jsonl
