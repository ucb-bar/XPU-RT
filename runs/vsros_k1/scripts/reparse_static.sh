#!/bin/bash
# Rebuild results/runs_static.jsonl from runs_static/<cell>/<arm>_b<k>[r].txt (A16 sessions).
source /scratch2/dima/vsros_sweep/k1/env.sh
out=$VS/results/runs_static.jsonl.new; : > $out
for d in $VS/runs_static/*/; do c=$(basename $d)
  for f in $d/*_b*.txt; do [ -f $f ] || continue
    b=$(basename $f .txt); arm=${b%%_b*}; rep=${b##*_b}
    $PY $VS/scripts/parse_run.py $XPURT_ROOT/data/toplevel/vsros_k1/networks_$c.json $arm $f $rep $c >> $out
  done; done
mv $out $VS/results/runs_static.jsonl; wc -l $VS/results/runs_static.jsonl
