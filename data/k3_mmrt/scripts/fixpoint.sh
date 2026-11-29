#!/bin/bash
# fixpoint.sh SR MODEL.json : interference-aware solve of work/specs/g_SR.json by fixed point (DESIGN.md s4)
# rounds: solve -> factors (max over instances, monotone) -> gen tree -> re-solve, until max change <= 2 % or 4 rounds
set -e
cd /scratch2/dima/k3_mmrt
SR=$1; M=$2; N=loco=loco,viplanner=vipl,clipseg=clip,da2_depth_2hz=da2,smolvla=svla
T=modelblaster/harness_k3ir/mm_tools.py; D=work/fix/$SR; rm -rf $D; mkdir -p $D
cp work/sched/iso_$SR.json $D/sched_0.json; prev=""
for i in 1 2 3 4; do
  python3 scripts/interf.py factors $D/sched_$((i-1)).json work/specs/g_$SR.json work/profile_iso.json $M $prev --out $D/fac_$i.json > $D/fac_$i.txt
  python3 $T gen work/profile_iso.json --nodes $N --out $D/gen_$i --factors $D/fac_$i.json
  scripts/solve.sh $D/gen_$i work/specs/g_$SR.json $D/sched_$i.json > $D/solve_$i.txt
  echo "round $i: $(cat $D/fac_$i.txt) $(head -1 $D/solve_$i.txt)"
  prev="--prev $D/fac_$i.json"; last=$i
  ch=$(python3 -c "import json;print(json.load(open('$D/fac_$i.json'))['max_rel_change'])")
  python3 -c "import sys; sys.exit(0 if $ch <= 0.02 else 1)" && break
done
# keep the round with the fewest solver window misses (ties: the later, more conservative round)
best=$(for i in $(seq 1 $last); do m=$(grep -o "misses=[0-9]*" $D/solve_$i.txt | head -1 | cut -d= -f2); echo "$m $((100-i)) $i"; done | sort -n | head -1 | cut -d' ' -f3)
echo "selected round $best"
cp $D/sched_$best.json work/sched/int_$SR.json; cp $D/fac_$best.json work/sched/int_${SR}_factors.json
python3 $T table work/sched/int_$SR.json work/specs/g_$SR.json work/groups.json --nodes $N --out board/up/tabs/w_int_$SR.txt --epochs 32 --warm 2
echo "final: rounds=$last table=board/up/tabs/w_int_$SR.txt"
