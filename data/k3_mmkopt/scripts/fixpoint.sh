#!/bin/bash
# fixpoint.sh SR MODEL.json : interference-aware solve of work/specs/g_SR.json by the damped fixed point
# (results/DAMPING.md): f_i = f_(i-1) + (g_i - f_(i-1)) / i, stop at max change <= 2 % or 8 rounds, final = last round
set -e
cd /scratch2/dima/k3_mmkopt
SR=$1; M=$2; N=loco=loco,viplanner=vipl,clipseg=clip,da2_depth_2hz=da2,smolvla=svla
T=modelblaster/harness_k3ir/mm_tools.py; D=work/fix/$SR; rm -rf $D; mkdir -p $D
cp work/sched/iso_$SR.json $D/sched_0.json; prev=""
for i in 1 2 3 4 5 6 7 8; do
  python3 scripts/interf.py factors $D/sched_$((i-1)).json work/specs/g_$SR.json work/profile_iso.json $M $prev --damp $i --out $D/fac_$i.json > $D/fac_$i.txt
  python3 $T gen work/profile_iso.json --nodes $N --out $D/gen_$i --factors $D/fac_$i.json
  scripts/solve.sh $D/gen_$i work/specs/g_$SR.json $D/sched_$i.json > $D/solve_$i.txt
  echo "round $i: $(cat $D/fac_$i.txt) $(head -1 $D/solve_$i.txt)"
  prev="--prev $D/fac_$i.json"; last=$i
  ch=$(python3 -c "import json;print(json.load(open('$D/fac_$i.json'))['max_rel_change'])")
  [ $i -gt 1 ] && python3 -c "import sys; sys.exit(0 if $ch <= 0.02 else 1)" && { echo "converged at round $i"; break; }
done
# self-consistency residual: factors the final schedule's co-runners imply, vs the final factors
python3 scripts/interf.py factors $D/sched_$last.json work/specs/g_$SR.json work/profile_iso.json $M --out $D/fac_resid.json > /dev/null
python3 - $D/fac_$last.json $D/fac_resid.json <<'PY'
import json, sys
f = json.load(open(sys.argv[1]))["factors"]; g = json.load(open(sys.argv[2]))["factors"]
r = max((g[n][k][w][i] / f[n][k][w][i] - 1) for n in g for k in g[n] for w in g[n][k] for i in range(len(g[n][k][w])))
print(f"residual max(g/f)-1 = {r:.4f}")
PY
cp $D/sched_$last.json work/sched/int_$SR.json; cp $D/fac_$last.json work/sched/int_${SR}_factors.json
python3 $T table work/sched/int_$SR.json work/specs/g_$SR.json work/groups.json --nodes $N --out board/up/tabs/w_int_$SR.txt --epochs 32 --warm 2
echo "final: rounds=$last table=board/up/tabs/w_int_$SR.txt"
