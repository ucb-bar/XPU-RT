#!/bin/bash
# fixpoint.sh SR : copy of k3_mmkopt/scripts/fixpoint.sh on the pass-6 profiles (work/profile_iso.json), interference
# model unchanged (k3_mmkopt/work/interf_model.json); damped f_i = f_(i-1) + (g_i - f_(i-1)) / i, <= 2 % or 8 rounds
set -e
M=/scratch2/dima/k3_kernopt6/memctn; cd $M
K=/scratch2/dima/k3_mmkopt
SR=$1; IM=$K/work/interf_model.json; N=loco=loco,viplanner=vipl,clipseg=clip,da2_depth_2hz=da2,smolvla=svla
T=$K/modelblaster/harness_k3ir/mm_tools.py; P=work/profile_iso.json; SP=$K/work/specs/g_$SR.json
D=work/fix/$SR; rm -rf $D; mkdir -p $D
cp work/sched/iso_$SR.json $D/sched_0.json; prev=""
for i in 1 2 3 4 5 6 7 8; do
  python3 $K/scripts/interf.py factors $D/sched_$((i-1)).json $SP $P $IM $prev --damp $i --out $D/fac_$i.json > $D/fac_$i.txt
  python3 $T gen $P --nodes $N --out $D/gen_$i --factors $D/fac_$i.json
  scripts/solve_int.sh $D/gen_$i $SP $D/sched_$i.json > $D/solve_$i.txt
  echo "round $i: $(cat $D/fac_$i.txt) $(head -1 $D/solve_$i.txt)"
  prev="--prev $D/fac_$i.json"; last=$i
  ch=$(python3 -c "import json;print(json.load(open('$D/fac_$i.json'))['max_rel_change'])")
  [ $i -gt 1 ] && python3 -c "import sys; sys.exit(0 if $ch <= 0.02 else 1)" && { echo "converged at round $i"; break; }
done
python3 $K/scripts/interf.py factors $D/sched_$last.json $SP $P $IM --out $D/fac_resid.json > /dev/null
python3 - $D/fac_$last.json $D/fac_resid.json <<'PY'
import json, sys
f = json.load(open(sys.argv[1]))["factors"]; g = json.load(open(sys.argv[2]))["factors"]
r = max((g[n][k][w][i] / f[n][k][w][i] - 1) for n in g for k in g[n] for w in g[n][k] for i in range(len(g[n][k][w])))
print(f"residual max(g/f)-1 = {r:.4f}")
PY
cp $D/sched_$last.json work/sched/int_$SR.json; cp $D/fac_$last.json work/sched/int_${SR}_factors.json
python3 $T table work/sched/int_$SR.json $SP $K/work/groups.json --nodes $N --out up/tabs/w_int_$SR.txt --epochs 32 --warm 2
rm -rf $D/gen_*
echo "final: rounds=$last table=up/tabs/w_int_$SR.txt"
