#!/bin/bash
# PREDECLARE A11/A13a spot-check on K1 for mlp_control_sa, mlp_control_sf (old int8 vs A11 real-rollout int8,
# a11_mlp/build) and fastdepth (old vs A8, a8_recal/build): per (network, cluster, width) 10 alternating
# old/new isolated runs (r01 old, r02 new, ..., r20 new) with the board's own profiling flow (run_model_k1.sh, MB_IR on
# the staged IR: old = the sweep's build/k1, new = a8_recal/build); verdict: |median(new) - median(old)| / median(old)
# <= max(3 %, (max - min) / median of the 10 old runs). Extends a8_recal/scripts/spot_board.sh (4 runs) to 10 + 10;
# same configurations (c0 w1, c0 w4, c1 w1, c1 w4), own OUT_ROOT / profile dirs (a8_recal/k1/prof11), every run under
# flock /scratch2/dima/vsros_sweep/.k1_board plus the sweep's idle check.
A=/scratch2/dima/vsros_sweep/a8_recal
source /scratch2/dima/vsros_sweep/k1/env.sh; STAGE=$MB_ROOT/build/k1; TGT=rvv_x60
export MODELBLASTER_K1_REMOTE_ROOT=/root/dima_a8_k1
CFGS="c0:1:0 c0:4:0-3 c1:1:4 c1:4:4-7"
mkdir -p $A/logs/k1_a11; cd $MB_ROOT
for m in ${NETS:-mlp_control_sa mlp_control_sf fastdepth}; do
  for cfg in $CFGS; do
    IFS=: read k w cores <<< "$cfg"
    for i in $(seq -w 1 ${NRUNS:-20}); do
      b=old; [ $((10#$i % 2)) = 0 ] && b=new
      P=$A/k1/${TAG:-prof11}/r${i}_${k}_w$w; O=$A/k1/${TAG:-a11}_$b
      [ "$(python3 $A/scripts/sum_any.py $P $m)" != nan ] && continue
      G=$O/$m/int8; mkdir -p $G; src=$STAGE/$m/int8
      if [ $b = new ] && [ -n "${NEWROOT:-}" ]; then src=$NEWROOT/$m/int8
      elif [ $b = new ]; then case $m in mlp_control_s[abf]) src=/scratch2/dima/vsros_sweep/a11_mlp/build/$m/int8;; *) src=$A/build/$m/int8;; esac; fi
      for f in graph.json weights.npz io.npz; do cmp -s $src/$f $G/$f || cp $src/$f $G/$f; done
      log=$A/logs/k1_a11/r${i}_${m}_${b}_${k}_w$w.log
      while :; do ic=$(/scratch2/dima/vsros_sweep/k1/scripts/idle_check.sh); mb=$(echo "$ic" | grep -oP 'MAXBUSY=\K[0-9.]+')
        awk "BEGIN{exit !($mb < 20)}" && break; sleep 30; done
      if [ $w = 1 ]; then
        flock /scratch2/dima/vsros_sweep/.k1_board env OUT_ROOT=$O PROFILE_OUT_ROOT=$P MB_IR=$G/graph.json ITERS=5 PROFILE_HW_NAME=rvv_x60_$k \
          timeout 3000 bash scripts/run_model_k1.sh $m int8 $TGT $cores > $log 2>&1
      else
        flock /scratch2/dima/vsros_sweep/.k1_board env OUT_ROOT=$O PROFILE_OUT_ROOT=$P MB_IR=$G/graph.json ITERS=5 MB_CORES=$cores MB_SHARD_FACTOR=$w \
          timeout 3000 bash scripts/run_model_k1.sh $m int8 $TGT ${cores%%-*} > $log 2>&1
      fi
      echo "k1 r$i $m $b $k w$w rc=$? $(python3 $A/scripts/sum_any.py $P $m) ms"
      rm -rf $O/${m}_int8_*_harness* 2>/dev/null
    done
  done
done
flock /scratch2/dima/vsros_sweep/.k1_board timeout 60 ssh k1 "rm -rf /root/dima_a8_k1" </dev/null
python3 - <<'PY'
import csv, statistics as st, subprocess
A = "/scratch2/dima/vsros_sweep/a8_recal"
rows = []
import os
for m in os.environ.get("NETS", "mlp_control_sa mlp_control_sf fastdepth").split():
    for k, w in (("c0", 1), ("c0", 4), ("c1", 1), ("c1", 4)):
        N = int(os.environ.get("NRUNS", "20")); TAG = os.environ.get("TAG", "prof11")
        t = lambda i: float(subprocess.run(["python3", f"{A}/scripts/sum_any.py", f"{A}/k1/{TAG}/r{i:0{len(str(N))}d}_{k}_w{w}", m], capture_output=True, text=True).stdout.strip() or "nan")
        old = [t(i) for i in range(1, N + 1, 2)]; new = [t(i) for i in range(2, N + 1, 2)]
        mo, mn = st.median(old), st.median(new)
        d = abs(mn - mo) / mo; s = (max(old) - min(old)) / mo; tol = max(0.03, s)
        rows.append(dict(board="k1", network=m, kind=k, width=w, n_old=len(old), n_new=len(new), median_old_ms=round(mo, 5),
                         median_new_ms=round(mn, 5), delta_pct=round(100 * d, 3), old_spread_pct=round(100 * s, 3),
                         tol_pct=round(100 * tol, 3), verdict="PASS" if d <= tol else "FAIL", old_runs=" ".join(f"{x:.5f}" for x in old),
                         new_runs=" ".join(f"{x:.5f}" for x in new)))
with open(f"{A}/results/spot_k1_{os.environ.get('TAG', 'prof11').replace('prof11', 'a11')}.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
for r in rows:
    print(f"{r['network']:12s} {r['kind']} w{r['width']} old {r['median_old_ms']} new {r['median_new_ms']} delta {r['delta_pct']}% spread {r['old_spread_pct']}% tol {r['tol_pct']}% {r['verdict']}")
PY
echo SPOT_A11_DONE
