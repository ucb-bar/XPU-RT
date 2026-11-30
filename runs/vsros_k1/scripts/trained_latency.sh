#!/bin/bash
# A13a report: isolated latency of the trained mlp_control in fp32 (A13a), fp16 (A13, Zvfh) and int8 (A11 real-rollout
# calibration), cluster 0 hart 0, width 1, same profiling flow as the sweep's profiles (run_model_k1.sh, MB_IR,
# ITERS=5). fp32 also gives the board-side accuracy check (max_rel_err vs the golden in the profile run).
# Not solver inputs; the fp32 solver profile is profile_a8.sh's. Every run holds the K1 board lock.
source /scratch2/dima/vsros_sweep/k1/env.sh
O=$VS/trained_latency; L=$VS/logs/trained_latency; mkdir -p $O $L
export PROFILE_OUT_ROOT=$O/profile
cd $MB_ROOT
for v in fp32:/scratch2/dima/vsros_sweep/a11_mlp/a13a/fp32/k1/mlp_control/fp32 \
         fp16:/scratch2/dima/vsros_sweep/a11_mlp/a13/fp16/k1/mlp_control/fp16 \
         int8:/scratch2/dima/vsros_sweep/a11_mlp/build/mlp_control/int8; do
  q=${v%%:*}; src=${v#*:}; G=$O/$q/mlp_control/$q; mkdir -p $G; cp $src/{graph.json,weights.npz,io.npz} $G/
  while :; do ic=$($VS/scripts/idle_check.sh); mb=$(echo "$ic" | grep -oP 'MAXBUSY=\K[0-9.]+'); awk "BEGIN{exit !($mb < 20)}" && break; sleep 30; done
  flock /scratch2/dima/vsros_sweep/.k1_board env OUT_ROOT=$O/$q MB_IR=$G/graph.json PROFILE_HW_NAME=rvv_x60_c0_$q ITERS=5 \
    timeout 1800 bash scripts/run_model_k1.sh mlp_control $q rvv_x60 0 > $L/mlp_control_$q.log 2>&1
  rc=$?
  t=$(python3 - $PROFILE_OUT_ROOT rvv_x60_c0_$q <<'PY'
import csv, glob, sys
g = glob.glob(f"{sys.argv[1]}/{sys.argv[2]}/**/results.csv", recursive=True)
print("%.4f" % (sum(float(r["mean_time"]) for r in csv.DictReader(open(g[0])))) if g else "nan")
PY
)
  echo "mlp_control $q rc=$rc iso_ms=$t $(grep -aoE 'max_abs_err=[0-9.eE+-]+( max_rel_err=[0-9.eE+-]+)?' $L/mlp_control_$q.log | head -1) $(grep -aE '^PASS|^FAIL|SIGILL|Illegal' $L/mlp_control_$q.log | head -1)"
  flock /scratch2/dima/vsros_sweep/.k1_board timeout 30 ssh k1 "rm -f $MODELBLASTER_K1_REMOTE_ROOT/bin/mlp_control_${q}_rvv_x60_harness*" </dev/null
  rm -rf $O/$q/mlp_control_${q}_rvv_x60_harness*
done
