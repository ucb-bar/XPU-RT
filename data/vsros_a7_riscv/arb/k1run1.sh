#!/bin/bash
# A7 K1 arbiter job: ONE board run. vendor = ros2_ort (vendor ORT + SpaceMIT EP default, SCHED_OTHER, no affinity) on the K1
# cfg; xpurt = the K1 agent's A16 static binary (copied into my dir by the job if absent, md5-checked), XPURT_RT_PRIO=0.
# Idle check first (exit 3 if any hart > 20 %); stdout/trace written on the board, gzipped, fetched with retries.
#   k1run1.sh vendor|xpurt FAM NAME CELL   (CELL = the K1 primary cell for the family, e.g. k1a24_3net_full)
set -uo pipefail
A=/scratch2/dima/vsros_sweep/a7_riscv; K=/scratch2/dima/vsros_sweep/k1; R=/root/dima_vsros_a7_k1; S="$ARBITER_SSH"; kind=$1; F=$2; N=$3; C=$4; O=$A/arb/out/$N; mkdir -p $O
ic=$($S 'a=$(grep "^cpu[0-9]" /proc/stat); sleep 2; b=$(grep "^cpu[0-9]" /proc/stat); paste <(echo "$a") <(echo "$b") | awk "{n=NF/2; t1=0;t2=0; for(i=2;i<=n;i++){t1+=\$i; t2+=\$(i+n)}; i1=\$5+\$6; i2=\$(5+n)+\$(6+n); busy=100*(1-(i2-i1)/(t2-t1)); if(busy>m)m=busy} END{printf \"MAXBUSY=%.1f\n\", m}"')
echo "idle $ic"; mb=$(echo "$ic" | grep -oP 'MAXBUSY=\K[0-9.]+'); [ -n "$mb" ] && awk "BEGIN{exit !($mb < 20)}" || { echo BUSY; exit 3; }
$S "mkdir -p $R/x $R/run"
if [ $kind = vendor ]; then
  $S "cat > $R/run/$F.cfg" < $A/k1a16/cfg/$F.cfg
  $S "cd $R/run && AMENT_PREFIX_PATH=/opt/ros/jazzy_prebuilt LD_LIBRARY_PATH=/opt/ros/jazzy_prebuilt/lib ROS_LOCALHOST_ONLY=1 ROS_LOG_DIR=$R/run/roslog ROS_DOMAIN_ID=91 RCUTILS_LOGGING_USE_STDOUT=0 timeout -k 5 120 $R/board/ros2_ort --cfg $R/run/$F.cfg --out $R/run/$N.trace.txt --board k1 > $R/run/$N.stdout 2>&1; echo rc=\$? >> $R/run/$N.stdout"
  files="$N.trace.txt $N.stdout"
else
  B=$K/bins/$C/xpurtcp_$C; want=$(md5sum $B | cut -c1-32)
  have=$($S "md5sum $R/x/xpurtcp_$C 2>/dev/null | cut -c1-32")
  [ "$have" = "$want" ] || { $S "cat > $R/x/xpurtcp_$C && chmod +x $R/x/xpurtcp_$C" < $B; }
  $S "cd $R/x && ulimit -n 8192 && XPURT_RT_PRIO=0 timeout -k 5 120 ./xpurtcp_$C > $R/run/$N.stdout 2>&1; echo rc=\$? >> $R/run/$N.stdout"
  files="$N.stdout"
fi
source $A/arb/jobs/k1fetch.sh
for f in $files; do k1fetch $R/run/$f $O/$f || { echo FETCH_FAILED $f; exit 4; }; done
grep -q "rc=0" $O/$N.stdout && echo "JOBRC $N rc=0" || { echo "JOBRC $N rc=1"; exit 1; }
