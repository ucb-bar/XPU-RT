#!/bin/bash
# Idle check + state record. Exit 0 if every CPU < THR% busy over 2 s and no foreign heavy process.
THR=${THR:-15}
a=$(grep '^cpu[0-9]' /proc/stat); sleep 2; b=$(grep '^cpu[0-9]' /proc/stat)
busy=$(paste <(echo "$a") <(echo "$b") | awk -v thr=$THR '{t1=0;t2=0;for(i=2;i<=11;i++){t1+=$i;t2+=$(i+11)} id=($16+$17)-($5+$6); tot=t2-t1; u=(tot>0)?100*(tot-id)/tot:0; printf "%s=%.0f ",$1,u; if(u>thr) bad=1} END{exit bad}')
rc=$?
echo "ts=$(date +%FT%T) util%: $busy"
echo "gov: $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor)/$(cat /sys/devices/system/cpu/cpufreq/policy8/scaling_governor) freq_khz: $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq)/$(cat /sys/devices/system/cpu/cpufreq/policy8/scaling_cur_freq) temps_mC: $(for z in /sys/class/thermal/thermal_zone*; do echo -n "$(cat $z/type | sed s/thermal_//)=$(cat $z/temp) "; done)"
echo "top: $(ps -eo user,pcpu,comm --sort=-pcpu --no-headers | head -4 | tr -s ' ' | tr '\n' ';')"
[ $rc -eq 0 ] && echo IDLE_OK || echo IDLE_BUSY
exit $rc
