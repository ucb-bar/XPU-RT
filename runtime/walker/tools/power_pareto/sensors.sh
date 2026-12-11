#!/bin/bash
# power-pareto: read-only listing of power / energy sensors beyond the board INA232 (main-session ask 2026-12-03)
echo "== iio"; for d in /sys/bus/iio/devices/*; do [ -e $d ] || continue; echo "-- $d $(cat $d/name 2>/dev/null)"; ls $d | grep -i -E "power|curr|volt|energy|in_" | head -40 | tr '\n' ' '; echo; done
echo "== regulators (name / microvolts / microamps)"; for r in /sys/class/regulator/regulator.*; do n=$(cat $r/name 2>/dev/null); a=$(cat $r/microamps 2>/dev/null); v=$(cat $r/microvolts 2>/dev/null); echo "$(basename $r) $n v=$v a=$a"; done | head -80
echo "== power_supply"; for d in /sys/class/power_supply/*; do echo "-- $d"; for f in $d/*_now $d/power_*; do [ -f $f ] && echo "$(basename $f)=$(cat $f 2>&1)"; done; done
echo "== powercap / rapl-like"; ls -R /sys/class/powercap 2>&1 | head -20; ls /sys/devices/virtual/powercap 2>&1 | head
echo "== qcom stats"; ls /sys/kernel/debug/qcom_stats /sys/power 2>&1 | head; ls /sys/bus/platform/drivers | grep -i -E "spmi|adc|pmic|vadc|qcom-spmi|bcl|lmh|rpmh|stats" | head -30
echo "== kgsl gpu power stats"; for f in gpu_clock_stats gpubusy gpu_busy_percentage; do echo "$f: $(cat /sys/class/kgsl/kgsl-3d0/$f 2>&1 | head -c 200)"; done
echo "== hwmon power/energy/curr inputs"; for d in /sys/class/hwmon/hwmon*; do for f in $d/power*_input $d/energy*_input $d/curr*_input; do [ -e $f ] && echo "$(cat $d/name) $(basename $f)=$(cat $f 2>&1)"; done; done
echo "== cpufreq time_in_state readable: $(head -c 80 /sys/devices/system/cpu/cpufreq/policy0/stats/time_in_state 2>&1 | tr '\n' ' ')"
echo "== iio channel labels"; for d in /sys/bus/iio/devices/*; do for f in $d/in_*_label; do [ -e $f ] && echo "$(cat $d/name 2>/dev/null) $(basename $f)=$(cat $f 2>&1) value=$(cat ${f%_label}_input 2>&1)"; done; done | head -60
ls -la /sys/class/regulator 2>&1 | head -5
