#!/bin/bash
# Write PROVENANCE.txt: commits, tracked changes, toolchain, md5s, board state.
source /scratch2/dima/vsros_sweep/k1/env.sh
P=$VS/PROVENANCE.txt
{
echo "vsros_sweep K1 provenance, written $(date -u -Is)"
echo "== code"
for r in $XPURT_ROOT $MB_ROOT; do
  echo "$r: branch $(git -C $r rev-parse --abbrev-ref HEAD) HEAD $(git -C $r rev-parse HEAD) ($(git -C $r log -1 --format=%s))"
  echo "  tracked changes: $(git -C $r status --porcelain --untracked-files=no | wc -l)"; git -C $r status --porcelain --untracked-files=no | sed 's/^/    /'
done
echo "XPU-RT 4a86c2b = k3-models-sched-fixes (clean ucb-bar/XPU-RT history); ModelBlaster 51e4f1bc = k3-models-xpurt (the pin's line). Worktrees made with git worktree add from /scratch2/dima/land/{XPU-RT,modelblaster}."
echo "ViNT (not used: int8 extract fails on the clean tree): upstream visualnav-transformer $(git -C /scratch/dima/rose-infra/RoSE/soc/sw/xpu-rt/sims/external/visualnav-transformer rev-parse --short HEAD)"
echo "== toolchain / env"
echo "CROSS ${CROSS} ($(${CROSS}gcc --version | head -1))"
echo "python $PY ($($PY --version)); ortools $($PY -c 'import ortools;print(ortools.__version__)')"
echo "board g++: $(timeout 30 ssh k1 'g++ --version | head -1' </dev/null)"
echo "== study scripts (md5)"; (cd $VS && md5sum scripts/*.sh scripts/*.py ros/ros2_k1_vs.cpp env.sh)
echo "== specs (md5)"; (cd $XPURT_ROOT/data/toplevel/vsros_k1 && md5sum *.json)
echo "== profiles (solver inputs; md5)"; (cd $XPURT_ROOT/gen_k1c && find profile -name results.csv | sort | xargs md5sum)
echo "== dispatch graphs (md5)"; (cd $XPURT_ROOT/gen_k1c && find vmfb -name '*.json' | sort | xargs md5sum)
echo "== staged IRs (md5 of graph.json / weights.npz / io.npz)"; (cd $MB_ROOT/build/k1 && md5sum */int8/graph.json */int8/weights.npz */int8/io.npz)
echo "== binaries"
for d in $VS/bins/*/; do c=$(basename $d); echo "-- $c"; cat $d/xpurt_md5.txt 2>/dev/null | sed "s|$VS/||"; echo "  ros (board-linked): $(cat $d/ros_md5.txt 2>/dev/null)"; echo "  ros objects (= walker build objects, md5 in bins/$c/ros_objs/objs.md5): $(md5sum $d/ros_objs/objs.md5 2>/dev/null | cut -c1-32)"; done
echo "== board state"
timeout 60 ssh k1 'uname -a; uptime; for c in 0 4; do echo "cpu$c gov=$(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor) cur=$(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq)"; done; cat /sys/class/thermal/thermal_zone0/temp; df -h / | tail -1; ls /opt/ros; grep -m1 -i version /opt/ros/jazzy_prebuilt/share/rclcpp/package.xml' </dev/null
echo "Idle checks before every block: logs/idle_runs.log (per-core busy % over 2 s from /proc/stat)."
} > $P 2>&1
echo wrote $P
