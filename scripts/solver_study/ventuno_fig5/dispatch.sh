#!/usr/bin/env bash
# VENTUNO Q solver sweep (port of k3fb/runs/k3_fig5/dispatch.sh): 90 workload-arms x 14 solvers, 12 jobs in parallel.
R=/scratch2/kris/solver_sweeps/ventuno_fig5; cd $R
export XPURT_CODE_ROOT=/scratch2/kris/xpu-rt-ventuno XPURT_DATA_ROOT=$R/data XPURT_CPSAT_PYTHON=/scratch2/kris/xpu-rt-hil/.venv/bin/python
P=/scratch2/kris/xpu-rt-hil/.venv/bin/python
job() { arm=$1; n=$2; s=$3; o="out/${arm}__${n}__${s//:/-}.json"; [ -s "$o" ] && return; timeout ${JOB_TIMEOUT:-300} $P runner.py --arm $arm --name $n --solver $s --out "$o" > "out/${arm}__${n}__${s//:/-}.log" 2>&1; }
export -f job; export R P JOB_TIMEOUT
cat ${JOBS:-jobs.txt} | xargs -P ${PAR:-12} -L 1 bash -c 'job $0 $1 $2'
echo DONE
