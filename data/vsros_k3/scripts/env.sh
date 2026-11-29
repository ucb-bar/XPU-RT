# source this: vsros_sweep K3 environment (clean tree: XPU-RT 4a86c2b, ModelBlaster 51e4f1bc, branches vsros-k3)
export PATH=/usr/local/bin:/usr/bin:/bin
export VS=/scratch2/dima/vsros_sweep/k3
export MB_ROOT=$VS/modelblaster
export XPURT_ROOT=$VS/xpurt
export PY=/scratch2/dima/k3_rt/venv/bin/python
export CROSS=/scratch2/dima/misc_sw/merlin/riscv-tools-spacemit/spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin/riscv64-unknown-linux-gnu-
export PATH=/scratch2/dima/k3_rt/venv/bin:$(dirname $CROSS):$PATH
export MODELBLASTER_BOARD=k3
export MODELBLASTER_K3_HOST=root@10.0.3.2
export MODELBLASTER_K3_REMOTE_ROOT=/root/dima_k3_vsros/mbm
export MODELBLASTER_REMOTE_WRAP=/root/dima_k3_vsros/guard.sh
export K3RT_ENVLOG=/root/dima_k3_vsros/logs/env.log
export XPURT_CODEGEN_CONTRACT=$MB_ROOT/cores/codegen_contract.json
export XPURT_UNIFORM_PACKED_WIDTH=1
export PYTHONPATH=$MB_ROOT/src:$MB_ROOT
