# source this: vsros_sweep K1 environment (clean tree: XPU-RT 4a86c2b, ModelBlaster 51e4f1bc, branches vsros-k1)
export PATH=/usr/local/bin:/usr/bin:/bin
export VS=/scratch2/dima/vsros_sweep/k1
export MB_ROOT=$VS/modelblaster
export XPURT_ROOT=$VS/xpurt
export PY=/scratch2/dima/k3_rt/venv/bin/python
export CROSS=/scratch2/dima/misc_sw/merlin/riscv-tools-spacemit/spacemit-toolchain-linux-glibc-x86_64-v1.1.2/bin/riscv64-unknown-linux-gnu-
export PATH=/scratch2/dima/k3_rt/venv/bin:$(dirname $CROSS):$PATH
export MODELBLASTER_BOARD=k1
export MODELBLASTER_K1_HOST=k1
export MODELBLASTER_K1_REMOTE_ROOT=/root/dima_vsros_k1
export PYTHONPATH=$MB_ROOT/src:$MB_ROOT
# ViNT: upstream visualnav-transformer (dca7981, read only) for config + checkpoint; models/vint.py
# assumes the XPU-RT submodule layout to find it, so point at it explicitly.
VNT=/scratch/dima/rose-infra/RoSE/soc/sw/xpu-rt/sims/external/visualnav-transformer
export MODELBLASTER_VINT_CFG=$VNT/train/config/vint.yaml MODELBLASTER_VINT_CKPT=$VNT/deployment/model_weights/vint.pth
export PYTHONPATH=$PYTHONPATH:$VNT/train
export PYTHONPATH=$PYTHONPATH:/scratch2/dima/vsros_sweep/k1/pylib  # efficientnet_pytorch (pure python, from lelan venv2) for ViNT
