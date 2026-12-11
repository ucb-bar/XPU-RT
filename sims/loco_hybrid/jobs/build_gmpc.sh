#!/bin/bash
# build_gmpc.sh: Dima's isaac gmpc host planner (gmpc/build.sh line: v4 device variant, s1cap flags) built from his tree
# into $OUT/gmpc, so his build/ is not written.
D=$IH/gmpc; mkdir -p $OUT/gmpc
gcc -O3 -march=x86-64-v2 -ffast-math -shared -fPIC -DGMPC_VEC -DGMPC_NO_GPU -DGMPC_PEN_MAX=0.02f -DGMPC_SLOPE_MAX=1.0f -I$D/src \
  -o $GMPC_LIB $D/tools/gmpc_py_shim2.c $D/src/gmpc_cpu.c $D/src/gmpc_common.c -lpthread -lm && echo BUILD_OK
