#!/bin/bash
# Build the v4 device variant of the gmpc CPU planner (copy of the controller's patched ad8e790f tree, its build.sh line
# + the s1cap flags: penetration cap 2 cm, slope clamp 1.0): gmpc/build/libgmpc_s1cap.so
D=$(cd "$(dirname "$0")" && pwd); mkdir -p $D/build
gcc -O3 -march=x86-64-v2 -ffast-math -shared -fPIC -DGMPC_VEC -DGMPC_NO_GPU -DGMPC_PEN_MAX=0.02f -DGMPC_SLOPE_MAX=1.0f -I$D/src -o $D/build/libgmpc_s1cap.so $D/tools/gmpc_py_shim2.c $D/src/gmpc_cpu.c $D/src/gmpc_common.c -lpthread -lm && echo BUILD_OK
