# runtime/gpu_mpc: sampling-MPC rollout engine (DIAL-MPC / MPPI) for the Go1 on the Adreno 623 (OpenCL) and the CPU (NEON).
#   make            -> build/gmpc_bench (GPU + CPU backends), build/libgmpc.a (for the XPU-RT walker)
#   make ref        -> build/libgmpc_ref{64,32}.so (scalar references for scripts/, host only)
#   make cpu        -> build/gmpc_bench_cpu (CPU backend only, no OpenCL)
#   make k3 CROSS=<riscv64-...-> -> build_k3/gmpc_bench_cpu: the CPU backend for the SpacemiT K3 (RVV 1.0 + zvfh, static;
#                      k3-rocky). K3VEC overrides the -march; K3DEF adds defines (-DGMPC_LIBM_FLOOR: the libm floorf
#                      per lane, the phase-A baseline).
# On the board: gcc + the vendor libOpenCL. On garden: OCL=<prefix with include/CL and lib/libOpenCL> (e.g. pocl).
CC ?= gcc
CFLAGS ?= -O3 -Wall -Wno-unused-function
ARCH := $(shell uname -m)
ifeq ($(ARCH),aarch64)
VEC := -march=armv8.2-a+fp16 -mtune=cortex-a78
endif
OCLI := $(if $(OCL),-I$(OCL)/include)
comma := ,
OCLL := $(if $(OCL),-L$(OCL)/lib -Wl$(comma)-rpath$(comma)$(OCL)/lib) -lOpenCL
GEN := build/gmpc_gen_h.h build/gmpc_model_h.h build/gmpc_idx_h.h build/go1_params_h.h build/gmpc_cl.h
HDR := src/gmpc.h src/gmpc_int.h src/gmpc_idx.h src/gmpc_model.h src/go1_params.h
all: build/gmpc_bench build/libgmpc.a
build/%_h.h: src/%.h
	mkdir -p build && { echo 'static const char $*_h_src[] ='; \
	  awk '{ gsub(/\\/, "\\\\"); gsub(/"/, "\\\""); print "\"" $$0 "\\n\"" }' $<; echo ';'; } > $@
# the straight-line model blocks (committed; regenerate with `make gen` after editing gmpc_model.h)
gen: build/trace
	build/trace > src/gmpc_gen.h
build/trace: tools/gen/trace.cc tools/gen/trace_sym.hpp src/gmpc_model.h src/gmpc_idx.h src/go1_params.h
	mkdir -p build && $(CXX) -O1 -std=c++17 -DGMPC_TRACE -Isrc -Itools/gen -o $@ tools/gen/trace.cc
build/gmpc_cl.h: src/gmpc.cl
	mkdir -p build && { echo 'static const char gmpc_cl_src[] ='; \
	  awk '{ gsub(/\\/, "\\\\"); gsub(/"/, "\\\""); print "\"" $$0 "\\n\"" }' $<; echo ';'; } > $@
build/o/%.o: src/%.c $(HDR) $(GEN)
	mkdir -p build/o && $(CC) $(CFLAGS) $(OCLI) -Isrc -Ibuild -c $< -o $@
build/o/gmpc_cpu.o: src/gmpc_cpu.c $(HDR)
	mkdir -p build/o && $(CC) $(CFLAGS) $(VEC) -ffp-contract=fast -DGMPC_VEC -Isrc -c $< -o $@
OBJ := build/o/gmpc_rt.o build/o/gmpc_cpu.o build/o/gmpc_common.o build/o/gmpc_split.o
build/libgmpc.a: $(OBJ)
	ar rcs $@ $^
build/gmpc_bench: tools/gmpc_bench.c build/libgmpc.a
	$(CC) $(CFLAGS) -Isrc -o $@ $< build/libgmpc.a $(OCLL) -lpthread -lm
cpu: build/gmpc_bench_cpu
build/gmpc_bench_cpu: tools/gmpc_bench.c build/o/gmpc_cpu.o src/gmpc_common.c $(HDR)
	mkdir -p build && $(CC) $(CFLAGS) -DGMPC_NO_GPU -Isrc -o $@ tools/gmpc_bench.c build/o/gmpc_cpu.o src/gmpc_common.c -lpthread -lm
# K3 (riscv64, cross from garden): the same split as `cpu`, GMPC_VEC only in gmpc_cpu.c
K3CC = $(CROSS)gcc
K3VEC ?= -march=rv64gcv_zfh_zvfh -mabi=lp64d
K3DEF ?=
K3PL = -DK3_AI_CPU_FIRST=8
k3: build_k3/gmpc_bench_cpu
build_k3/o/gmpc_cpu.o: src/gmpc_cpu.c $(HDR) ../k3_place.h
	mkdir -p build_k3/o && $(K3CC) $(CFLAGS) $(K3VEC) $(K3DEF) -fno-math-errno -ffp-contract=fast $(K3PL) -DGMPC_VEC -DGMPC_NO_GPU -Isrc -c $< -o $@
build_k3/gmpc_bench_cpu: tools/gmpc_bench.c build_k3/o/gmpc_cpu.o src/gmpc_common.c $(HDR)
	$(K3CC) $(CFLAGS) $(K3VEC) $(K3PL) -DGMPC_NO_GPU -Isrc -static -o $@ tools/gmpc_bench.c build_k3/o/gmpc_cpu.o src/gmpc_common.c -lpthread -lm
ref: build/libgmpc_ref64.so build/libgmpc_ref32.so build/libgmpc_cpu.so
# host CPU backend for ctypes (scripts/closed_loop.py)
build/libgmpc_cpu.so: tools/gmpc_py_shim.c src/gmpc_cpu.c src/gmpc_common.c $(HDR)
	mkdir -p build && $(CC) -O3 -shared -fPIC -DGMPC_VEC -DGMPC_NO_GPU -Isrc -o $@ tools/gmpc_py_shim.c src/gmpc_cpu.c src/gmpc_common.c -lpthread -lm
build/libgmpc_ref64.so: src/gmpc_ref.c $(HDR)
	mkdir -p build && $(CC) -O2 -shared -fPIC -DREAL=double -Isrc -o $@ $< -lm
build/libgmpc_ref32.so: src/gmpc_ref.c $(HDR)
	mkdir -p build && $(CC) -O2 -shared -fPIC -DREAL=float -ffp-contract=off -Isrc -o $@ $< -lm
clean:
	rm -rf build build_k3
.PHONY: all ref clean gen cpu k3
