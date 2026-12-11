# runtime/gpu_mpc: sampling-MPC rollout engine (DIAL-MPC / MPPI) for the Go1 on the Adreno 623 (OpenCL) and the CPU (NEON).
#   make            -> build/gmpc_bench (GPU + CPU backends), build/libgmpc.a (for the XPU-RT walker)
#   make ref        -> build/libgmpc_ref{64,32}.so (scalar references for scripts/, host only)
#   make cpu        -> build/gmpc_bench_cpu (CPU backend only, no OpenCL)
#   make k3 CROSS=<riscv64-...-> -> build_k3/gmpc_bench_cpu: the CPU backend for the SpacemiT K3 (RVV 1.0 + zvfh, static;
#                      k3-rocky). K3VEC overrides the -march; K3DEF adds defines (-DGMPC_LIBM_FLOOR: the libm floorf
#                      per lane, the phase-A baseline).
# On the board: gcc + the vendor libOpenCL. On the host: OCL=<prefix with include/CL and lib/libOpenCL> (e.g. pocl).
# src/gmpc_gen.h (the straight-line model blocks, ~1 MB) is generated, not committed: the first build runs the tracer
# (tools/gen/trace.cc, a C++17 compiler, ~3 s) and regenerates it when gmpc_model.h / gmpc_idx.h / go1_params.h change.
# Where the board has no C++ compiler, run `make src/gmpc_gen.h` on the host before copying the tree (the vq-integ
# stage.sh does).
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
HDR := src/gmpc_eff.h src/gmpc.h src/gmpc_int.h src/gmpc_idx.h src/gmpc_model.h src/go1_params.h src/gmpc_genrvv.h
all: build/gmpc_bench build/libgmpc.a
build/%_h.h: src/%.h
	mkdir -p build && { echo 'static const char $*_h_src[] ='; \
	  awk '{ gsub(/\\/, "\\\\"); gsub(/"/, "\\\""); print "\"" $$0 "\\n\"" }' $<; echo ';'; } > $@
# the straight-line model blocks (generated; `make gen` forces a regeneration)
# (on the sources, not on build/trace, so a pre-generated header newer than them builds without a C++ compiler)
src/gmpc_gen.h: tools/gen/trace.cc tools/gen/trace_sym.hpp src/gmpc_model.h src/gmpc_idx.h src/go1_params.h
	$(MAKE) build/trace && build/trace > $@.tmp && mv $@.tmp $@
gen: build/trace
	build/trace > src/gmpc_gen.h
genrvv: build/trace_rvv
	build/trace_rvv $(GENRVV_ORDER) $(GENRVV_CAP) > src/gmpc_genrvv.h
build/trace_rvv: tools/gen/trace_rvv.cc tools/gen/trace_sym.hpp src/gmpc_model.h src/gmpc_idx.h src/go1_params.h
	mkdir -p build && $(CXX) -O1 -std=c++17 -DGMPC_TRACE -Isrc -Itools/gen -o $@ tools/gen/trace_rvv.cc
build/trace: tools/gen/trace.cc tools/gen/trace_sym.hpp src/gmpc_model.h src/gmpc_idx.h src/go1_params.h
	mkdir -p build && $(CXX) -O1 -std=c++17 -DGMPC_TRACE -Isrc -Itools/gen -o $@ tools/gen/trace.cc
build/gmpc_cl.h: src/gmpc.cl
	mkdir -p build && { echo 'static const char gmpc_cl_src[] ='; \
	  awk '{ gsub(/\\/, "\\\\"); gsub(/"/, "\\\""); print "\"" $$0 "\\n\"" }' $<; echo ';'; } > $@
build/o/%.o: src/%.c $(HDR) $(GEN)
	mkdir -p build/o && $(CC) $(CFLAGS) $(OCLI) -Isrc -Ibuild -c $< -o $@
build/o/gmpc_cpu.o: src/gmpc_cpu.c $(HDR)
	mkdir -p build/o && $(CC) $(CFLAGS) $(VEC) -ffp-contract=fast -DGMPC_VEC -Isrc -c $< -o $@
OBJ := build/o/gmpc_rt.o build/o/gmpc_cpu.o build/o/gmpc_common.o build/o/gmpc_split.o build/o/gmpc_eff.o
build/libgmpc.a: $(OBJ)
	ar rcs $@ $^
build/gmpc_bench: tools/gmpc_bench.c build/libgmpc.a
	$(CC) $(CFLAGS) -Isrc -o $@ $< build/libgmpc.a $(OCLL) -lpthread -lm
cpu: build/gmpc_bench_cpu
build/gmpc_bench_cpu: tools/gmpc_bench.c src/gmpc_cpu.c src/gmpc_common.c $(HDR)
	mkdir -p build && $(CC) $(CFLAGS) -DGMPC_NO_GPU -Isrc -o $@ tools/gmpc_bench.c build/o/gmpc_cpu.o src/gmpc_common.c -lpthread -lm
# SpacemiT K1 (X60, riscv64; k1-envelope): static CPU-only benches, cross-compiled on the host.
#   make k1 CROSS=<riscv64 glibc prefix>  -> build/k1/gmpc_bench_cpu_rvv    (GCC generic vectors -> RVV, eight samples per
#                                            vector = one VLEN-256 register: 1.3-1.4x over four, plan bytes identical)
#                                            build/k1/gmpc_bench_cpu_scalar (rv64gc: the same source, vectors lowered to scalar)
#   other variants: build/k1/gmpc_bench_cpu_rvv4 (four samples per vector, as NEON), _rvv4t (+ -mtune=spacemit-x60: slower)
CROSS ?= riscv64-unknown-linux-gnu-
K1_rvv4 := -march=rv64gcv_zvfh_zvl256b -mabi=lp64d
K1_rvv4t := $(K1_rvv4) -mtune=spacemit-x60
K1_rvv := $(K1_rvv4) -DGMPC_VL=8
K1_scalar := -march=rv64gc -mabi=lp64d
# k1-opt2: V = fixed-length RVV register type (GMPC_RVVF): selects / sqrt / floor in registers, vector hmap (gathers)
K1_rvvf := $(K1_rvv4) -DGMPC_VL=8 -DGMPC_RVVF -mrvv-vector-bits=zvl
K1_rvvfs := $(K1_rvvf) -DGMPC_RVVF_SCALAR_HMAP
# k1-opt2: fo_group on the generated straight-line RVV blocks (src/gmpc_genrvv.h; regenerate with `make genrvv`)
K1_genrvv := $(K1_rvvf) -DGMPC_GENRVV
K1_genrvvs := $(K1_genrvv) -fno-schedule-insns
K1_profgen := $(K1_genrvv) -DGMPC_PROF
K1_profgens := $(K1_genrvvs) -DGMPC_PROF
K1_genrvvsr := $(K1_genrvvs) -DGMPC_GEN_RCP
# profiling builds (rdtime per fo_group section, one-thread runs): base and rvvf
K1_profbase := $(K1_rvv) -DGMPC_PROF
K1_profrvvf := $(K1_rvvf) -DGMPC_PROF
k1: build/k1/gmpc_bench_cpu_rvv build/k1/gmpc_bench_cpu_scalar
# k1-opt2: the generated straight-line RVV build (gmpc_genrvv.h, order 3, cap 24; -fno-schedule-insns): M3 N256 H25 D4
# 41.2 -> 17.8 ms on 8 harts; plans within the fp32 floor of the fp64 replica, not byte-identical to the rvv build
k1gen: build/k1/gmpc_bench_cpu_genrvvs
build/k1/gmpc_bench_cpu_%: tools/gmpc_bench.c src/gmpc_cpu.c src/gmpc_common.c $(HDR)
	mkdir -p build/k1 && $(CROSS)gcc $(CFLAGS) $(K1_$*) -ffp-contract=fast -DGMPC_VEC -DGMPC_NO_GPU -Isrc -c src/gmpc_cpu.c -o build/k1/gmpc_cpu_$*.o
	$(CROSS)gcc $(CFLAGS) $(K1_$*) -DGMPC_NO_GPU -Isrc -static -o $@ tools/gmpc_bench.c build/k1/gmpc_cpu_$*.o src/gmpc_common.c -lpthread -lm
# K3 (riscv64, cross from the host; k3-rocky): the same split as `cpu`, GMPC_VEC only in gmpc_cpu.c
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
build/libgmpc_cpu.so: tools/gmpc_py_shim.c src/gmpc_cpu.c src/gmpc_common.c src/gmpc_eff.c $(HDR)
	mkdir -p build && $(CC) -O3 -shared -fPIC -DGMPC_VEC -DGMPC_NO_GPU -Isrc -o $@ tools/gmpc_py_shim.c src/gmpc_cpu.c src/gmpc_common.c src/gmpc_eff.c -lpthread -lm
build/libgmpc_ref64.so: src/gmpc_ref.c $(HDR)
	mkdir -p build && $(CC) -O2 -shared -fPIC -DREAL=double -Isrc -o $@ $< -lm
build/libgmpc_ref32.so: src/gmpc_ref.c $(HDR)
	mkdir -p build && $(CC) -O2 -shared -fPIC -DREAL=float -ffp-contract=off -Isrc -o $@ $< -lm
clean:
	rm -rf build build_k3
.PHONY: all ref clean gen genrvv k1 k1gen cpu k3
