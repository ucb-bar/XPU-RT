# runtime/gpu_mpc: sampling-MPC rollout engine (DIAL-MPC / MPPI) for the Go1 on the Adreno 623 (OpenCL) and the CPU (NEON).
#   make            -> build/gmpc_bench (GPU + CPU backends), build/libgmpc.a (for the XPU-RT walker)
#   make ref        -> build/libgmpc_ref{64,32}.so (scalar references for scripts/, host only)
#   make cpu        -> build/gmpc_bench_cpu (CPU backend only, no OpenCL)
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
HDR := src/gmpc.h src/gmpc_int.h src/gmpc_idx.h src/gmpc_model.h src/go1_params.h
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
build/gmpc_bench_cpu: tools/gmpc_bench.c src/gmpc_cpu.c src/gmpc_common.c $(HDR)
	mkdir -p build && $(CC) $(CFLAGS) -DGMPC_NO_GPU -Isrc -o $@ tools/gmpc_bench.c build/o/gmpc_cpu.o src/gmpc_common.c -lpthread -lm
ref: build/libgmpc_ref64.so build/libgmpc_ref32.so build/libgmpc_cpu.so
# host CPU backend for ctypes (scripts/closed_loop.py)
build/libgmpc_cpu.so: tools/gmpc_py_shim.c src/gmpc_cpu.c src/gmpc_common.c $(HDR)
	mkdir -p build && $(CC) -O3 -shared -fPIC -DGMPC_VEC -DGMPC_NO_GPU -Isrc -o $@ tools/gmpc_py_shim.c src/gmpc_cpu.c src/gmpc_common.c -lpthread -lm
build/libgmpc_ref64.so: src/gmpc_ref.c $(HDR)
	mkdir -p build && $(CC) -O2 -shared -fPIC -DREAL=double -Isrc -o $@ $< -lm
build/libgmpc_ref32.so: src/gmpc_ref.c $(HDR)
	mkdir -p build && $(CC) -O2 -shared -fPIC -DREAL=float -ffp-contract=off -Isrc -o $@ $< -lm
clean:
	rm -rf build
.PHONY: all ref clean gen
