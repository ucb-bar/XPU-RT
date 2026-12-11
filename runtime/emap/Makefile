# runtime/emap: robot-centric elevation map (MiniMap port) on the CPU (NEON + OpenMP) and the Adreno GPU (OpenCL).
#   make          -> build/emap_bench (CPU + GPU backends), build/libemap.a
#   make cpu      -> build/emap_bench_cpu (CPU backend only, no OpenCL)
#   make so       -> build/libemap_cpu.so (CPU backend only; ctypes reference checks, scripts/vis_check.py)
#   make k3 CROSS=<riscv64-...-> -> build_k3/emap_bench_cpu: the CPU backend for the SpacemiT K3 (RVV 1.0, static,
#                    -ffp-contract=off so the binning matches NEON's separate multiplies and adds; k3-rocky).
#                    K3DEF=-DEMAP_SCALAR selects the scalar row_points instead of RVV.
#   make serve    -> build/emap_serve (host); make k3serve CROSS=.. -> build_k3/emap_serve: tools/emap_serve.c, the map
#                    server's board side (sims/loco_hybrid; k3-rocky env)
#   make walker [CROSS=..] -> build/libemap_cpu.a (host) and, with CROSS, build_k3/libemap.a: the CPU backend for the
#                    XPU-RT walker's emap form (runtime/walker make host / k3 EM=<this directory>)
# On the board: gcc + the vendor libOpenCL. Elsewhere: OCL=<prefix with include/CL and lib/libOpenCL> (e.g. pocl).
CC ?= gcc
CFLAGS ?= -O3 -Wall -Wno-unused-function
ARCH := $(shell uname -m)
ifeq ($(ARCH),aarch64)
VEC := -march=armv8.2-a+fp16 -mtune=cortex-a78
endif
OCLI := $(if $(OCL),-I$(OCL)/include)
comma := ,
OCLL := $(if $(OCL),-L$(OCL)/lib -Wl$(comma)-rpath$(comma)$(OCL)/lib) -lOpenCL
HDR := src/emap.h src/emap_int.h
# emap_vis.c (visibility cleanup rays) without contraction: every multiply / add rounds as in the torch reference
NOFMA := -ffp-contract=off
all: build/emap_bench build/libemap.a
build/emap_cl.h: src/emap.cl
	mkdir -p build && { echo 'static const char emap_cl_src[] ='; \
	  awk '{ gsub(/\\/, "\\\\"); gsub(/"/, "\\\""); print "\"" $$0 "\\n\"" }' $<; echo ';'; } > $@
build/o/emap_gpu.o: src/emap_gpu.c build/emap_cl.h $(HDR)
	mkdir -p build/o && $(CC) $(CFLAGS) $(OCLI) -Isrc -Ibuild -c $< -o $@
build/o/emap_cpu.o: src/emap_cpu.c $(HDR)
	mkdir -p build/o && $(CC) $(CFLAGS) $(VEC) -fopenmp -Isrc -c $< -o $@
build/o/emap_vis.o: src/emap_vis.c $(HDR)
	mkdir -p build/o && $(CC) $(CFLAGS) $(NOFMA) -Isrc -c $< -o $@
build/o/emap_common.o: src/emap_common.c $(HDR)
	mkdir -p build/o && $(CC) $(CFLAGS) -Isrc -c $< -o $@
build/o/emap_common_nogpu.o: src/emap_common.c $(HDR)
	mkdir -p build/o && $(CC) $(CFLAGS) -DEMAP_NO_GPU -Isrc -c $< -o $@
build/libemap.a: build/o/emap_common.o build/o/emap_cpu.o build/o/emap_vis.o build/o/emap_gpu.o
	ar rcs $@ $^
build/emap_bench: tools/emap_bench.c build/libemap.a
	$(CC) $(CFLAGS) -Isrc -o $@ $< build/libemap.a $(OCLL) -fopenmp -lm
cpu: build/emap_bench_cpu
build/emap_bench_cpu: tools/emap_bench.c build/o/emap_common_nogpu.o build/o/emap_cpu.o build/o/emap_vis.o
	$(CC) $(CFLAGS) -Isrc -o $@ $^ -fopenmp -lm
# SpacemiT K1 (X60, riscv64; k1-envelope): static CPU-only bench, cross-compiled on the host; the scalar CPU path
# (no NEON), auto-vectorised for RVV (VLEN 256).   make k1 CROSS=<riscv64 glibc prefix> -> build/k1/emap_bench_cpu
CROSS ?= riscv64-unknown-linux-gnu-
K1ARCH := -march=rv64gcv_zvfh_zvl256b -mabi=lp64d
k1: build/k1/emap_bench_cpu
build/k1/emap_bench_cpu: tools/emap_bench.c src/emap_common.c src/emap_cpu.c src/emap_vis.c $(HDR)
	mkdir -p build/k1 && $(CROSS)gcc $(CFLAGS) $(K1ARCH) -fopenmp -DEMAP_NO_GPU -Isrc -static -o $@ tools/emap_bench.c src/emap_common.c src/emap_cpu.c src/emap_vis.c -lm
so: build/libemap_cpu.so
build/libemap_cpu.so: src/emap_common.c src/emap_cpu.c src/emap_vis.c $(HDR)
	mkdir -p build/so && $(CC) $(CFLAGS) -fPIC -DEMAP_NO_GPU -Isrc -c src/emap_common.c -o build/so/common.o && \
	  $(CC) $(CFLAGS) $(VEC) -fPIC -fopenmp -Isrc -c src/emap_cpu.c -o build/so/cpu.o && \
	  $(CC) $(CFLAGS) $(NOFMA) -fPIC -Isrc -c src/emap_vis.c -o build/so/vis.o && \
	  $(CC) -shared -fopenmp -o $@ build/so/common.o build/so/cpu.o build/so/vis.o -lm
serve: build/emap_serve
build/emap_serve: tools/emap_serve.c build/o/emap_common_nogpu.o build/o/emap_cpu.o build/o/emap_vis.o ../k3_place.h
	$(CC) $(CFLAGS) -DEMAP_NO_GPU -Isrc -o $@ tools/emap_serve.c build/o/emap_common_nogpu.o build/o/emap_cpu.o build/o/emap_vis.o -fopenmp -lm
# K3 (k3-rocky); emap_vis.o added to the K3 objects in the consolidation (emap_cpu.c calls emap_vis_row; K3F is already
# -ffp-contract=off)
K3CC = $(CROSS)gcc
K3VEC ?= -march=rv64gcv_zfh_zvfh -mabi=lp64d
K3DEF ?=
K3F = $(CFLAGS) $(K3VEC) $(K3DEF) -ffp-contract=off -DK3_AI_CPU_FIRST=8
k3: build_k3/emap_bench_cpu
build_k3/o/emap_cpu.o: src/emap_cpu.c $(HDR) ../k3_place.h
	mkdir -p build_k3/o && $(K3CC) $(K3F) -fopenmp -Isrc -c $< -o $@
build_k3/o/emap_vis.o: src/emap_vis.c $(HDR)
	mkdir -p build_k3/o && $(K3CC) $(K3F) -Isrc -c $< -o $@
build_k3/o/emap_common_nogpu.o: src/emap_common.c $(HDR)
	mkdir -p build_k3/o && $(K3CC) $(K3F) -DEMAP_NO_GPU -Isrc -c $< -o $@
build_k3/emap_bench_cpu: tools/emap_bench.c build_k3/o/emap_common_nogpu.o build_k3/o/emap_cpu.o build_k3/o/emap_vis.o
	$(K3CC) $(K3F) -DEMAP_NO_GPU -Isrc -static -o $@ $^ -fopenmp -lm
k3serve: build_k3/emap_serve
build_k3/emap_serve: tools/emap_serve.c build_k3/o/emap_common_nogpu.o build_k3/o/emap_cpu.o build_k3/o/emap_vis.o ../k3_place.h
	$(K3CC) $(K3F) -DEMAP_NO_GPU -Isrc -static -o $@ tools/emap_serve.c build_k3/o/emap_common_nogpu.o build_k3/o/emap_cpu.o build_k3/o/emap_vis.o -fopenmp -lm
build/libemap_cpu.a: build/o/emap_common_nogpu.o build/o/emap_cpu.o build/o/emap_vis.o
	ar rcs $@ $^
build_k3/libemap.a: build_k3/o/emap_common_nogpu.o build_k3/o/emap_cpu.o build_k3/o/emap_vis.o
	ar rcs $@ $^
walker: build/libemap_cpu.a $(if $(CROSS),build_k3/libemap.a)
clean:
	rm -rf build build_k3
.PHONY: all cpu so clean k1 k3 serve k3serve walker
