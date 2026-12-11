# runtime/gpu_mpc_ih: the loco-hybrid (Isaac hybrid runner) gmpc planner, served over stdin / stdout (k3-rocky env).
#   make lib        -> build/libgmpc_s1cap.so: the host ctypes library, exactly build.sh's line (Dima's flags)
#   make serve      -> build/gmpc_serve: tools/gmpc_serve.c on the host (protocol tests; same flags as the library)
#   make k3 CROSS=<riscv64-...-> -> build_k3/gmpc_serve: the K3 server (RVV, static, k3_place.h, port-2 flags:
#                      -fno-math-errno -ffp-contract=fast, no -ffast-math), s1cap defines as on the host.
#   make walker [CROSS=..] -> build/libgmpc.a (host flags) and, with CROSS, build_k3/libgmpc.a (K3 flags): the planner
#                      for the XPU-RT walker's gmpc form (runtime/walker make host / k3 GM=<this directory>)
S1CAP = -DGMPC_PEN_MAX=0.02f -DGMPC_SLOPE_MAX=1.0f
SRC = tools/gmpc_py_shim2.c src/gmpc_cpu.c src/gmpc_common.c
HDR = $(wildcard src/*.h) ../k3_place.h
HOSTF = -O3 -march=x86-64-v2 -ffast-math -DGMPC_VEC -DGMPC_NO_GPU $(S1CAP) -Isrc
lib: build/libgmpc_s1cap.so
build/libgmpc_s1cap.so: $(SRC) $(HDR)
	mkdir -p build && gcc $(HOSTF) -shared -fPIC -o $@ $(SRC) -lpthread -lm
serve: build/gmpc_serve
build/gmpc_serve: tools/gmpc_serve.c $(SRC) $(HDR)
	mkdir -p build && gcc $(HOSTF) -o $@ tools/gmpc_serve.c $(SRC) -lpthread -lm
K3CC = $(CROSS)gcc
K3VEC ?= -march=rv64gcv_zfh_zvfh -mabi=lp64d
K3F = -O3 -Wall -Wno-unused-function $(K3VEC) -fno-math-errno -ffp-contract=fast -DK3_AI_CPU_FIRST=8 -DGMPC_VEC -DGMPC_NO_GPU $(S1CAP) -Isrc
k3: build_k3/gmpc_serve
build_k3/gmpc_serve: tools/gmpc_serve.c $(SRC) $(HDR)
	mkdir -p build_k3 && $(K3CC) $(K3F) -static -o $@ tools/gmpc_serve.c $(SRC) -lpthread -lm
LSRC = src/gmpc_cpu.c src/gmpc_common.c
build/libgmpc.a: $(LSRC) $(HDR)
	mkdir -p build/lo && for f in $(LSRC); do gcc $(HOSTF) -c $$f -o build/lo/$$(basename $$f .c).o || exit 1; done
	ar rcs $@ build/lo/*.o
build_k3/libgmpc.a: $(LSRC) $(HDR)
	mkdir -p build_k3/lo && for f in $(LSRC); do $(K3CC) $(K3F) -c $$f -o build_k3/lo/$$(basename $$f .c).o || exit 1; done
	ar rcs $@ build_k3/lo/*.o
walker: build/libgmpc.a $(if $(CROSS),build_k3/libgmpc.a)
clean:
	rm -rf build build_k3
.PHONY: lib serve k3 walker clean
