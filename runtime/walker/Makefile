# XPU-RT canonical walker: k3ir binaries with the canonical walker in place of k3mm.c, and the walker-only tests.
#
#   make host                       x86 k3ir (reference kernels) + canonical walker        -> build/k3ir_host
#   make k3 CROSS=<prefix>          riscv64 static k3ir for the K3 (IME + RVV kernels)      -> build/k3ir_k3
#   make spike CROSS=<prefix>       riscv64 static, reference + RVV kernels, no IME         -> build/k3ir_spike
#   make spike_ime CROSS=<prefix>   riscv64 static, IME + RVV kernels (Spike + K3 IME ext)  -> build/k3ir_spike_ime
#   make arm                        aarch64 static (VENTUNO Q CPU kinds, NEON kernels)      -> build/k3ir_arm
#   make ventuno                    VENTUNO Q board-native build (QNN + ORT kinds as k3mm)  -> build/k3ir_vq
#   make xwsynth                    walker core + synth executor, no k3ir (host)             -> build/xwsynth_host
#   make ref                        the reference k3mm build of the same ModelBlaster        -> build/k3mm_ref_host
#
# MB: the ModelBlaster checkout (default: the XPU-RT submodule). The walker core and OS layer are compiled without the
# vector extension on riscv64 (no vector spill slots before a walker thread is placed; k3mm's trampoline rule).
MB      ?= $(abspath ../../zephyr-chipyard-sw/modelblaster)
K3      := $(MB)/harness_k3ir
RT      := $(MB)/runtime
XW      := $(abspath .)
COMMON  := -O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function -I $(K3)/src -I $(RT) -I $(XW)/include
XWSRC   := $(XW)/src/xw_core.c $(XW)/src/xw_os_linux.c $(XW)/src/xw_table_text.c
ADAPT   := $(XW)/exec/k3ir/xw_k3ir.c
# k3ir sources without k3mm.c
K3SRC   := $(K3)/src/k3ir.c $(K3)/src/kern_ref.c $(K3)/src/rowinv.c
# kern_dconv.c (k3_dconv-derived branches: vsros-a9-k3-dc16, k3-dconv) is #included by kern_f16.c; the adapter's dc
# lines find its symbols (k3_dc, k3_dc_ops, k3_dc_span) through weak references
CROSS   ?= riscv64-unknown-linux-gnu-
F16MARCH := rv64gcv_zfh_zvfh_zicbop_zicboz
DEPS    := $(XWSRC) $(ADAPT) $(XW)/include/xw.h $(XW)/include/xw_os.h $(K3SRC) $(K3)/src/k3ir.h

host: build/k3ir_host
build/k3ir_host: $(DEPS) $(K3)/src/kern_stub.c
	mkdir -p build && gcc $(COMMON) -o $@ $(K3SRC) $(K3)/src/kern_stub.c $(ADAPT) $(XWSRC) -lm -lpthread

ref: build/k3mm_ref_host
build/k3mm_ref_host: $(K3SRC) $(K3)/src/k3mm.c $(K3)/src/kern_stub.c
	mkdir -p build && gcc $(COMMON) -o $@ $(K3SRC) $(K3)/src/k3mm.c $(K3)/src/kern_stub.c -lm -lpthread

k3: build/k3ir_k3
build/k3ir_k3: $(DEPS) $(K3)/src/kern_opt.c $(K3)/src/kern_attn.c $(K3)/src/kern_f16.c
	mkdir -p build/o_k3/xw && for f in kern_ref kern_f16 kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -c $(K3)/src/$$f.c -o build/o_k3/$$f.o || exit 1; done
	for f in xw_core xw_os_linux xw_table_text; do $(CROSS)gcc $(COMMON) -march=rv64gc -mabi=lp64d -c $(XW)/src/$$f.c \
	  -o build/o_k3/xw/$$f.o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DMODELBLASTER_PLATFORM_LINUX \
	  -DMODELBLASTER_AI_CPUS=\"8-15\" -o $@ $(K3)/src/k3ir.c $(K3)/src/rowinv.c $(K3)/src/kern_opt.c $(ADAPT) \
	  $(RT)/mb_placement.c build/o_k3/*.o build/o_k3/xw/*.o -lm -lpthread

spike: build/k3ir_spike
build/k3ir_spike: $(DEPS) $(K3)/src/kern_opt.c $(K3)/src/kern_attn.c $(K3)/src/kern_f16.c
	mkdir -p build/o_spike/xw && for f in kern_ref kern_f16 kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_NO_IME -c $(K3)/src/$$f.c -o build/o_spike/$$f.o || exit 1; done
	for f in xw_core xw_os_linux xw_table_text; do $(CROSS)gcc $(COMMON) -march=rv64gc -mabi=lp64d -c $(XW)/src/$$f.c \
	  -o build/o_spike/xw/$$f.o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_NO_IME \
	  -o $@ $(K3)/src/k3ir.c $(K3)/src/rowinv.c $(K3)/src/kern_opt.c $(ADAPT) build/o_spike/*.o build/o_spike/xw/*.o \
	  -lm -lpthread

spike_ime: build/k3ir_spike_ime
build/k3ir_spike_ime: $(DEPS) $(K3)/src/kern_opt.c $(K3)/src/kern_attn.c $(K3)/src/kern_f16.c
	mkdir -p build/o_spike_ime/xw && for f in kern_ref kern_f16 kern_attn; do $(CROSS)gcc $(COMMON) -march=$(F16MARCH) -mabi=lp64d \
	  -DK3_SPIKE -c $(K3)/src/$$f.c -o build/o_spike_ime/$$f.o || exit 1; done
	for f in xw_core xw_os_linux xw_table_text; do $(CROSS)gcc $(COMMON) -march=rv64gc -mabi=lp64d -c $(XW)/src/$$f.c \
	  -o build/o_spike_ime/xw/$$f.o || exit 1; done
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_SPIKE \
	  -o $@ $(K3)/src/k3ir.c $(K3)/src/rowinv.c $(K3)/src/kern_opt.c $(ADAPT) build/o_spike_ime/*.o \
	  build/o_spike_ime/xw/*.o -lm -lpthread

# reference k3mm Spike build of the same ModelBlaster (for the parity tests)
spike_ref: build/k3mm_ref_spike
build/k3mm_ref_spike: build/k3ir_spike
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_NO_IME \
	  -o $@ $(K3)/src/k3ir.c $(K3)/src/rowinv.c $(K3)/src/kern_opt.c $(K3)/src/k3mm.c build/o_spike/*.o -lm -lpthread

ACROSS  ?= aarch64-linux-gnu-
ACC     ?= $(ACROSS)gcc-10
NEONCC  ?= clang --target=aarch64-linux-gnu
AMARCH  := -march=armv8.2-a+dotprod+fp16
arm: build/k3ir_arm
build/k3ir_arm: $(DEPS) $(K3)/src/kern_neon.c $(K3)/src/neon_stub.c
	mkdir -p build/o_arm && $(NEONCC) $(COMMON) $(AMARCH) -mcpu=cortex-a78 -c $(K3)/src/kern_neon.c -o build/o_arm/kern_neon.o
	$(ACC) $(COMMON) $(AMARCH) -static -DMODELBLASTER_PLATFORM_LINUX -o $@ $(K3SRC) $(K3)/src/neon_stub.c $(ADAPT) $(XWSRC) \
	  $(RT)/mb_placement.c build/o_arm/kern_neon.o -lm -lpthread

# VENTUNO Q board-native build: as ModelBlaster's `ventuno` target with the canonical walker
QNN_INC ?= /home/arduino/vq/qairt-2.45/include/QNN
VQFLAGS := -march=armv8.2-a+dotprod+fp16 -DMODELBLASTER_PLATFORM_LINUX -DXK_QNN -I$(QNN_INC)
VQNEONCC ?= gcc
ORT_INC ?= /home/arduino/vq/vsros/a7/rt/inc_ort
ORT_LIB ?= /home/arduino/vq/vsros/a7/rt/lib
ORT ?= $(if $(wildcard $(ORT_INC)/onnxruntime_c_api.h),1,0)
ifeq ($(ORT),1)
VQORT := -DXK_ORT -I$(ORT_INC) $(K3)/src/xk_ort.c -L$(ORT_LIB) -l:libonnxruntime.so.1 -Wl,-rpath,$(ORT_LIB)
endif
ventuno: build/k3ir_vq
build/k3ir_vq: $(DEPS) $(K3)/src/kern_neon.c $(K3)/src/neon_stub.c $(K3)/src/xk_qnn.c
	mkdir -p build/o_vq && $(VQNEONCC) $(COMMON) $(VQFLAGS) -mcpu=cortex-a78 -c $(K3)/src/kern_neon.c -o build/o_vq/kern_neon.o
	gcc $(COMMON) $(VQFLAGS) -o $@ $(K3SRC) $(K3)/src/neon_stub.c $(K3)/src/xk_qnn.c $(ADAPT) $(XWSRC) $(RT)/mb_placement.c \
	  build/o_vq/kern_neon.o $(VQORT) -lm -lpthread -ldl

xwsynth: build/xwsynth_host
build/xwsynth_host: $(XWSRC) $(XW)/exec/synth/xw_exec_synth.c $(XW)/exec/synth/xw_synth_main.c $(XW)/include/xw.h
	mkdir -p build && gcc -O2 -Wall -I $(XW)/include -I $(XW)/exec/synth -o $@ $(XWSRC) $(XW)/exec/synth/xw_exec_synth.c \
	  $(XW)/exec/synth/xw_synth_main.c -lpthread

clean:
	rm -rf build
.PHONY: host ref k3 spike spike_ime spike_ref arm ventuno xwsynth clean
