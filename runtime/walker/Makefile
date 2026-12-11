# XPU-RT canonical walker: plan-interpreter binaries (the ModelBlaster plan interpreter runs packed IR plans at run
# time) with the canonical walker in place of the interpreter's legacy mm walker, and the walker-only tests.
#
#   make host                       x86, reference kernels                                   -> build/xw_interp_host
#   make host_htpmock               x86, + the htp kind on a host mock (tests/host/htp_mock)   -> build/xw_interp_host_htpmock
#   make k3 CROSS=<prefix>          riscv64 static for the K3 (IME + RVV kernels)            -> build/xw_interp_k3
#   make spike CROSS=<prefix>       riscv64 static, reference + RVV kernels, no IME          -> build/xw_interp_spike
#   make spike_ime CROSS=<prefix>   riscv64 static, IME + RVV kernels (Spike + K3 IME ext)   -> build/xw_interp_spike_ime
#   make arm                        aarch64 static (VENTUNO Q CPU kinds, NEON kernels)       -> build/xw_interp_arm
#   make ventuno                    VENTUNO Q board-native build (QNN + ORT kinds)           -> build/xw_interp_vq
#   make xwsynth                    walker core + synth executor only (host)                  -> build/xwsynth_host
#   make ref                        the interpreter's legacy mm walker, same sources (host)  -> build/legacy_ref_host
#   make spike_ref                  the same for the Spike build                             -> build/legacy_ref_spike
# Deprecated (one release): every build/xw_interp_<t> also gets the old name build/k3ir_<t> (symlink).
#
# MB: the ModelBlaster checkout (default: the XPU-RT submodule). Both layouts build: the plan-interpreter layout
# (MB/interp: core/, backends/ref, backends/k3) and the trees from before the ModelBlaster rename (the pin e108f141,
# vsros-a9-k3*, k3-kern-m5), for which xw_interp_mb.h maps the old API names. The walker core and OS layer are compiled
# without the vector extension on riscv64 (no vector spill slots before a walker thread is placed).
MB      ?= $(abspath ../../zephyr-chipyard-sw/modelblaster)
RT      := $(MB)/runtime
XW      := $(abspath .)
ifneq ($(wildcard $(MB)/interp/core/mb_interp.h),)
ID      := $(MB)/interp
IINC    := -I $(ID)/core -I $(ID)/backends/ref -I $(ID)/backends/k3 -I $(ID)/backends/neon -I $(ID)/backends/htp \
           -I $(ID)/backends/ort
CORE    := $(ID)/core/mb_interp.c $(ID)/core/rowinv.c
HDR     := $(ID)/core/mb_interp.h
LEGACY  := $(ID)/core/mb_interp_mm.c
REFD    := $(ID)/backends/ref
K3D     := $(ID)/backends/k3
VQD     := $(ID)/backends/htp
ORTD    := $(ID)/backends/ort
OLDMB   :=
else
ID      := $(MB)/harness_k3ir
IINC    := -I $(ID)/src
CORE    := $(ID)/src/k3ir.c $(ID)/src/rowinv.c
HDR     := $(ID)/src/k3ir.h
LEGACY  := $(ID)/src/k3mm.c
REFD    := $(ID)/src
K3D     := $(ID)/src
VQD     := $(ID)/src
ORTD    := $(ID)/src
OLDMB   := -DXW_INTERP_OLD_MB
endif
# static int8 path (k3-kern-m5 and later): reference everywhere, optimised kernels on the IME builds
S8REF   := $(wildcard $(REFD)/kern_s8_ref.c)
S8K3    := $(wildcard $(K3D)/kern_s8.c)
# k3-kern-m5: ops skipped by the direct-conv plan open no chain at a walker cut
DCSKIP  := $(if $(shell grep -l dcskip $(HDR) 2>/dev/null),-DXW_INTERP_DCSKIP,)
# vq-offload trees: kern_neon's hlin_fuse marks fused epilogue ops (nfused)
NFUSED  := $(if $(shell grep -lw nfused $(HDR) 2>/dev/null),-DXW_INTERP_NFUSED,)
COMMON  := -O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function $(IINC) -I $(RT) -I $(XW)/include \
           -I $(XW)/exec/interp $(OLDMB) $(DCSKIP) $(NFUSED)
XWSRC   := $(XW)/src/xw_core.c $(XW)/src/xw_os_linux.c $(XW)/src/xw_table_text.c
ADAPT   := $(XW)/exec/interp/xw_interp.c
# interpreter sources without its legacy mm walker; kern_dconv.c (k3_dconv-derived branches) is #included by
# kern_f16.c, and the adapter finds its symbols (k3_dc, k3_dc_ops, k3_dc_span) through weak references
ISRC    := $(CORE) $(REFD)/kern_ref.c $(S8REF)
CROSS   ?= riscv64-unknown-linux-gnu-
F16MARCH := rv64gcv_zfh_zvfh_zicbop_zicboz
alias    = @ln -sf xw_interp_$(1) build/k3ir_$(1)
# build/.mb records the ModelBlaster checkout of the last build: switching MB rebuilds everything
MBSTAMP := build/.mb
$(shell mkdir -p build; [ "$$(cat $(MBSTAMP) 2>/dev/null)" = "$(MB)" ] || echo "$(MB)" > $(MBSTAMP))
DEPS    := $(MBSTAMP) $(XWSRC) $(ADAPT) $(XW)/exec/interp/xw_interp_mb.h $(XW)/include/xw.h $(XW)/include/xw_os.h $(ISRC) $(HDR)
# riscv64: the F16-march objects (reference wrapper, fp16, attention) and the walker core without V
define RVOBJ
	mkdir -p build/o_$(1)/xw && for f in $(REFD)/kern_ref $(K3D)/kern_f16 $(K3D)/kern_attn; do $(CROSS)gcc $(COMMON) \
	  -march=$(F16MARCH) -mabi=lp64d $(2) -c $$f.c -o build/o_$(1)/$$(basename $$f).o || exit 1; done
	for f in xw_core xw_os_linux xw_table_text; do $(CROSS)gcc $(COMMON) -march=rv64gc -mabi=lp64d -c $(XW)/src/$$f.c \
	  -o build/o_$(1)/xw/$$f.o || exit 1; done
endef

# k3-rocky walker: GM=<runtime/gpu_mpc_ih, make walker> and EM=<runtime/emap, make walker> add the gmpc (CPU backend over
# the entry's team) and emap (CPU backend) model forms to the host and k3 builds; unset: the builds are unchanged.
HGMF := $(if $(GM),-DXK_GMPC -I$(GM)/src) $(if $(EM),-DXK_EMAP -I$(EM)/src)
HGML := $(if $(GM),$(GM)/build/libgmpc.a) $(if $(EM),$(EM)/build/libemap_cpu.a -fopenmp)
KGML := $(if $(GM),$(GM)/build_k3/libgmpc.a) $(if $(EM),$(EM)/build_k3/libemap.a -fopenmp)
host: build/xw_interp_host
	$(call alias,host)
build/xw_interp_host: $(DEPS) $(REFD)/kern_stub.c
	mkdir -p build && gcc $(COMMON) $(HGMF) -o $@ $(ISRC) $(REFD)/kern_stub.c $(ADAPT) $(XWSRC) $(HGML) -lm -lpthread

# host walker with the htp kind on a mock (tests/host/htp_mock: reference kernels, NPU-contract checks), for
# tests/host/test_vq_devices.py (hddpm, early wakeup at H-lane releases, the NPU mutex across lanes, env lines)
host_htpmock: build/xw_interp_host_htpmock
build/xw_interp_host_htpmock: $(DEPS) $(REFD)/kern_stub.c $(XW)/tests/host/htp_mock/htp_mock.c $(XW)/tests/host/htp_mock/htp.h
	mkdir -p build && gcc $(COMMON) -DXK_HTP -I $(XW)/tests/host/htp_mock -o $@ $(ISRC) $(REFD)/kern_stub.c $(ADAPT) $(XWSRC) \
	  $(XW)/tests/host/htp_mock/htp_mock.c -lm -lpthread

ref: build/legacy_ref_host
build/legacy_ref_host: $(MBSTAMP) $(ISRC) $(LEGACY) $(REFD)/kern_stub.c
	mkdir -p build && gcc $(COMMON) -o $@ $(ISRC) $(LEGACY) $(REFD)/kern_stub.c -lm -lpthread

# suite-ports: SU=<units dir> adds the su model form (libsu_k1_shim.a: OpenMP regions on the walker team)
SUF := $(if $(SU),-DXK_SU -I$(SU)/include)
SULIB ?= $(SU)/build/k1/libsu_k1_shim.a
SUL := $(if $(SU),$(SULIB))
# hw-suite K1 v4: CG=<dir with registry.c (xw_codegen_main.py --cli lib) + the codegen objects (*.o)> adds the cg / codegen
# model form (codegen executor + pool shim on walker teams); XLIBS = extra link inputs (e.g. the su speech libraries:
# libxs_speech.a libwhisper.a libggml*.a -lstdc++). Unset: unchanged.
CGF := $(if $(CG),-DXK_CG -I $(XW)/exec/codegen)
CGS := $(if $(CG),$(CG)/registry.c $(XW)/exec/codegen/xw_exec_codegen.c $(XW)/exec/codegen/xw_mbpool_shim.c $(sort $(wildcard $(CG)/*.o)))
k3: build/xw_interp_k3
	$(call alias,k3)
build/xw_interp_k3: $(DEPS) $(K3D)/kern_opt.c $(K3D)/kern_attn.c $(K3D)/kern_f16.c
	$(call RVOBJ,k3,)
	$(CROSS)gcc $(COMMON) $(HGMF) $(SUF) $(CGF) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DMODELBLASTER_PLATFORM_LINUX \
	  -DMODELBLASTER_AI_CPUS=\"8-15\" -o $@ $(CORE) $(S8REF) $(S8K3) $(K3D)/kern_opt.c $(ADAPT) $(RT)/mb_placement.c \
	  build/o_k3/*.o build/o_k3/xw/*.o $(KGML) $(CGS) $(SUL) $(XLIBS) -lm -lpthread

spike: build/xw_interp_spike
	$(call alias,spike)
build/xw_interp_spike: $(DEPS) $(K3D)/kern_opt.c $(K3D)/kern_attn.c $(K3D)/kern_f16.c
	$(call RVOBJ,spike,-DK3_NO_IME)
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_NO_IME \
	  -o $@ $(CORE) $(S8REF) $(K3D)/kern_opt.c $(ADAPT) build/o_spike/*.o build/o_spike/xw/*.o -lm -lpthread

spike_ime: build/xw_interp_spike_ime
	$(call alias,spike_ime)
build/xw_interp_spike_ime: $(DEPS) $(K3D)/kern_opt.c $(K3D)/kern_attn.c $(K3D)/kern_f16.c
	$(call RVOBJ,spike_ime,-DK3_SPIKE)
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_SPIKE \
	  -o $@ $(CORE) $(S8REF) $(S8K3) $(K3D)/kern_opt.c $(ADAPT) build/o_spike_ime/*.o build/o_spike_ime/xw/*.o -lm -lpthread

# the interpreter's legacy mm walker, Spike build of the same sources (for the parity tests)
spike_ref: build/legacy_ref_spike
build/legacy_ref_spike: build/xw_interp_spike
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DK3_NO_IME \
	  -o $@ $(CORE) $(S8REF) $(K3D)/kern_opt.c $(LEGACY) build/o_spike/*.o -lm -lpthread

ACROSS  ?= aarch64-linux-gnu-
ACC     ?= $(ACROSS)gcc-10
NEONCC  ?= clang --target=aarch64-linux-gnu
AMARCH  := -march=armv8.2-a+dotprod+fp16
NEOND   := $(firstword $(wildcard $(ID)/backends/neon/kern_neon.c $(ID)/src/kern_neon.c))
arm: build/xw_interp_arm
	$(call alias,arm)
build/xw_interp_arm: $(DEPS) $(NEOND)
	mkdir -p build/o_arm && $(NEONCC) $(COMMON) $(AMARCH) -mcpu=cortex-a78 -c $(NEOND) -o build/o_arm/kern_neon.o
	$(ACC) $(COMMON) $(AMARCH) -static -DMODELBLASTER_PLATFORM_LINUX -o $@ $(ISRC) $(dir $(NEOND))neon_stub.c $(ADAPT) \
	  $(XWSRC) $(RT)/mb_placement.c build/o_arm/kern_neon.o -lm -lpthread

# VENTUNO Q board-native build (QNN + ORT kinds), from a tree that carries the VENTUNO kinds (ModelBlaster main)
QNN_INC ?= /home/arduino/vq/qairt-2.45/include/QNN
VQFLAGS := -march=armv8.2-a+dotprod+fp16 -DMODELBLASTER_PLATFORM_LINUX -DXK_QNN -I$(QNN_INC)
VQNEONCC ?= gcc
ORT_INC ?= /home/arduino/vq/vsros/a7/rt/inc_ort
ORT_LIB ?= /home/arduino/vq/vsros/a7/rt/lib
ORT ?= $(if $(wildcard $(ORT_INC)/onnxruntime_c_api.h),1,0)
ifeq ($(ORT),1)
VQORT := -DXK_ORT -I$(ORT_INC) $(ORTD)/xk_ort.c -L$(ORT_LIB) -l:libonnxruntime.so.1 -Wl,-rpath,$(ORT_LIB)
endif
# vq-gpu-f16: G16=<harness_gpu16 directory, built with `make build/libdlm16.a`> adds the gddpm model form (our own fp16
# OpenCL DiffuseLoco student on the GPU kind) to the ventuno / ventuno_a9 builds; unset: the builds are unchanged.
G16F := $(if $(G16),-DXK_G16 -I$(G16)/src)
G16L := $(if $(G16),$(G16)/build/libdlm16.a -lOpenCL)
ventuno: build/xw_interp_vq
	$(call alias,vq)
build/xw_interp_vq: $(DEPS) $(NEOND)
	mkdir -p build/o_vq && $(VQNEONCC) $(COMMON) $(VQFLAGS) -mcpu=cortex-a78 -c $(NEOND) -o build/o_vq/kern_neon.o
	gcc $(COMMON) $(VQFLAGS) $(G16F) -o $@ $(ISRC) $(dir $(NEOND))neon_stub.c $(VQD)/xk_qnn.c $(ADAPT) $(XWSRC) \
	  $(RT)/mb_placement.c build/o_vq/kern_neon.o $(VQORT) $(G16L) -lm -lpthread -ldl

# the interpreter's legacy walker on the K3, same sources and kernels (the board A/B reference)
legacy_k3: build/legacy_k3
build/legacy_k3: build/xw_interp_k3
	$(CROSS)gcc $(COMMON) -march=rv64gcv_zicbop_zicboz -mabi=lp64d -static -DMODELBLASTER_PLATFORM_LINUX \
	  -DMODELBLASTER_AI_CPUS=\"8-15\" -o $@ $(CORE) $(S8REF) $(S8K3) $(K3D)/kern_opt.c $(LEGACY) $(RT)/mb_placement.c \
	  build/o_k3/*.o -lm -lpthread

# VENTUNO Q A9 walker, board-native (gcc 13): NEON CPU kinds + own-kernel htp (HX: staged harness_hexagon host side,
# sdkinc, DSP skel) and aocl (AO: harness_adreno with build/libaocl.a) kinds + QNN contexts. The staged htp sources use
# the old interpreter names through compat/k3ir.h; their kind table is renamed with -D. VQA9_WALKER selects the
# canonical walker (default) or the interpreter's legacy walker (legacy_vqa9).
HX ?= ../htp
AO ?= ../aocl/harness_adreno
# the staged tree's htp host sources (the A9 pass-3 tree has no htp_fuse16.c; later trees add q8 / tf / dav4 / fd)
HXX := $(foreach f,htp_rt htp_kern htp_fuse16 mbhtp_stub htp_q8 htp_tf htp_dav4 htp_fd htp_hexp htp_cut htp_reuse htp_hoist,$(if $(wildcard $(HX)/$(f).c),$(f),))
VQA9F := -march=armv8.2-a+dotprod+fp16 -DMODELBLASTER_PLATFORM_LINUX -DXK_HTP -DXK_AOCL -DXK_QNN -I$(QNN_INC) -I$(HX)/sdkinc \
         -I$(HX) -I$(AO)/src -I $(ID)/compat
VQA9L := $(RT)/mb_placement.c build/o_a9/*.o $(AO)/build/libaocl.a -L/home/arduino/vq/syslink -lcdsprpc -lOpenCL -lm -lpthread -ldl
# vq-offload: NEONOBJ=<kern_neon.o cross-compiled with clang on the host> replaces the board gcc build of the NEON kernels
# (gcc 13 turns the fp16 by-element FMLAs into DUP + FMLA: C658 b; unset: unchanged)
build/o_a9/.done: $(NEOND)
	mkdir -p build/o_a9 && $(if $(NEONOBJ),cp $(NEONOBJ) build/o_a9/kern_neon.o,gcc $(COMMON) -march=armv8.2-a+dotprod+fp16 -mcpu=cortex-a78 -DMODELBLASTER_PLATFORM_LINUX -c $(NEOND) -o build/o_a9/kern_neon.o)
	for f in $(HXX); do gcc $(COMMON) -Dk3_kind_names=htp_k3_kind_names \
	  -Dmbpi_kind_names=htp_k3_kind_names -I$(HX)/sdkinc -I$(HX) -I $(ID)/compat -c $(HX)/$$f.c -o build/o_a9/$$f.o || exit 1; done
	touch $@
# vq-concurrent: GM=<runtime/gpu_mpc directory, built with `make build/libgmpc.a`> adds the gmpc model form (full-order
# Go1 sampling MPC on the GPU kind) to the ventuno_a9 build; unset: unchanged.
GMF := $(if $(GM),-DXK_GMPC -I$(GM)/src)
GML := $(if $(GM),$(GM)/build/libgmpc.a)
# vq-integ: EM=<runtime/emap, built with `make build/libemap.a`> adds the emap model form; SP=<cmake build dir of
# runtime/speech (libxs_speech.a + whisper.cpp / ggml)> adds the vad / asr forms; the GPU warm kernel (xw_gwarm.c) is
# always in this build (it uses the aocl kind's OpenCL).
EMF := $(if $(EM),-DXK_EMAP -I$(EM)/src)
EML := $(if $(EM),$(EM)/build/libemap.a -fopenmp)
SPF := $(if $(SP),-DXK_SPEECH -I$(XW)/../speech/src)
xwcomma := ,
SPL := $(if $(SP),-Wl$(xwcomma)--start-group $(shell find $(SP) -name '*.a' 2>/dev/null) -Wl$(xwcomma)--end-group -lstdc++ -lgomp)
ventuno_a9: build/xw_interp_vqa9
	$(call alias,vqa9)
build/xw_interp_vqa9: $(DEPS) build/o_a9/.done
	gcc $(COMMON) $(VQA9F) $(GMF) $(G16F) $(EMF) $(SPF) -o $@ $(ISRC) $(dir $(NEOND))neon_stub.c $(VQD)/xk_qnn.c $(ADAPT) \
	  $(XW)/exec/interp/xw_gwarm.c $(XWSRC) $(GML) $(EML) $(SPL) $(VQA9L) $(G16L)
legacy_vqa9: build/legacy_vqa9
build/legacy_vqa9: $(DEPS) build/o_a9/.done
	gcc $(COMMON) $(VQA9F) -o $@ $(ISRC) $(dir $(NEOND))neon_stub.c $(VQD)/xk_qnn.c $(LEGACY) $(VQA9L)

xwsynth: build/xwsynth_host
build/xwsynth_host: $(XWSRC) $(XW)/exec/synth/xw_exec_synth.c $(XW)/exec/synth/xw_synth_main.c $(XW)/include/xw.h
	mkdir -p build && gcc -O2 -Wall -I $(XW)/include -I $(XW)/exec/synth -o $@ $(XWSRC) $(XW)/exec/synth/xw_exec_synth.c \
	  $(XW)/exec/synth/xw_synth_main.c -lpthread

clean:
	rm -rf build
.PHONY: host host_htpmock ref k3 spike spike_ime spike_ref arm ventuno ventuno_a9 legacy_k3 legacy_vqa9 xwsynth clean
