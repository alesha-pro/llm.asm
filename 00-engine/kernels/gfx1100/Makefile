# AMD RDNA3 (gfx1100, RX 7900 XTX) Linux-static bring-up over raw amdkfd ioctls.
# Pure NASM + ld; llvm-mc is used only by verify-isa to check encodings.
#
# Dense Qwen3 inference only. No Qwen4/MoE support (frozen 2026-12-14).
# Host sources are shared from gfx1032 via -DGFX1100 (CONTRIBUTING.md: no fork-copies).

NASM      ?= nasm
LD        := ld
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I.
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

.PHONY: all clean test-hello test-gemv test-gemv-k bench-bw verify-isa

# Full engine: the sm86/dense host (CLI, GGUF loader, tokenizer, sampler) with
# the shared gfx1032 gpu_model.asm compiled with -DGFX1100.
GFX1032   := ../gfx1032
DENSE     := ../sm86/dense
SHARED    := ../../../shared
ENGFLAGS  := $(NASMFLAGS) -I$(DENSE)/ -I../../runtime/http-server/ -I$(SHARED)/
# Kernel .inc files: the four K-quant GEMVs (rows interleaved, tools/ilp_rows.py) and bw are gfx1100's own;
# the others are gfx1032's, assembled with rdna3.inc (same macro calls, RDNA3 encodings).
SHARED_K  := $(addprefix $(GFX1032)/,gemv_q8_kernel.inc rmsnorm_kernel.inc qkrope_kernel.inc attn_kernel.inc swiglu_kernel.inc \
             argmax_kernel.inc copy_kernel.inc)
KERNELS   := gemv_q4k_kernel.inc gemv_q5k_kernel.inc gemv_q6k_kernel.inc gemv_iq4xs_kernel.inc $(SHARED_K)
ENG_OBJS  := $(BUILD)/kfd.o $(BUILD)/gpu_model.o $(BUILD)/kquant_host.o $(BUILD)/main.o $(BUILD)/gguf_loader.o \
             $(BUILD)/tokenizer_gguf.o $(BUILD)/sampling.o $(BUILD)/syscalls.o \
             $(BUILD)/tokenizer.o $(BUILD)/pretok.o $(BUILD)/math.o

all: $(BUILD)/test_hello $(BUILD)/test_bw $(BUILD)/test_gemv $(BUILD)/test_gemv_k $(BUILD)/asm-llm-rdna3

$(BUILD):
	mkdir -p $(BUILD)

# kfd.asm: shared from gfx1032, compiled with -DGFX1100 for RDNA3 acceptance
$(BUILD)/kfd.o: $(GFX1032)/kfd.asm $(GFX1032)/kfd_consts.inc rdna3.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -I$(GFX1032)/ -DGFX1100 -o $@ $<

$(BUILD)/test_hello.o: $(GFX1032)/test_hello.asm $(GFX1032)/kfd_consts.inc rdna3.inc $(GFX1032)/hello_kernel.inc $(GFX1032)/copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -I$(GFX1032)/ -DGFX1100 -o $@ $<

$(BUILD)/test_hello: $(BUILD)/kfd.o $(BUILD)/test_hello.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_bw.o: $(GFX1032)/test_bw.asm $(GFX1032)/kfd_consts.inc rdna3.inc bw_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -I$(GFX1032)/ -DGFX1100 -o $@ $<

$(BUILD)/test_bw: $(BUILD)/kfd.o $(BUILD)/test_bw.o
	$(LD) $(LDFLAGS) -o $@ $^


$(BUILD)/test_gemv.o: $(GFX1032)/test_gemv.asm $(GFX1032)/kfd_consts.inc rdna3.inc $(GFX1032)/gemv_q8_kernel.inc $(GFX1032)/copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -I$(GFX1032)/ -DGFX1100 -o $@ $<

$(BUILD)/test_gemv: $(BUILD)/kfd.o $(BUILD)/test_gemv.o
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILD)/test_gemv_k.o: $(GFX1032)/test_gemv_k.asm $(GFX1032)/kfd_consts.inc rdna3.inc gemv_q4k_kernel.inc gemv_q5k_kernel.inc gemv_q6k_kernel.inc gemv_iq4xs_kernel.inc $(GFX1032)/copy_kernel.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -I$(GFX1032)/ -DGFX1100 -o $@ $<

$(BUILD)/test_gemv_k: $(BUILD)/kfd.o $(BUILD)/test_gemv_k.o
	$(LD) $(LDFLAGS) -o $@ $^

test-gemv-k: $(BUILD)/test_gemv_k
	$(BUILD)/test_gemv_k

test-gemv: $(BUILD)/test_gemv
	$(BUILD)/test_gemv

bench-bw: $(BUILD)/test_bw
	$(BUILD)/test_bw

test-hello: $(BUILD)/test_hello
	$(BUILD)/test_hello

verify-isa:
	KDIR=$(CURDIR) INC_DIR=$(GFX1032) MCPU=gfx1100 MACROS=rdna3.inc $(GFX1032)/verify_isa.sh

clean:
	rm -rf $(BUILD)/* 2>/dev/null || true

# gpu_model.asm: shared from gfx1032, compiled with -DGFX1100 for RDNA3 descriptors
$(BUILD)/gpu_model.o: $(GFX1032)/gpu_model.asm $(GFX1032)/rdna2_common.inc $(GFX1032)/kfd_consts.inc rdna3.inc $(KERNELS) | $(BUILD)
	$(NASM) $(ENGFLAGS) -I$(GFX1032)/ -DGFX1100 -o $@ $<

$(BUILD)/main.o: $(DENSE)/main.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 -DGFX1100 -o $@ $<

$(BUILD)/kquant_host.o: $(GFX1032)/kquant_host.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/gguf_loader.o: $(DENSE)/gguf_loader.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -DRDNA2 -DGFX1100 -o $@ $<

$(BUILD)/tokenizer_gguf.o: $(DENSE)/tokenizer_gguf.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/sampling.o: $(DENSE)/sampling.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm | $(BUILD)
	$(NASM) $(ENGFLAGS) -o $@ $<

$(BUILD)/asm-llm-rdna3: $(ENG_OBJS)
	$(LD) $(LDFLAGS) -o $@ $(ENG_OBJS)