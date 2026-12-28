SHELL := /bin/bash
GPU_ISA ?= sm86
QWEN35 := ../../kernels/$(GPU_ISA)/qwen35-moe
BASE := ../../kernels/$(GPU_ISA)/dense
HTTP := ../../runtime/http-server
SHARED := ../../../shared
BUILD := build
# -DGPU_TARGET_* from ../Makefile: selects gpu_strings.inc names (RTX 3090 / RTX 4090).
TARGET_DEFINES ?=
ASM := nasm -Werror -f elf64 -I./ -I$(QWEN35)/ -I$(BUILD)/ -I$(HTTP)/ -I$(BASE)/ -I$(SHARED)/
.DEFAULT_GOAL := all

# Match the Linux SM86 IQ codebook and kernel profile. MTP_K is an
# explicit opt-in here (the EFI bridge has no --mtp command line).
ifneq ($(filter -DGSQ_MMQ,$(SASS_DEFINES)),)
ifeq ($(strip $(GGML_COMMON)),)
$(error GSQ_MMQ requires GGML_COMMON)
endif
ifneq ($(TARGET_DEFINES),-DGPU_TARGET_GA10X)
$(error GSQ_MMQ requires TARGET=nvidia-ga10x)
endif
ASM += -DGSQ_MMQ $(filter -DMTP_K=%,$(SASS_DEFINES))
else ifneq ($(filter -DMTP_K=%,$(SASS_DEFINES)),)
$(error MTP_K requires -DGSQ_MMQ in the EFI profile)
endif
ifneq ($(strip $(GGML_COMMON)),)
ASM += -DQWEN4_GSQ
$(BUILD)/bm_qwen35_main.o: $(BUILD)/iq.bin
$(BUILD)/iq.bin: $(QWEN35)/tests/iq_tables.py $(GGML_COMMON) $(BUILD)/target.flags | $(BUILD)
	python3 -B $< "$(GGML_COMMON)" $@ $(if $(filter -DGSQ_MMQ,$(SASS_DEFINES)),--xs)
endif
ifneq ($(filter -DQ35_Q2_K,$(SASS_DEFINES)),)
ASM += -DQ35_Q2_K
$(BUILD)/kernels.o: $(QWEN35)/../quant-lab/q2k_sm86.inc
endif

.PHONY: all clean
all: $(BUILD)/qwen35_bm.bin

$(BUILD):
	mkdir -p $@

$(BUILD)/q8_imma.inc: $(QWEN35)/base_kernels/kernels_prefill_sm86.asm | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print }' $< > $@

$(BUILD)/decode_quant.inc: $(QWEN35)/base_kernels/kernels_q4k_dp4a_sm86.asm | $(BUILD)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print } /^%endmacro/ { macro = 0 }' $< > $@

# The dense pack's K-quant IMMA prefill GEMM core, its GGUF-block loaders and
# decode GEMVs, and its k_swiglu_quant_q8_batch.
$(BUILD)/kq_imma.inc: $(BASE)/q4k/kernels_kq_imma_sm86.inc $(BASE)/q4k/kernels_kq_gguf_sm86.inc $(BASE)/q4k/kernels_mv_gguf_sm86.inc | $(BUILD)
	cat $^ | awk '{ if ($$0 == "align 256") print "KERNEL_ALIGN"; else print }' > $@

$(BUILD)/swiglu_q8.inc: $(BASE)/kernels_prefill_sm86.asm | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "4:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print }' $< > $@

$(BUILD)/kernels.o: $(QWEN35)/kernels.asm $(BUILD)/target.flags $(wildcard $(QWEN35)/kernels_*.asm $(QWEN35)/*.inc) $(BUILD)/decode_quant.inc $(BUILD)/q8_imma.inc $(BUILD)/kq_imma.inc $(BUILD)/swiglu_q8.inc | $(BUILD)
	$(ASM) -o $@ $<

# Bare-metal CPU init only requires AVX/XSAVE, not FMA3; build math.o with AVX1=1.
$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc Makefile | $(BUILD)
	$(ASM) -DAVX1=1 -o $@ $<

# host_tokenizer.asm splits GGUF prompts; this payload has no Linux syscalls.
$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc Makefile | $(BUILD)
	$(ASM) -DBARE_METAL -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	(cd $(SHARED) && nasm -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)

# Rewritten only when TARGET_DEFINES change, so switching TARGET rebuilds the bridge.
.PHONY: $(BUILD)/target.flags.force
$(BUILD)/target.flags: $(BUILD)/target.flags.force | $(BUILD)
	@printf '%s\n' '$(TARGET_DEFINES) $(ASM) $(GGML_COMMON)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

$(BUILD)/bm_qwen35_main.o: bm_qwen35_main.asm json_gate.inc ../gpu_strings.inc $(BUILD)/target.flags $(wildcard $(QWEN35)/host_*.asm $(QWEN35)/gguf_*.asm $(QWEN35)/*.inc) $(BASE)/nvrm_consts.inc | $(BUILD)
	$(ASM) $(TARGET_DEFINES) -o $@ $<

$(BUILD)/qwen35_bm.elf: bm_qwen35.ld $(BUILD)/bm_qwen35_main.o $(BUILD)/kernels.o $(BUILD)/math.o $(BUILD)/tokenizer.o $(BUILD)/pretok.o
	ld -static -nostdlib -z noexecstack -T bm_qwen35.ld -o $@ $(BUILD)/bm_qwen35_main.o $(BUILD)/kernels.o $(BUILD)/math.o $(BUILD)/tokenizer.o $(BUILD)/pretok.o
	nm $@ | grep -E " (__bss_end|bm_qwen35_entry)"

$(BUILD)/qwen35_bm.bin: $(BUILD)/qwen35_bm.elf
	objcopy -O binary $< $@
	ls -lh $@

clean:
	rm -rf $(BUILD)
