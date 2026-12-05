# Volta SM70 (GV100 / Dual Tesla V100-SXM2-16GB):
# Pure x86-64 NASM + Hand-Assembled SM70 SASS Qwen3.8-27B --tp 2 Engine
# Zero libc. Zero libcuda.so. Zero cuBLAS. Zero NCCL. Built ONLY with nasm + ld.

NASM      := nasm
LD        := ld
DENSE     := ../dense
SHARED    := ../../../../shared
BUILD     := build
TRACKAB_FLAGS ?=
NASMFLAGS := -Werror -f elf64 -I. -I$(DENSE) -I$(SHARED) $(EXTRA_NASMFLAGS) $(TRACKAB_FLAGS)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

COMMON_OBJS := \
	$(BUILD)/nvrm.o \
	$(BUILD)/kernels_all_q38.o \
	$(BUILD)/gguf_qwen38.o \
	$(BUILD)/gguf_dflash2.o \
	$(BUILD)/tokenizer_gguf.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/math.o

.PHONY: all prof audit clean

all: $(BUILD)/asm-llm-qwen38

prof: $(BUILD)/asm-llm-qwen38-prof

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvrm.o: $(DENSE)/nvrm.asm $(DENSE)/nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/kernels_all_q38.o: kernels_all_q38.asm hmma_64x64_sm70.inc kernels_dequant_sm70.asm kernels_gemm_f16_sm70.asm kernels_gemm_f16_128x128_sm70.asm kernels_gemm_f16_128x128_4w_sm70.asm kernels_qwen38_sm70.asm kernels_nvlink_q38_sm70.asm kernels_q3_conv_ab_sm70.asm kernels_q4_gdn_wy_sm70.asm kernels_q6_streamk_sm70.asm kernels_q8_fa2_256_sm70.asm kernels_q9a_ab_hmma_sm70.asm kernels_trackb_128x256_sm70.asm kernels_trackc_gdn_nvlink_sm70.asm kernels_tracka_fused_dq_sm70.asm kernels_trackab_fused_128x256_sm70.asm kernels_trackd_dflash2_sm70.asm kernels_p3_nongemm_sm70.asm kernels_p2_nvlink_sm70.asm kernels_p1_256x128_sm70.asm kernels_q19_decode_rocket_sm70.asm kernels_q20_h884_sm70.asm kernels_q20_gdn_f16_sm70.asm kernels_q21_compact_decode_sm70.asm kernels_q22_decode_bw_sm70.asm kernels_q23_m6lite_sm70.asm kernels_vision_sm70.asm $(DENSE)/sass_sm70.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gguf_qwen38.o: gguf_qwen38.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gguf_dflash2.o: gguf_dflash2.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/qwen38_engine.o: qwen38_engine.asm dflash2_runtime.inc async_ce_nvrm.inc vision_runtime.inc vision_engine.inc $(DENSE)/nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/qwen38_engine_prof.o: qwen38_engine.asm dflash2_runtime.inc async_ce_nvrm.inc vision_runtime.inc vision_engine.inc $(DENSE)/nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -DPROFILE_QMD -o $@ $<

$(BUILD)/main.o: main.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/main_prof.o: main.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -DPROFILE_QMD -o $@ $<

$(BUILD)/tokenizer_gguf.o: $(DENSE)/tokenizer_gguf.asm $(DENSE)/pretokenizer.inc $(DENSE)/unicode_categories.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/asm-llm-qwen38: $(COMMON_OBJS) $(BUILD)/qwen38_engine.o $(BUILD)/main.o
	$(LD) $(LDFLAGS) -o $@ $^
	ls -lh $@

$(BUILD)/asm-llm-qwen38-prof: $(COMMON_OBJS) $(BUILD)/qwen38_engine_prof.o $(BUILD)/main_prof.o
	$(LD) $(LDFLAGS) -o $@ $^
	ls -lh $@

audit: $(BUILD)/kernels_all_q38.o $(BUILD)/asm-llm-qwen38
	python3 $(DENSE)/audit_sass_sm70.py $(BUILD)/kernels_all_q38.o $(BUILD)/asm-llm-qwen38
	python3 ../../../tools/sass-toolchain/sass.py verify --arch SM70 --nvdisasm "$${NVDISASM:-nvdisasm}" $(BUILD)/kernels_all_q38.o
	python3 check_raw_sm70.py $(BUILD)/kernels_all_q38.o

clean:
	rm -rf $(BUILD)
