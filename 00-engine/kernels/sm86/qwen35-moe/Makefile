BASE := ../dense
SHARED := ../../../../shared
BUILD := build
# make SASS_DEFINES=-DSASS_SM120 builds for the RTX 5090 (see ../../../PORTING_SM120.md).
ASM := nasm $(ASMFLAGS) $(SASS_DEFINES) -Werror -f elf64 -I./ -I$(BUILD)/ -I../../../runtime/http-server/ -I$(BASE)/ -I$(SHARED)/
DISASM ?= nvdisasm
OBJS := $(addprefix $(BUILD)/,main.o kernels.o nvrm.o math.o syscalls.o tokenizer.o pretok.o)
.PHONY: all verify clean FORCE
all: $(BUILD)/qwen35
clean:
	rm -rf $(BUILD)
$(BUILD):
	mkdir -p $@
# Rebuild the objects that depend on SASS_DEFINES (e.g. -DSASS_SM120) when it changes.
$(BUILD)/sass.flags: FORCE | $(BUILD)
	@echo '$(SASS_DEFINES)' | cmp -s - $@ || echo '$(SASS_DEFINES)' > $@
$(BUILD)/main.o: main.asm $(BUILD)/sass.flags $(wildcard *.inc) gguf_qwen35.asm $(wildcard host_*.asm) | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/q8_imma.inc: base_kernels/kernels_prefill_sm86.asm Makefile | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" }' $< > $@
$(BUILD)/decode_quant.inc: base_kernels/kernels_q4k_dp4a_sm86.asm Makefile | $(BUILD)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" } /^%endmacro/ { macro = 0 }' $< > $@
# P20: the dense pack's SM120 k_swiglu_quant_q8_batch, included by kernels_sm120_prefill.asm only.
$(BUILD)/swiglu_q8.inc: $(BASE)/kernels_prefill_sm86.asm Makefile | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "4:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" }' $< > $@
# The dense pack's K-quant IMMA prefill GEMM core and its GGUF-block loaders.
$(BUILD)/kq_imma.inc: $(BASE)/q4k/kernels_kq_imma_sm86.inc $(BASE)/q4k/kernels_kq_gguf_sm86.inc $(BASE)/q4k/kernels_mv_gguf_sm86.inc Makefile | $(BUILD)
	cat $(BASE)/q4k/kernels_kq_imma_sm86.inc $(BASE)/q4k/kernels_kq_gguf_sm86.inc $(BASE)/q4k/kernels_mv_gguf_sm86.inc | awk '{ if ($$0 == "align 256") print "KERNEL_ALIGN"; else print; if ($$0 ~ /^k_[a-z0-9_]*:$$/) print "    L2_ENTRY" }' > $@
$(BUILD)/kernels.o: kernels.asm $(BUILD)/sass.flags $(BUILD)/kq_imma.inc $(BUILD)/swiglu_q8.inc $(BUILD)/decode_quant.inc kernels_dp4a.asm $(BUILD)/q8_imma.inc kernels_decode.asm kernels_mtp_pair.asm conv4_output.inc kernels_prefill.asm kernels_attention.asm kernels_qwen4.asm kernels_sm120_prefill.asm kernels_sm120_decode.asm sass_qwen35_ext.inc p20_flags.inc $(BASE)/sass_sm86.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/nvrm.o: $(BASE)/nvrm.asm $(BUILD)/sass.flags $(BASE)/nvrm_consts.inc $(BASE)/qmd_v5_table.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	(cd $(SHARED) && nasm $(ASMFLAGS) -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)
$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/qwen35: $(OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^
ifneq (,$(filter -DQ4_MIXED,$(SASS_DEFINES)))
ifneq (,$(filter -DPAGED_KV,$(SASS_DEFINES)))
ifeq (,$(wildcard kv_cover.inc))
$(error PAGED_KV needs the demand-backed KV implementation; omit it for eager allocation)
endif
endif
SCHED := ../../../runtime/scheduler
$(BUILD)/main.o: $(SCHED)/scheduler_abi.inc
$(BUILD)/qwen35: $(BUILD)/scheduler.o
$(BUILD)/scheduler.o: $(SCHED)/scheduler.asm $(wildcard $(SCHED)/*.inc) | $(BUILD)
	nasm -Werror -f elf64 -I$(SCHED)/ -o $@ $<
endif
ifneq (,$(filter -DQ4_BATCH_HEAD,$(SASS_DEFINES)))
ifeq (,$(shell grep -l 'k_gemm_q6_k_q8_1_b2' base_kernels/kernels_q4k_dp4a_sm86.asm))
$(error Q4_BATCH_HEAD needs the two-row Q6_K kernel; omit it for chained decode)
endif
endif
SLOT_OBJS := $(BUILD)/slot-scheduler.o $(BUILD)/syscalls.o
.PHONY: test-slot-prompt
test-slot-prompt:
	$(MAKE) BUILD=$(BUILD)/turn SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP" $(BUILD)/turn/slot-prompt
	PYTHONPATH=tests python3 -B -c "from pathlib import Path; from test_model import fixture; fixture(Path('$(BUILD)/turn/slot.gguf'), (12,12,13))"
	$(BUILD)/turn/slot-prompt $(BUILD)/turn/slot.gguf

$(BUILD)/slot-prompt: tests/slot_prompt.asm $(BUILD)/qwen35
	$(ASM) -o $@.o $<
	ld -static -nostdlib -z noexecstack -e check_slot_prompt -o $@ $@.o $(filter-out $(BUILD)/main.o,$(OBJS)) $(BUILD)/scheduler.o

.PHONY: test-kv-blocks
test-kv-blocks: test-slots
	nasm -Werror -f elf64 -o $(BUILD)/kv-blocks.o tests/test_kv_blocks.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/kv-blocks $(BUILD)/kv-blocks.o
	$(BUILD)/kv-blocks
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -o $(BUILD)/slot-oom.o tests/slot_oom.asm
	ld -static -nostdlib -z noexecstack -e oom_start -o $(BUILD)/slot-oom $(BUILD)/slot-oom.o $(SLOT_OBJS)
	python3 -B tests/test_slot_oom.py $(BUILD)/slot-oom

.PHONY: test-slot-replay
test-slot-replay: test-slots
	nasm -Werror -f elf64 -DTRACE_TURNS -I../../../runtime/http-server/ -o $(BUILD)/slot-base.o tests/slot_http.asm
	nasm -Werror -f elf64 -DTRACE_TURNS -DSERVE_REPLAY -I../../../runtime/http-server/ -o $(BUILD)/slot-replay.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-base $(BUILD)/slot-base.o $(SLOT_OBJS)
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-replay $(BUILD)/slot-replay.o $(SLOT_OBJS)
	python3 -B tests/test_slot_replay.py $(BUILD)/slot-base $(BUILD)/slot-replay

.PHONY: test-slots
test-slots: $(BUILD)/syscalls.o | $(BUILD)
	cd ../../../runtime/scheduler && nasm -Werror -f elf64 -o $(abspath $(BUILD))/slot-scheduler.o scheduler.asm
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -o $(BUILD)/slot-fixture.o tests/slot_http.asm
	ld -static -nostdlib -z noexecstack -o $(BUILD)/slot-fixture $(BUILD)/slot-fixture.o $(SLOT_OBJS)
	python3 -B tests/test_slot_stream.py $(BUILD)/slot-fixture
	python3 -B tests/test_slot_errors.py $(BUILD)/slot-fixture
	python3 -B tests/test_multi_slots.py $(BUILD)/slot-fixture
ifneq (,$(wildcard kv_cover.inc))
	nasm -Werror -f elf64 -I../../../runtime/http-server/ -o $(BUILD)/slot-kv.o tests/test_slot_kv.asm
	ld -static -nostdlib -z noexecstack -e check_slot_kv -o $(BUILD)/slot-kv $(BUILD)/slot-kv.o $(SLOT_OBJS)
	$(BUILD)/slot-kv
endif
verify: $(BUILD)/qwen35
	objcopy -O binary -j .rodata $(BUILD)/kernels.o $(BUILD)/sm86.bin
	$(DISASM) -b SM86 $(BUILD)/sm86.bin >$(BUILD)/sm86.dis
	python3 tests/verify_sass.py $(BUILD)/sm86.bin $(BUILD)/sm86.dis
	! readelf -l $(BUILD)/qwen35 | grep INTERP
	wc -c $(BUILD)/sm86.bin $(BUILD)/qwen35

.PHONY: test-emu
test-emu:
	$(MAKE) -C ../dense build/kernels_sm86.o
	python3 -B -m unittest -v tests/test_sass_emu.py

.PHONY: test-decode-checks
test-decode-checks:
	python3 -m py_compile tests/check_d*_decode.py

.PHONY: test-prefill-ref
test-prefill-ref:
	python3 -m py_compile tests/check_p2*_prefill.py tests/sim_moe_hmma_sm120.py tests/test_delta_wy.py
	python3 tests/test_delta_wy.py
	python3 tests/sim_moe_hmma_sm120.py

# Requires NumPy and nvdisasm, but no GPU.
.PHONY: test-wy-tail
test-wy-tail: wy_dir = $(BUILD)/wy-tail
test-wy-tail:
	$(MAKE) BUILD=$(wy_dir) SASS_DEFINES="-DSASS_SM120 -DWY_MASK_TAIL" all
	objcopy -O binary -j .rodata $(wy_dir)/kernels.o $(wy_dir)/k.bin
	$(DISASM) -b SM120 -raw $(wy_dir)/k.bin > $(wy_dir)/k.dis
	nm -n $(wy_dir)/kernels.o > $(wy_dir)/k.syms
	python3 -B tests/test_delta_wy.py $(wy_dir)
	python3 -B tests/check_p20_prefill.py $(wy_dir) ab

.PHONY: test-pdl
$(BUILD)/libpdl_test.so: tests/native_pdl_test.asm host_pdl.inc pdl_whitelist.inc | $(BUILD)
	nasm -Werror -f elf64 -I./ $< -o $(BUILD)/native_pdl_test.o
	ld -shared -Bsymbolic -z noexecstack -o $@ $(BUILD)/native_pdl_test.o

test-pdl: $(BUILD)/libpdl_test.so tests/test_pdl_bake.py
	python3 -B tests/test_pdl_bake.py $(BUILD)/libpdl_test.so

# GPU checks (need a GPU, so not in CI). Build with the same SASS_DEFINES as the target, e.g.
#   make SASS_DEFINES=-DSASS_SM120 test-mtp MODEL=qwen4.gguf PLE=qwen4-ple.gguf GPU=0
# test-mtp checks MTP against --no-mtp on Qwen4; its parity fixes are SM120 only.
GPU ?= 0
.PHONY: test-mtp test-long-prefill test-max-seq-hint
test-mtp: $(BUILD)/qwen35
	python3 tests/test_mtp.py $(BUILD)/qwen35 "$(MODEL)" "$(PLE)" --gpu $(GPU)
test-long-prefill: $(BUILD)/qwen35
	python3 tests/test_long_prefill.py $(BUILD)/qwen35 "$(MODEL)" --gpu $(GPU) $(if $(PLE),--ple-gguf "$(PLE)")
test-max-seq-hint: $(BUILD)/qwen35
	python3 tests/test_max_seq_hint.py $(BUILD)/qwen35 "$(MODEL)" --gpu $(GPU) $(if $(PLE),--ple-gguf "$(PLE)")
