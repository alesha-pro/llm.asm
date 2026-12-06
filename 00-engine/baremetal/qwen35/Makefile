SHELL := /bin/bash
GPU_ISA ?= sm86
HTTP := ../../runtime/http-server
SHARED := ../../../shared
BUILD := build

ifeq ($(GPU_ISA),gfx803)
# AMD Polaris: the host code is the sm86 one (graph, GGUF, tokenizer); the
# SASS kernels.o is replaced by the gfx803 pack (built by ../Makefile
# TARGET=amd-polaris10) and host_device.asm by kernels/gfx803/host_device_gfx803.asm.
QWEN35 := ../../kernels/sm86/qwen35-moe
BASE := ../../kernels/sm86/dense
GFX803 := ../../kernels/gfx803
ISA_FLAGS := -DGPU_GFX803 -I$(GFX803)/
KOBJ := $(BUILD)/kernels_gfx803.o
else
QWEN35 := ../../kernels/$(GPU_ISA)/qwen35-moe
BASE := ../../kernels/$(GPU_ISA)/dense
ISA_FLAGS :=
KOBJ := $(BUILD)/kernels.o
endif
ASM := nasm -Werror -f elf64 -I./ -I$(QWEN35)/ -I$(BUILD)/ -I$(HTTP)/ -I$(BASE)/ -I$(SHARED)/ $(ISA_FLAGS)

.PHONY: all clean
all: $(BUILD)/qwen35_bm.bin

$(BUILD):
	mkdir -p $@

# the ISA the objects in $(BUILD) were built for: a switch rebuilds them
.PHONY: $(BUILD)/isa.force
$(BUILD)/isa.stamp: $(BUILD)/isa.force | $(BUILD)
	@printf '%s\n' '$(GPU_ISA)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

$(BUILD)/q8_imma.inc: $(QWEN35)/base_kernels/kernels_prefill_sm86.asm | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print }' $< > $@

$(BUILD)/decode_quant.inc: $(QWEN35)/base_kernels/kernels_q4k_dp4a_sm86.asm | $(BUILD)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print } /^%endmacro/ { macro = 0 }' $< > $@

$(BUILD)/kernels.o: $(QWEN35)/kernels.asm $(wildcard $(QWEN35)/kernels_*.asm $(QWEN35)/*.inc) $(BUILD)/decode_quant.inc $(BUILD)/q8_imma.inc $(BUILD)/isa.stamp | $(BUILD)
	$(ASM) -o $@ $<

$(BUILD)/kernels_gfx803.asm: ../build/gfx803_kernels.inc ../build/gfx803_kernels.bin bm_qwen35_main.asm ../../tools/gfx803_engine_kernels.py | $(BUILD)
	python3 ../../tools/gfx803_engine_kernels.py ../build/gfx803_kernels.inc ../build/gfx803_kernels.bin bm_qwen35_main.asm $@

$(BUILD)/kernels_gfx803.o: $(BUILD)/kernels_gfx803.asm $(BUILD)/isa.stamp
	$(ASM) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc $(BUILD)/isa.stamp | $(BUILD)
	$(ASM) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc $(BUILD)/isa.stamp | $(BUILD)
	$(ASM) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	(cd $(SHARED) && nasm -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)

$(BUILD)/bm_qwen35_main.o: bm_qwen35_main.asm $(wildcard $(QWEN35)/host_*.asm $(QWEN35)/gguf_*.asm $(GFX803)/host_*.asm) $(BUILD)/isa.stamp | $(BUILD)
	$(ASM) -o $@ $<

$(BUILD)/qwen35_bm.elf: bm_qwen35.ld $(BUILD)/bm_qwen35_main.o $(KOBJ) $(BUILD)/math.o $(BUILD)/tokenizer.o $(BUILD)/pretok.o
	ld -static -nostdlib -z noexecstack -T bm_qwen35.ld -o $@ $(BUILD)/bm_qwen35_main.o $(KOBJ) $(BUILD)/math.o $(BUILD)/tokenizer.o $(BUILD)/pretok.o
	nm $@ | grep -E " (__bss_end|bm_qwen35_entry)"

$(BUILD)/qwen35_bm.bin: $(BUILD)/qwen35_bm.elf
	objcopy -O binary $< $@
	ls -lh $@

clean:
	rm -rf $(BUILD)
