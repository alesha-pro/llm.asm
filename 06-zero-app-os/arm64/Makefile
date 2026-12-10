# 06 Zero-App Ephemeral OS — arm64 (milestone 2: boot + kernel). qemu -M virt.
# Toolchain + ISA variants: shared/arm64/Makefile.defs (same as 02).
include ../../shared/arm64/Makefile.defs

.PHONY: all qemu-run run clean
all: kernel.elf

boot.o kernel.o zapp_llm.o uasm.o zapp_smp.o: %.o: %.S linker.ld
	$(AS) $(ASFLAGS) $< -o $@

# zapp_ai port (batch B1: memset/memcpy/memmove/str*/fmt_u64).
zapp_ai.o: zapp_ai.S linker.ld
	$(AS) $(ASFLAGS) $< -o $@

# display backend (m8e): includes font8x8.inc (the .rodata glyph table).
drivers.o: drivers.S font8x8.inc linker.ld
	$(AS) $(ASFLAGS) $< -o $@

# shared/arm64 NEON inference kernels (math.S + matmul.S) — milestone 4h.
# Built into this dir as *.o so `clean` (rm -f *.o) catches them; ASFLAGS
# already carries -I$(ARM64_SHARED) + the ISA defines from Makefile.defs.
SHARED_DIR := ../../shared/arm64

math.o: $(SHARED_DIR)/math.S $(SHARED_DIR)/constants.inc
	$(AS) $(ASFLAGS) $< -o $@

matmul.o: $(SHARED_DIR)/matmul.S $(SHARED_DIR)/constants.inc
	$(AS) $(ASFLAGS) $< -o $@

# frame160 port: print_eval_fault / print_eval_timeout, then run160_program.
# The x86 module is 908 lines; only the three functions run_ai_pipeline's caller
# needs are ported so far (see the header of frame160.S for what is left behind).
frame160.o: frame160.S macros.inc consts.inc linker.ld
	$(AS) $(ASFLAGS) $< -o $@

kernel.elf: boot.o kernel.o zapp_llm.o uasm.o zapp_smp.o zapp_ai.o drivers.o frame160.o math.o matmul.o
	$(LD) -T linker.ld -o $@ $^

# m139: attach the Qwen3-0.6B Q8_0 model (nvdimm_probes[5]=0x80000000) so
# zapp_ai runs the real AI instead of lightweight-sandbox mode; -m 2G gives
# DRAM [0x40000000,0xC0000000) to hold kernel + arena + 614 MiB model.
# Capy #13: zapp_llm_init only accepts the .zappm layout (ZAPP5M01 magic), NOT
# the .asmbin (ASML) the qwen3 export produces -- the default loader file falls
# back to "No MiniCPM5-2B .zappm attached".  Override MODEL= with a real
# exported .zappm to enable AI (or convert the .asmbin first).
MODEL ?= ../../models/qwen3-0.6b-q8_0.asmbin
qemu-run: kernel.elf
	timeout 120 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 2G -nographic \
	  -kernel kernel.elf \
	  -device loader,file=$(MODEL),addr=0x80000000

run: qemu-run

clean:
	rm -f *.o kernel.elf

# header dependencies (data files included by the .S sources)
kernel.o: ucase.inc
zapp_ai.o: tok.inc
zapp_ai.o: strpool.inc consts.inc macros.inc
kernel.o: consts.inc
frame160.o: consts.inc macros.inc
