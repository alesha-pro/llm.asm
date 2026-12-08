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

kernel.elf: boot.o kernel.o zapp_llm.o uasm.o zapp_smp.o zapp_ai.o drivers.o math.o matmul.o
	$(LD) -T linker.ld -o $@ $^

qemu-run: kernel.elf
	timeout 30 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic -kernel kernel.elf

run: qemu-run

clean:
	rm -f *.o kernel.elf

# header dependencies (data files included by the .S sources)
kernel.o: ucase.inc
zapp_ai.o: tok.inc
zapp_ai.o: strpool.inc consts.inc
kernel.o: consts.inc
zapp_ai.o: strpool.inc consts.inc
kernel.o: consts.inc
