# 06 Zero-App Ephemeral OS — arm64 (milestone 2: boot + kernel). qemu -M virt.
# Toolchain + ISA variants: shared/arm64/Makefile.defs (same as 02).
include ../../shared/arm64/Makefile.defs

.PHONY: all qemu-run run clean
all: kernel.elf

boot.o kernel.o: %.o: %.S linker.ld
	$(AS) $(ASFLAGS) $< -o $@

kernel.elf: boot.o kernel.o
	$(LD) -T linker.ld -o $@ $^

qemu-run: kernel.elf
	timeout 30 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic -kernel kernel.elf

run: qemu-run

clean:
	rm -f *.o kernel.elf
