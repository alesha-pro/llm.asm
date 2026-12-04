# 04 Ring -1 arm64 — milestone 1: EL2-environment boot proof (qemu -M virt).
# Toolchain + ISA variants: shared/arm64/Makefile.defs (v80 default = QEMU_CPU
# cortex-a72, the Pi 4 CPU).  Entry _start at 0x40080000 (linker.ld).
include ../../shared/arm64/Makefile.defs

.PHONY: all qemu-run run verify clean
all: kernel.elf

boot.o: boot.S linker.ld
	$(AS) $(ASFLAGS) boot.S -o boot.o

kernel.elf: boot.o
	$(LD) -T linker.ld -o $@ $^

qemu-run: kernel.elf
	timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic \
	  -kernel kernel.elf

run: qemu-run

verify: kernel.elf
	bash tests/verify_m1.sh

clean:
	rm -f *.o kernel.elf
