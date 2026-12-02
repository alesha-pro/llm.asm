# Phase 2 arm64 port — bare-metal kernel (qemu -M virt). Toolchain + ISA variants:
# shared/arm64/Makefile.defs. Entry _start at 0x40080000 (linker.ld).

include ../../shared/arm64/Makefile.defs

.PHONY: all qemu-run run clean
all: kernel.elf

%.o: %.S linker.ld
	$(AS) $(ASFLAGS) $< -o $@

kernel.elf: boot.o kernel.o
	$(LD) -T linker.ld -o $@ $^

qemu-run: kernel.elf
	timeout 60 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 1024M -nographic \
	  -kernel kernel.elf \
	  -device loader,file=../../models/qwen3-0.6b-q8_0.asmbin,addr=0x48000000

run: qemu-run

clean:
	rm -f *.o kernel.elf
