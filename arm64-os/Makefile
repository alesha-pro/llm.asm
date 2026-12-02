# arm64 bare-metal port (Phase 2) — build with binutils-aarch64-linux-gnu.
# Runs on qemu -machine virt; the .asmbin is passed via qemu -device loader.

AS      := aarch64-linux-gnu-as
LD      := aarch64-linux-gnu-ld
ASFLAGS := -march=armv8-a
LDFLAGS := -T linker.ld -o kernel.elf

.PHONY: all run clean
all: kernel.elf

kernel.elf: boot.S kernel.S linker.ld
	$(AS) $(ASFLAGS) boot.S -o boot.o
	$(AS) $(ASFLAGS) kernel.S -o kernel.o
	$(LD) $(LDFLAGS) boot.o kernel.o

qemu-run: kernel.elf
	timeout 60 qemu-system-aarch64 -M virt -cpu cortex-a72 -m 1024M -nographic \
	  -kernel kernel.elf \
	  -device loader,file=../models/qwen3-0.6b-q8_0.asmbin,addr=0x48000000

run: qemu-run

clean:
	rm -f *.o kernel.elf
