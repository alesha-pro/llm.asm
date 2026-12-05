# 04 Ring -1 arm64 — milestone 1: EL2-environment boot proof (qemu -M virt).
# Toolchain + ISA variants: shared/arm64/Makefile.defs (v80 default = QEMU_CPU
# cortex-a72, the Pi 4 CPU).  Entry _start at 0x40080000 (linker.ld).
include ../../shared/arm64/Makefile.defs

.PHONY: all qemu-run run verify verify-m2 verify-m3 qemu-run-el2 \
	qemu-run-smp verify-smp clean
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

# milestone 2: EL2 ('Ring -1') execution — virt's virtualization=on
# boots the flat image at EL2 (default off = EL1).
qemu-run-el2: kernel.elf
	timeout 15 qemu-system-aarch64 -M virt,virtualization=on -cpu $(QEMU_CPU) -m 512M -nographic \
	  -kernel kernel.elf

verify-m2: kernel.elf
	bash tests/verify_m2.sh

# milestone 3: guest entry/exit (VMRUN/#VMEXIT pair) under EL2.
verify-m3: kernel.elf
	bash tests/verify_m3.sh

# SMP bring-up probe (round-90): PSCI CPU_ON releases the secondary.
qemu-run-smp: kernel.elf
	timeout 15 qemu-system-aarch64 -M virt,virtualization=on -cpu $(QEMU_CPU) \
	  -smp 2 -m 512M -nographic -kernel kernel.elf

# milestone 4 (partial): PSCI conduit solved + SMP bring-up via CPU_ON.
verify-smp: kernel.elf
	bash tests/verify_smp.sh

clean:
	rm -f *.o kernel.elf
