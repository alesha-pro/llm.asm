# 04 Ring -1 arm64 — milestone 1: EL2-environment boot proof (qemu -M virt).
# Toolchain + ISA variants: shared/arm64/Makefile.defs (v80 default = QEMU_CPU
# cortex-a72, the Pi 4 CPU).  Entry _start at 0x40080000 (linker.ld).
include ../../shared/arm64/Makefile.defs

# m122: C toolchain for the hv/serial.c port runtime test (the rest of this
# Makefile is assembly-only, so Makefile.defs defines no CC).
CC      := aarch64-linux-gnu-gcc
CFLAGS  := -ffreestanding -nostdlib -Wall -march=$(MARCH) -I../hv

.PHONY: all qemu-run run verify verify-m2 verify-m3 qemu-run-el2 \
	qemu-run-smp verify-smp test-serial test-boot-helpers clean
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

# m122: hv/serial.c AArch64 port runtime test.  Builds the hv C serial module
# (PL011 MMIO serial_init/putc + the portable kprintf/hv_strlen/hv_strcmp core)
# with a bare-metal C entry, runs it under qemu, and prints four kprintf lines.
# The entry stub encodes two lessons -- see hv/test_serial.c: qemu -kernel
# provides no usable SP, and kprintf's variadic prologue saves q0-q7 so FP/SIMD
# must be enabled before any printf-family call.
test-serial:
	$(CC) $(CFLAGS) -c ../hv/serial.c ../hv/test_serial.c
	$(AS) $(ASFLAGS) ../hv/test_serial_start.S -o test_serial_start.o
	$(LD) -T linker.ld -o test_serial.elf serial.o test_serial.o test_serial_start.o
	@out="$$(timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic -kernel test_serial.elf 2>&1)"; printf '%s\n' "$$out" | grep -E 'hv-serial|hex=|str='; printf '%s\n' "$$out" | grep -q '\[hv-serial\] DONE' && echo 'test-serial: PASS -- PL011 serial + kprintf(%x/%d/%u/%s/%5d) + hv_strlen/hv_strcmp verified' || { echo 'test-serial: FAIL'; exit 1; }

# m123: ARM64 boot-helper layer runtime test (read_tsc / flush_host_tlb /
# enable_avx2_cpu).  Builds boot_helpers.c + the serial console + a bare-metal
# C test, runs under qemu, checks for PASS.  enable_avx2_cpu is exercised from
# a COLD FP state (the entry stub does not pre-enable FP), so the CPACR_EL1.FPEN
# write is a real test rather than a no-op.
test-boot-helpers:
	$(CC) $(CFLAGS) -c ../hv/serial.c ../hv/boot_helpers.c ../hv/test_boot_helpers.c
	$(AS) $(ASFLAGS) ../hv/test_boot_helpers_start.S -o test_boot_helpers_start.o
	$(LD) -T linker.ld -o test_boot_helpers.elf serial.o boot_helpers.o test_boot_helpers.o test_boot_helpers_start.o
	@out="$$(timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic -kernel test_boot_helpers.elf 2>&1)"; printf '%s\n' "$$out" | grep -E 'boot-helpers|enable_avx2|read_tsc|flush_host'; printf '%s\n' "$$out" | grep -q '\[boot-helpers\] PASS' && echo 'test-boot-helpers: PASS -- read_tsc(CNTVCT_EL0)/flush_host_tlb(TLBI)/enable_avx2_cpu(CPACR_EL1) verified' || { echo 'test-boot-helpers: FAIL'; exit 1; }

clean:
	rm -f *.o kernel.elf test_serial.elf test_boot_helpers.elf
