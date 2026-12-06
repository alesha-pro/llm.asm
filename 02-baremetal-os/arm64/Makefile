# Phase 2 arm64 port — bare-metal kernel (qemu -M virt). Toolchain + ISA variants:
# shared/arm64/Makefile.defs. Entry _start at 0x40080000 (linker.ld).
# Links the SAME shared kernels as the phase-1 Linux port (math/matmul) — first step of
# "bare-metal engine": the NEON kernels must run at EL1 before the transformer does.

include ../../shared/arm64/Makefile.defs

.PHONY: all qemu-run run qemu-run-smp verify-smp clean
all: kernel.elf

boot.o kernel.o: %.o: %.S linker.ld
	$(AS) $(ASFLAGS) $< -o $@

math.o: $(ARM64_SHARED)math.S
	$(AS) $(ASFLAGS) $< -o $@

matmul.o: $(ARM64_SHARED)matmul.S
	$(AS) $(ASFLAGS) $< -o $@

transformer.o: $(ARM64_SHARED)transformer.S
	$(AS) $(ASFLAGS) $< -o $@

tokenizer.o: $(ARM64_SHARED)tokenizer.S
	$(AS) $(ASFLAGS) $< -o $@

kernel.elf: boot.o kernel.o math.o matmul.o transformer.o tokenizer.o
	$(LD) -T linker.ld -o $@ $^

qemu-run: kernel.elf
	timeout 60 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 1024M -nographic \
	  -kernel kernel.elf \
	  -device loader,file=../../models/qwen3-0.6b-q8_0.asmbin,addr=0x48000000

run: qemu-run

# SMP bring-up probe (round-91): PSCI CPU_ON via HVC (EL1 conduit) releases
# the secondary; -smp 2 required.
qemu-run-smp: kernel.elf
	timeout 60 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -smp 2 -m 1024M -nographic \
	  -kernel kernel.elf \
	  -device loader,file=../../models/qwen3-0.6b-q8_0.asmbin,addr=0x48000000

# SMP bring-up verification (round-91): PSCI CPU_ON via HVC at EL1.
verify-smp: kernel.elf
	bash tests/verify_smp.sh

clean:
	rm -f *.o kernel.elf
