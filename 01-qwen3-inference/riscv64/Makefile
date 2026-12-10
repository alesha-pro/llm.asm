# 01-qwen3-inference/riscv64 -- Phase 1 inference (RISC-V, rv64gc baseline).
CC   := riscv64-linux-gnu-gcc
QEMU := qemu-riscv64
SH   := ../../shared/riscv64
all: asm-llm-rv
asm-llm-rv: main.c $(SH)/math.S $(SH)/isa.c
	$(CC) -static -O2 main.c $(SH)/math.S $(SH)/isa.c -lm -o $@
run: asm-llm-rv
	$(QEMU) ./asm-llm-rv
clean:
	rm -f asm-llm-rv
.PHONY: all run clean
