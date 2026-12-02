# arm64 port of llm.asm Phase 1 — build with binutils-aarch64-linux-gnu,
# run with qemu-aarch64 -cpu cortex-a72 (Raspberry Pi 4 exact ISA baseline).
AS      := aarch64-linux-gnu-as
LD      := aarch64-linux-gnu-ld
ASFLAGS := -march=armv8-a
QEMU    := qemu-aarch64 -cpu cortex-a72

CORE    := syscalls.o math.o matmul.o threads.o tokenizer.o transformer.o
ALL     := $(CORE)

.PHONY: all test clean
all: asm-llm-a64 test_math-a64

%.o: %.S constants.inc
	$(AS) $(ASFLAGS) $< -o $@

test_sys: test_sys.o syscalls.o
	$(LD) -o $@ $^

test: test_sys
	$(QEMU) ./test_sys; echo "rc=$$?"

asm-llm-a64: main.o $(ALL)
	$(LD) -o $@ $^

test_math-a64: test_math.o $(ALL)
	$(LD) -o $@ $^

clean:
	rm -f *.o asm-llm-a64 test_math-a64 test_sys
