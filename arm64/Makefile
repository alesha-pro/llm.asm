# arm64 port of llm.asm Phase 1 - build with binutils-aarch64-linux-gnu,
# run with qemu-aarch64 -cpu cortex-a72 (Raspberry Pi 4 exact ISA baseline).

# ISA variants (see README):
#   v80  armv8-a               -default - Cortex-A72 / Raspberry Pi 4 / all ARMv8.0
#   v82  armv8.2-a+dotprod     - Cortex-A76+ / Graviton3 / Apple M1 / Samsung/?
#   v86  armv8.6-a+dotprod+i8mm - Cortex-A715 / Apple M4-class
#   v88  armv8.8-a+sve+dotprod+i8mm - SVE target (Apple M2 Pro/Max, next-gen);
#         currently uses the same sshll+smlal path — no SVE instructions yet

ISA      ?= v80

ifeq ($(ISA),v80)
MARCH   := armv8-a
DEFINES := --defsym ISA_DOTPROD=0
else ifeq ($(ISA),v82)
MARCH   := armv8.2-a+dotprod
DEFINES := --defsym ISA_DOTPROD=1
else ifeq ($(ISA),v86)
MARCH   := armv8.6-a+dotprod+i8mm
DEFINES := --defsym ISA_DOTPROD=1 --defsym ISA_I8MM=1
else ifeq ($(ISA),v88)
MARCH   := armv8.8-a+sve+dotprod+i8mm
DEFINES := --defsym ISA_DOTPROD=1 --defsym ISA_I8MM=1 --defsym ISA_SVE=1
else
$(error unknown ISA=$(ISA); expected v80, v82, v86 or v88)
endif

AS      := aarch64-linux-gnu-as
LD      := aarch64-linux-gnu-ld
ASFLAGS := -march=$(MARCH) $(DEFINES)

ifeq ($(ISA),v80)
QEMU    := qemu-aarch64 -cpu cortex-a72
else
QEMU    := qemu-aarch64 -cpu max
endif

CORE    := syscalls.o math.o matmul.o threads.o tokenizer.o transformer.o
ALL     := $(CORE)

.PHONY: all test clean
all: asm-llm-a64 test_math-a64

%.o: %.S constants.inc
	$(AS) $(ASFLAGS) $< -o $@

test: all
	python3 ../scripts/test_math.py ./run-a64.sh

asm-llm-a64: main.o $(ALL)
	$(LD) -o $@ $^

test_math-a64: test_math.o $(ALL)
	$(LD) -o $@ $^

clean:
	rm -f *.o asm-llm-a64 test_math-a64