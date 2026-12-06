# Phase 3 arm64 — trainer port (v1: kernel layer first)
ARM64_SHARED := ../../shared/arm64/
include $(ARM64_SHARED)/Makefile.defs

all: test_sgemm-a64 test_kernels-a64 test_model-a64

test_sgemm-a64: tests/test_sgemm.o sgemm.o pool.o $(ARM64_SHARED)/syscalls.o
	$(LD) -static -o $@ $^

test_kernels-a64: tests/test_kernels.o sgemm.o kernels.o pool.o $(ARM64_SHARED)/math.o $(ARM64_SHARED)/syscalls.o
	$(LD) -static -o $@ $^

pool.o: pool.S
	$(AS) $(ASFLAGS) -I. pool.S -o $@

tests/test_kernels.o: tests/test_kernels.S
	$(AS) $(ASFLAGS) tests/test_kernels.S -o tests/test_kernels.o

$(ARM64_SHARED)/math.o:
	$(AS) $(ASFLAGS) -I$(ARM64_SHARED) $(ARM64_SHARED)/math.S -o $@

sgemm.o: sgemm.S
	$(AS) $(ASFLAGS) sgemm.S -o $@

kernels.o: kernels.S
	$(AS) $(ASFLAGS) kernels.S -o $@

$(ARM64_SHARED)/syscalls.o:
	$(AS) $(ASFLAGS) -I$(ARM64_SHARED) $(ARM64_SHARED)/syscalls.S -o $@

tests/test_sgemm.o: tests/test_sgemm.S sgemm.S
	$(AS) $(ASFLAGS) -I. tests/test_sgemm.S -o tests/test_sgemm.o

test: test_sgemm-a64 test_kernels-a64 test_model-a64
	python3 tests/test_sgemm.py
	python3 tests/test_kernels.py
	python3 tests/model_test.py

clean:
	rm -f *.o tests/*.o test_sgemm-a64 test_kernels-a64 test_model-a64
.PHONY: all test clean

asm-gpt-a64: main.o model.o kernels.o sgemm.o pool.o tui.o $(ARM64_SHARED)/math.o $(ARM64_SHARED)/syscalls.o
	$(LD) -static -o $@ $^

main.o: main.S trainer_constants.S
	$(AS) $(ASFLAGS) -I. main.S -o $@

tui.o: tui.S trainer_constants.S
	$(AS) $(ASFLAGS) -I. tui.S -o $@

test_model-a64: tests/test_model.o model.o kernels.o sgemm.o pool.o $(ARM64_SHARED)/math.o $(ARM64_SHARED)/syscalls.o
	$(LD) -static -o $@ $^

tests/test_model.o: tests/test_model.S
	$(AS) $(ASFLAGS) -I. tests/test_model.S -o $@

model.o: model.S
	$(AS) $(ASFLAGS) -I. model.S -o $@
