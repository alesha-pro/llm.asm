# Phase 3 arm64 — trainer port (v1: kernel layer first)
ARM64_SHARED := ../../shared/arm64/
include $(ARM64_SHARED)/Makefile.defs

all: test_sgemm-a64

test_sgemm-a64: tests/test_sgemm.o sgemm.o
	$(LD) -static -o $@ $^

sgemm.o: sgemm.S
	$(AS) $(ASFLAGS) sgemm.S -o sgemm.o

tests/test_sgemm.o: tests/test_sgemm.S sgemm.S
	$(AS) $(ASFLAGS) -I. tests/test_sgemm.S -o tests/test_sgemm.o

test: test_sgemm-a64
	python3 tests/test_sgemm.py

clean:
	rm -f *.o tests/*.o test_sgemm-a64
.PHONY: all test clean
