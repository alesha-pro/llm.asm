# shared/riscv64/Makefile -- RISC-V kernel test harness (qemu-riscv64 user-mode).
# Baseline kernels run on the default rv64gc cpu; the RVV kernels (test_dotv,
# test_rmsv) need -cpu rv64,v=true.
CC    := riscv64-linux-gnu-gcc
QEMU  := qemu-riscv64
BASE  := test_dot test_rms test_dotq8 test_matmul test_rope test_tiled test_sm test_silu test_dq test_am test_layer test_attn test_qx test_va test_exp test_relu test_layer2 test_rs
RVV   := test_dotv test_rmsv test_dqv test_vav test_smv test_slv test_isa test_dispatch
TESTS := $(BASE) $(RVV)

all: $(TESTS)

test: $(TESTS)
	@for t in $(BASE); do ./$$t >/dev/null 2>&1 && echo "$$t PASS" || { echo "$$t FAIL"; exit 1; }; done
	@for t in $(RVV); do $(QEMU) -cpu rv64,v=true ./$$t >/dev/null 2>&1 && echo "$$t PASS (rvv)" || { echo "$$t FAIL"; exit 1; }; done
	@echo "ALL RISC-V KERNEL TESTS PASSED ($(words $(TESTS)) kernels)"

test_dispatch: test_dispatch.c isa.c math.S
	$(CC) -static -O2 test_dispatch.c isa.c math.S -lm -o test_dispatch

test_isa: test_isa.c isa.c math.S
	$(CC) -static -O2 test_isa.c isa.c math.S -lm -o test_isa

%: %.c math.S
	$(CC) -static -O2 $< math.S -lm -o $@

clean:
	rm -f $(TESTS)

.PHONY: all test clean
