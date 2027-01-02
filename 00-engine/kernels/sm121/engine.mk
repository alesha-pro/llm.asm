# Rules for the opt-in nvidia-gb10 AArch64 Linux target; included by 00-engine/Makefile
# when targets/nvidia-gb10.mk sets TARGET_ENGINE_MK. The build lives in kernels/sm121.

GB10_KERNELS := kernels/$(GPU_KERNEL_DIR)
GB10_BUILD   := build
GB10_CLI     := $(TARGET_BIN)/qwen4-gb10-resident
GB10_S_CLI   := $(GB10_KERNELS)/$(GB10_BUILD)/qwen4-gb10-resident

# Resolve relative MAIN/PLE against 00-engine (make's working directory).
GB10_MAIN := $(if $(MAIN),$(if $(filter /%,$(MAIN)),$(MAIN),$(CURDIR)/$(MAIN)),)
GB10_PLE  := $(if $(PLE),$(if $(filter /%,$(PLE)),$(PLE),$(CURDIR)/$(PLE)),)

GB10_UNSUPPORTED := extra iso verify-sass verify-sse2 test-trace

# Serialize kernel-pack and test-cpu; their submakes share sm121 build outputs.
.NOTPARALLEL:

.PHONY: all engine linux kernel-pack verify-static test-cpu clean help FORCE
.PHONY: $(GB10_UNSUPPORTED)

all: engine

engine: linux

linux: $(GB10_CLI)

$(TARGET_BIN):
	mkdir -p "$@"

FORCE:

# Pin mode and BUILD so inherited overrides cannot redirect the build or copy a stale binary.
$(GB10_CLI): FORCE | $(TARGET_BIN)
	@test -n "$(GB10_MAIN)" && test -n "$(GB10_PLE)" || { echo "error: set MAIN and PLE to the GGUF paths" >&2; exit 1; }
	$(MAKE) -C "$(GB10_KERNELS)" GB10=1 RESIDENT=1 DUMP_LOGITS=0 BUILD=$(GB10_BUILD) all MAIN="$(GB10_MAIN)" PLE="$(GB10_PLE)"
	cp -f "$(GB10_S_CLI)" "$(GB10_CLI)"

kernel-pack:
	$(MAKE) -C "$(GB10_KERNELS)" GB10=1 RESIDENT=1 gb10-pack

test-cpu:
	$(MAKE) -C "$(GB10_KERNELS)" GB10=1 RESIDENT=1 check-iq

verify-static: linux
	@set -e; b="$(GB10_CLI)"; \
	echo "Checking $$b"; \
	readelf -hW "$$b" | grep -q 'AArch64' || { echo "$$b: not an AArch64 executable" >&2; exit 1; }; \
	headers=$$(readelf -lW "$$b"); \
	if echo "$$headers" | grep -q INTERP; then echo "$$b: dynamic interpreter present" >&2; exit 1; fi; \
	if echo "$$headers" | grep -q 'DYNAMIC'; then echo "$$b: dynamic section present" >&2; exit 1; fi; \
	if readelf -dW "$$b" 2>/dev/null | grep -Eq '\((NEEDED|SONAME|RPATH|RUNPATH)\)'; then echo "$$b: dynamic dependencies present" >&2; exit 1; fi; \
	echo "$$headers" | grep -Eq 'GNU_STACK.* RW ' || { echo "$$b: GNU_STACK is not RW non-executable" >&2; exit 1; }

clean:
	rm -f "$(GB10_CLI)"
	-rmdir "$(TARGET_BIN)" 2>/dev/null || true
	$(MAKE) -C "$(GB10_KERNELS)" clean

$(GB10_UNSUPPORTED):
	@echo "$(TARGET) does not support $@ (AArch64 Linux SM121 host target only)" >&2; exit 2

help:
	@echo "00-engine (llm.asm) targets [TARGET=$(TARGET), GPU_ISA=$(GPU_ISA)]:"
	@echo "  make MAIN=<main.gguf> PLE=<ple.gguf>   - Build $(GB10_CLI) (requires both paths)"
	@echo "  make all | engine | linux              - Build $(GB10_S_CLI) and copy $(GB10_CLI)"
	@echo "  make verify-static                     - Verify static AArch64 CLI: no INTERP/dynamic deps, RW GNU_STACK"
	@echo "  make kernel-pack                       - Build the GB10 kernel pack (no model)"
	@echo "  make test-cpu                          - Run the offline IQ launch check (no model)"
	@echo "  make clean                             - Remove the copied CLI and GB10 build tree"
