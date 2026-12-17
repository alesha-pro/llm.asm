# The op runtime (README.md): the graph programs (families/, assembled by the
# macros of opg.inc), the runtime (prog.asm, graph.asm, tok.asm), the NVIDIA
# encoder (encoders/qmd3.asm) and the sm86 kernel pack
# (../../kernels/sm86/ops_pack.asm), linked with the dense engine's kernel
# image, GGUF reader, tokenizer and nvrm.o into asm-llm-ops.
# Built ONLY with nasm + ld; the tests need python3.

NASM      := nasm
LD        := ld
SHARED    := ../../../shared
SM86      := ../../kernels/sm86
DENSE     := $(SM86)/dense
Q35       := $(SM86)/qwen35-moe
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I./ -Ifamilies/ -I$(DENSE)/ -I$(Q35)/ -I$(SHARED)/
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

# the dense engine's objects (its Makefile's default build: -DQ4K_VEC
# -DQ4K_COMPACT, the decode GEMVs and Q4_K rows the pack reads)
DENSE_OBJS := $(addprefix $(DENSE)/build/,kernels_sm86.o gguf_loader.o tokenizer_gguf.o \
	nvrm.o syscalls.o tokenizer.o pretok.o math.o)
OPS_OBJS := $(addprefix $(BUILD)/,main.o prog.o graph.o tok.o programs.o qmd3.o ops_pack.o)

.PHONY: all clean dense-objs q4k-check test-programs test-probe test-trace FORCE

all: $(BUILD)/asm-llm-ops

$(BUILD):
	mkdir -p $(BUILD)

# The pack's Q4_K rows are the dense engine's default ones (-DQ4K_VEC
# -DQ4K_COMPACT): with Q4K_VEC=0 its kernels read another row layout.
q4k-check:
ifneq ($(or $(Q4K_VEC),1),1)
	@echo "asm-llm-ops: not built with Q4K_VEC=$(Q4K_VEC): the sm86 pack reads the dense engine's default Q4_K rows (Q4K_VEC=1)" >&2; exit 1
endif

dense-objs: q4k-check FORCE
	$(MAKE) -C $(DENSE) $(patsubst $(DENSE)/%,%,$(DENSE_OBJS))

$(DENSE_OBJS): dense-objs ;

$(BUILD)/main.o: main.asm $(DENSE)/prompt_file.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/prog.o: prog.asm ops.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/graph.o: graph.asm ops.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tok.o: tok.asm $(SHARED)/constants.inc $(DENSE)/gguf_consts.inc $(Q35)/host_tokenizer.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/programs.o: families/programs.asm $(wildcard families/*.asm) opg.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/qmd3.o: encoders/qmd3.asm ops.inc $(DENSE)/nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/ops_pack.o: $(SM86)/ops_pack.asm ops.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/asm-llm-ops: $(OPS_OBJS) $(DENSE_OBJS) | q4k-check
	$(LD) $(LDFLAGS) -o $@ $(OPS_OBJS) $(DENSE_OBJS)
	ls -lh $@

# The graph programs: each family and tests/sample.asm assemble with nasm
# alone and read back whole (tests/opdump.py); sources with errors are refused.
test-programs:
	sh tests/test_programs.sh

# The probe on malformed GGUFs (tests/mkgguf.py writes them) and the engine
# each run goes to, without a GPU.
test-probe: $(BUILD)/asm-llm-ops
	sh tests/test_probe.sh

# The launch stream against the dense engine's, without a GPU: the program
# linked against the tracing NVRM (../../tools/trace; symbols kept for cmp.py)
# and tests/test_trace.sh.
TRACE := ../../tools/trace

$(BUILD)/trace_nvrm.o: $(TRACE)/trace_nvrm.asm | $(BUILD)
	$(NASM) -Werror -f elf64 -o $@ $<

$(BUILD)/asm-llm-ops-trace: $(BUILD)/trace_nvrm.o $(OPS_OBJS) $(DENSE_OBJS) | q4k-check
	$(LD) -static -nostdlib -z noexecstack -z muldefs -o $@ $(BUILD)/trace_nvrm.o $(OPS_OBJS) $(DENSE_OBJS)

test-trace: $(BUILD)/asm-llm-ops-trace
	sh tests/test_trace.sh

clean:
	rm -rf $(BUILD)
