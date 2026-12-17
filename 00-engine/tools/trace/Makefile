# Launch traces of the SM86 engines, without a GPU.
#
# Each engine is linked against trace_nvrm.asm (build/asm-llm-gpu-trace and
# build/qwen35-trace in the engines' directories, nasm + ld only) and run on
# a synthetic GGUF: a real model's header with zero tensor data, written by
# synth_gguf.py. It records every allocation, copy, submit and launch to
# trace.bin; cmp.py compares two traces launch by launch.
#
#   make test                        record twice, check the traces agree (CI)
#   make record TAG=before           record every engine and prompt into build/before/
#   make compare A=before B=after    compare two recordings
#   make list TAG=before             list each recorded launch stream
#
# Before and after a change: `make record TAG=before`, change the engine,
# `make record TAG=after`, `make compare A=before B=after`. build/ is not
# tracked, so the first recording survives a git checkout.

DENSE  := ../../kernels/sm86/dense
QWEN35 := ../../kernels/sm86/qwen35-moe
BUILD  := build
GEN    := 8
SHORT  := Explain x86 assembly language in one sentence.
# 14 times SHORT, about 650 tokens with the synthetic byte-level vocabulary:
# two prompt chunks of up to 512 tokens
LONG   := $(foreach i,1 2 3 4 5 6 7 8 9 10 11 12 13 14,$(SHORT))

ENGINES := dense qwen35
PROMPTS := short long
dense_bin    := $(DENSE)/build/asm-llm-gpu-trace
dense_model  := qwen3-4b
dense_args   := --gpu 0 --kv-fp16 --raw --tokens -n $(GEN)
qwen35_bin   := $(QWEN35)/build/qwen35-trace
qwen35_model := qwen35-0.8b
qwen35_args  := --gpu 0 --raw -n $(GEN)

.PHONY: all bins record compare list test clean FORCE

all: bins

bins:
	$(MAKE) -C $(DENSE) build/asm-llm-gpu-trace
	$(MAKE) -C $(QWEN35) build/qwen35-trace

$(BUILD):
	mkdir -p $@

$(BUILD)/%.gguf: synth_gguf.py | $(BUILD)
	python3 -B synth_gguf.py $* $@

# record TAG=name: each engine on each prompt, into build/TAG/ENGINE-PROMPT/
record: bins $(foreach e,$(ENGINES),$(BUILD)/$($(e)_model).gguf)
	@test -n "$(TAG)" || { echo "record: set TAG" >&2; exit 2; }
	@set -e; for e in $(ENGINES); do \
		for p in $(PROMPTS); do \
			d=$(BUILD)/$(TAG)/$$e-$$p; rm -rf $$d; mkdir -p $$d; \
			case $$e in dense) bin=$(dense_bin); model=$(dense_model); args="$(dense_args)";; \
			            qwen35) bin=$(qwen35_bin); model=$(qwen35_model); args="$(qwen35_args)";; esac; \
			case $$p in short) prompt="$(SHORT)";; long) prompt="$(LONG)";; esac; \
			cp $$bin $$d/engine; \
			(cd $$d && ./engine -m ../../$$model.gguf $$args -p "$$prompt" > out.txt 2>&1) || \
				{ cat $$d/out.txt; echo "record: $$e $$p failed" >&2; exit 1; }; \
			printf '%-14s ' $$e-$$p; python3 -B cmp.py --list $$d/engine $$d/trace.bin | tail -n 1; \
		done; \
	done

# compare A=tag B=tag
compare:
	@test -n "$(A)" -a -n "$(B)" || { echo "compare: set A and B" >&2; exit 2; }
	@rc=0; for e in $(ENGINES); do for p in $(PROMPTS); do \
		echo "== $$e-$$p"; \
		python3 -B cmp.py $(BUILD)/$(A)/$$e-$$p/engine $(BUILD)/$(A)/$$e-$$p/trace.bin \
			$(BUILD)/$(B)/$$e-$$p/engine $(BUILD)/$(B)/$$e-$$p/trace.bin || rc=1; \
	done; done; exit $$rc

list:
	@test -n "$(TAG)" || { echo "list: set TAG" >&2; exit 2; }
	@for e in $(ENGINES); do for p in $(PROMPTS); do \
		echo "== $$e-$$p"; python3 -B cmp.py --list $(BUILD)/$(TAG)/$$e-$$p/engine $(BUILD)/$(TAG)/$$e-$$p/trace.bin; \
	done; done

# The same build twice: the same launch stream, byte for byte.
test:
	$(MAKE) record TAG=run1
	$(MAKE) record TAG=run2
	$(MAKE) compare A=run1 B=run2
	@set -e; for e in $(ENGINES); do for p in $(PROMPTS); do \
		cmp $(BUILD)/run1/$$e-$$p/trace.bin $(BUILD)/run2/$$e-$$p/trace.bin; \
	done; done; echo "traces identical"

clean:
	rm -rf $(BUILD)
