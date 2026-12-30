# Static AArch64 Linux Qwen4 reference CLI.
# Default build: make MAIN=/path/main.gguf PLE=/path/ple.gguf -> build/qwen4
# Logits dump:   make DUMP_LOGITS=1 MAIN=... PLE=...        -> build/qwen4-logits
# GB10 build:    make GB10=1 MAIN=... PLE=...               -> build/qwen4-gb10
# GB10 logits:   make GB10=1 DUMP_LOGITS=1 MAIN=... PLE=... -> build/qwen4-gb10-logits
# Resident GB10: make GB10=1 RESIDENT=1 ...                 -> build/qwen4-gb10-resident
# IQ guard test: make GB10=1 RESIDENT=1 check-iq (no model)

S_DIR := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
QDIR := $(S_DIR)/qwen4
UPSTREAM_QWEN3 := $(abspath $(S_DIR)/../../../01-qwen3-inference/arm64)
UPSTREAM_SHARED := $(abspath $(S_DIR)/../../../shared/arm64)
include $(UPSTREAM_SHARED)/linux.mk

AS := $(CROSS_COMPILE)as
LD := $(CROSS_COMPILE)ld

.DEFAULT_GOAL := all

MODULES := main graph mixer ple loader quant attention syscalls math
vpath %.S $(QDIR) $(UPSTREAM_QWEN3) $(UPSTREAM_SHARED)

BUILD := build
BUILD_ABS := $(abspath $(BUILD))
LAYOUT := $(BUILD)/layout.inc
LAYERS := $(BUILD)/layers.inc

ifeq ($(DUMP_LOGITS),1)
DUMP_SUFFIX := -logits
EXTRA_ASFLAGS := --defsym DUMP_LOGITS=1
else
DUMP_SUFFIX :=
EXTRA_ASFLAGS :=
endif

ifeq ($(GB10),1)
GB10_SUFFIX := $(if $(filter 1,$(RESIDENT)),-resident)
OBJDIR := $(BUILD)/gb10$(GB10_SUFFIX)$(if $(filter 1,$(DUMP_LOGITS)),/logits)
QWEN4_TARGET := $(BUILD)/qwen4-gb10$(GB10_SUFFIX)$(DUMP_SUFFIX)
EXTRA_ASFLAGS += --defsym GB10=1 $(if $(filter 1,$(RESIDENT)),--defsym GB_RESIDENT=1)
GB10_HEAD_BUILD := $(abspath $(BUILD))/gb10$(GB10_SUFFIX)-head
include $(S_DIR)/Makefile.inc
GB10_EXTRA_OBJS := $(OBJDIR)/channel.o $(OBJDIR)/cache.o $(OBJDIR)/matvec.o $(OBJDIR)/experts.o $(GB10_HEAD_OBJ)
else
ifeq ($(DUMP_LOGITS),1)
OBJDIR := $(BUILD)/logits
QWEN4_TARGET := $(BUILD)/qwen4-logits
else
OBJDIR := $(BUILD)
QWEN4_TARGET := $(BUILD)/qwen4
endif
GB10_EXTRA_OBJS :=
endif

ASFLAGS := -march=armv8-a --fatal-warnings -I $(S_DIR) -I $(QDIR) -I $(BUILD_ABS) -I $(UPSTREAM_QWEN3) -I $(UPSTREAM_SHARED) $(EXTRA_ASFLAGS)
LDFLAGS := -static -nostdlib -z noexecstack

OBJS := $(addprefix $(OBJDIR)/,$(addsuffix .o,$(MODULES)))

.PHONY: all debug clean FORCE check-iq
all: $(QWEN4_TARGET)

debug:
	$(MAKE) DUMP_LOGITS=1 all

$(BUILD):
	mkdir -p $@

ifneq ($(OBJDIR),$(BUILD))
$(OBJDIR): | $(BUILD)
	mkdir -p $@
endif

BUILD_DIRS := $(BUILD)
ifneq ($(OBJDIR),$(BUILD))
BUILD_DIRS += $(OBJDIR)
endif

FORCE:

$(BUILD)/layout.paths: FORCE | $(BUILD)
	@test -n "$(MAIN)" && test -n "$(PLE)" || { echo "error: set MAIN and PLE to the GGUF paths" >&2; exit 1; }
	@printf '%s\n%s\n' "$(MAIN)" "$(PLE)" | cmp -s - $@ || printf '%s\n%s\n' "$(MAIN)" "$(PLE)" > $@

$(LAYOUT): $(QDIR)/layout.py $(BUILD)/layout.paths | $(BUILD)
	@tmp=$@.tmp.$$$$; \
	python3 -B "$(QDIR)/layout.py" "$(MAIN)" "$(PLE)" > "$$tmp" || { rc=$$?; rm -f "$$tmp"; exit $$rc; }; \
	mv -f "$$tmp" "$@"

$(OBJDIR)/%.o: %.S | $(BUILD_DIRS)
	$(AS) $(ASFLAGS) -o $@ $<

$(OBJDIR)/loader.o: $(LAYOUT)
$(OBJDIR)/quant.o: $(UPSTREAM_SHARED)/quant.inc

ifeq ($(GB10),1)
$(OBJDIR)/channel.o: $(S_DIR)/channel.S | $(BUILD_DIRS)
	$(AS) $(ASFLAGS) -o $@ $<
$(OBJDIR)/cache.o $(OBJDIR)/matvec.o $(OBJDIR)/experts.o: $(OBJDIR)/%.o: $(QDIR)/%.S | $(BUILD_DIRS)
	$(AS) $(ASFLAGS) -o $@ $<
$(OBJDIR)/mixer.o: $(wildcard $(QDIR)/mix.inc)
ifeq ($(RESIDENT),1)
$(OBJDIR)/matvec.o $(OBJDIR)/graph.o $(OBJDIR)/experts.o: $(QDIR)/batch.inc
$(LAYERS): $(LAYOUT) $(QDIR)/layers.py | $(BUILD)
	@tmp=$@.tmp.$$$$; \
	python3 -B "$(QDIR)/layout.py" "$(MAIN)" "$(PLE)" --layers > "$$tmp" || { rc=$$?; rm -f "$$tmp"; exit $$rc; }; \
	mv -f "$$tmp" "$@"
$(OBJDIR)/graph.o: $(LAYERS) $(QDIR)/layer.S
endif
endif

ifeq ($(GB10)$(RESIDENT),11)
check-iq: gb10-head
	python3 -B "$(S_DIR)/tests/test_iq_launch.py" --cross-compile "$(CROSS_COMPILE)" --runner "$(RUNNER)" "$(GB10_HEAD_OBJ)"
else
check-iq:
	@echo "error: check-iq requires GB10=1 RESIDENT=1 (got GB10=$(GB10) RESIDENT=$(RESIDENT))" >&2; exit 1
endif

$(QWEN4_TARGET): $(OBJS) $(GB10_EXTRA_OBJS)
	$(LD) $(LDFLAGS) -o $@ $^

clean:
	rm -rf build
