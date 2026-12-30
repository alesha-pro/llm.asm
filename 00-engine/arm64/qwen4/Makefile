# Static AArch64 Linux Qwen4 reference CLI.
# Default build: make MAIN=/path/main.gguf PLE=/path/ple.gguf -> build/qwen4
# Logits dump:   make DUMP_LOGITS=1 MAIN=... PLE=...        -> build/qwen4-logits
# GB10 build:    make GB10=1 MAIN=... PLE=...               -> build/qwen4-gb10
# GB10 logits:   make GB10=1 DUMP_LOGITS=1 MAIN=... PLE=... -> build/qwen4-gb10-logits

AS := as
LD := ld

.DEFAULT_GOAL := all

UPSTREAM_QWEN3 := ../../../01-qwen3-inference/arm64
UPSTREAM_SHARED := ../../../shared/arm64

MODULES := main graph mixer ple loader quant attention syscalls math
vpath %.S . $(UPSTREAM_QWEN3) $(UPSTREAM_SHARED)

BUILD := build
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
TARGET := $(BUILD)/qwen4-gb10$(GB10_SUFFIX)$(DUMP_SUFFIX)
EXTRA_ASFLAGS += --defsym GB10=1 $(if $(filter 1,$(RESIDENT)),--defsym GB_RESIDENT=1)
GB10_HEAD_BUILD := $(abspath $(BUILD))/gb10$(GB10_SUFFIX)-head
include gb10/Makefile.inc
GB10_EXTRA_OBJS := $(OBJDIR)/channel.o $(OBJDIR)/cache.o $(OBJDIR)/matvec.o $(OBJDIR)/experts.o $(GB10_HEAD_OBJ)
GB10_EXTRA_ASFLAGS := -I gb10
else
ifeq ($(DUMP_LOGITS),1)
OBJDIR := $(BUILD)/logits
TARGET := $(BUILD)/qwen4-logits
else
OBJDIR := $(BUILD)
TARGET := $(BUILD)/qwen4
endif
GB10_EXTRA_OBJS :=
GB10_EXTRA_ASFLAGS :=
endif

ASFLAGS := -march=armv8-a --fatal-warnings -I . -I $(BUILD) -I $(UPSTREAM_QWEN3) $(GB10_EXTRA_ASFLAGS) $(EXTRA_ASFLAGS)
LDFLAGS := -static -nostdlib -z noexecstack

OBJS := $(addprefix $(OBJDIR)/,$(addsuffix .o,$(MODULES)))

.PHONY: all debug clean FORCE
all: $(TARGET)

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

$(LAYOUT): layout.py $(BUILD)/layout.paths | $(BUILD)
	@tmp=$@.tmp.$$$$; \
	python3 layout.py "$(MAIN)" "$(PLE)" > "$$tmp" || { rc=$$?; rm -f "$$tmp"; exit $$rc; }; \
	mv -f "$$tmp" "$@"

$(OBJDIR)/%.o: %.S | $(BUILD_DIRS)
	$(AS) $(ASFLAGS) -o $@ $<

$(OBJDIR)/loader.o: $(LAYOUT)
$(OBJDIR)/quant.o: quant.inc

ifeq ($(GB10),1)
$(OBJDIR)/channel.o $(OBJDIR)/cache.o $(OBJDIR)/matvec.o $(OBJDIR)/experts.o: $(OBJDIR)/%.o: gb10/%.S | $(BUILD_DIRS)
	$(AS) $(ASFLAGS) -o $@ $<
$(OBJDIR)/mixer.o: $(wildcard gb10/mix.inc)
ifeq ($(RESIDENT),1)
$(OBJDIR)/matvec.o $(OBJDIR)/graph.o $(OBJDIR)/experts.o: gb10/batch.inc
$(LAYERS): $(LAYOUT) gb10/layers.py | $(BUILD)
	@tmp=$@.tmp.$$$$; \
	python3 -B layout.py "$(MAIN)" "$(PLE)" --layers > "$$tmp" || { rc=$$?; rm -f "$$tmp"; exit $$rc; }; \
	mv -f "$$tmp" "$@"
$(OBJDIR)/graph.o: $(LAYERS) gb10/layer.S
endif
endif

$(TARGET): $(OBJS) $(GB10_EXTRA_OBJS)
	$(LD) $(LDFLAGS) -o $@ $^

clean:
	rm -rf $(BUILD)
