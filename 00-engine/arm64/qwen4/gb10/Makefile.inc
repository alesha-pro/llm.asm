# GB10 head.S build fragment (AArch64 GAS, static assembly).
# Include from a parent Makefile, or from qwen4/ invoke:
#   make -f gb10/Makefile.inc gb10-head
#
# Produces:
#   $(GB10_HEAD_BUILD)/kernels.o          qwen35-moe kernels.o, -DSASS_SM120,
#                                         no GGML_COMMON (no QWEN4_GSQ)
#   $(GB10_HEAD_BUILD)/gb_head_kernel.inc exact k_gemv_q6k_1w bytes via readelf
#   $(GB10_HEAD_BUILD)/head.o             assembled gb_head()

GB10_HEAD_MAKEFILE := $(abspath $(lastword $(MAKEFILE_LIST)))
GB10_HEAD_DIR := $(patsubst %/,%,$(dir $(GB10_HEAD_MAKEFILE)))
GB10_ROOT := $(abspath $(GB10_HEAD_DIR)/../../../..)

GB10_QWEN35_DIR ?= $(GB10_ROOT)/00-engine/kernels/sm86/qwen35-moe
GB10_HEAD_BUILD ?= $(GB10_HEAD_DIR)/build
GB10_HEAD_OBJ := $(GB10_HEAD_BUILD)/head.o
GB10_HEAD_INC := $(GB10_HEAD_BUILD)/gb_head_kernel.inc
GB10_HEAD_KERNELS := $(GB10_HEAD_BUILD)/kernels.o

GB10_PYTHON ?= python3
GB10_READELF ?= readelf
GB10_AS ?= as
GB10_HEAD_ASFLAGS ?= --fatal-warnings -march=armv8-a
GB10_NASM ?= nasm

ifneq (,$(findstring /,$(GB10_NASM)))
GB10_HEAD_NASM_DIR := $(dir $(abspath $(GB10_NASM)))
GB10_HEAD_PATH := $(GB10_HEAD_NASM_DIR):$$PATH
else
GB10_HEAD_PATH := $$PATH
endif

$(GB10_HEAD_BUILD):
	mkdir -p $@

.PHONY: gb10-head-force gb10-head
gb10-head-force:

gb10-head: $(GB10_HEAD_OBJ)

$(GB10_HEAD_KERNELS): gb10-head-force | $(GB10_HEAD_BUILD)
	PATH="$(GB10_HEAD_PATH)" $(MAKE) -C "$(GB10_QWEN35_DIR)" \
		BUILD="$(abspath $(GB10_HEAD_BUILD))" \
		SASS_DEFINES=-DSASS_SM120 GGML_COMMON= \
		"$(abspath $(GB10_HEAD_BUILD))/kernels.o"

$(GB10_HEAD_INC): $(GB10_HEAD_KERNELS) $(GB10_HEAD_DIR)/extract_kernel.py | $(GB10_HEAD_BUILD)
	$(GB10_PYTHON) -B "$(GB10_HEAD_DIR)/extract_kernel.py" \
		--readelf "$(GB10_READELF)" \
		"$(GB10_HEAD_KERNELS)" "$(GB10_HEAD_INC)"

$(GB10_HEAD_OBJ): $(GB10_HEAD_DIR)/head.S $(GB10_HEAD_INC) $(GB10_HEAD_DIR)/Makefile.inc | $(GB10_HEAD_BUILD)
	$(GB10_AS) $(GB10_HEAD_ASFLAGS) \
		-I"$(GB10_HEAD_BUILD)" -o "$@" "$(GB10_HEAD_DIR)/head.S"
