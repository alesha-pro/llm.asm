# GB10 head.S build fragment (AArch64 GAS, static assembly).
# Include from a parent Makefile, or from 00-engine/kernels/sm121/ invoke:
#   make -f Makefile.inc gb10-head
#
# Produces:
#   $(GB10_HEAD_BUILD)/kernels.o          qwen35-moe SM120 + QWEN4_GSQ pack
#                                         (kernels_sm121.asm wrapper, no GSQ_MMQ/
#                                         GGML_COMMON)
#   $(GB10_HEAD_BUILD)/gb_head_kernel.inc 15 default packed kernel images
#                                         (32 with RESIDENT=1) + 33-slot ABI
#                                         table via readelf
#   $(GB10_HEAD_BUILD)/head.o             assembled gb_head()

GB10_HEAD_MAKEFILE := $(abspath $(lastword $(MAKEFILE_LIST)))
GB10_HEAD_DIR := $(patsubst %/,%,$(dir $(GB10_HEAD_MAKEFILE)))
GB10_ROOT := $(abspath $(GB10_HEAD_DIR)/../../..)

ifeq ($(origin ARM_BUILD),undefined)
include $(GB10_ROOT)/shared/arm64/linux.mk
endif

GB10_QWEN35_DIR ?= $(GB10_ROOT)/00-engine/kernels/sm86/qwen35-moe
GB10_HEAD_BUILD ?= $(GB10_HEAD_DIR)/build
GB10_HEAD_OBJ := $(GB10_HEAD_BUILD)/head.o
GB10_HEAD_INC := $(GB10_HEAD_BUILD)/gb_head_kernel.inc
GB10_HEAD_KERNELS := $(GB10_HEAD_BUILD)/kernels.o

GB10_PYTHON ?= python3
GB10_READELF ?= readelf
GB10_AS ?= $(CROSS_COMPILE)as
GB10_HEAD_ASFLAGS ?= --fatal-warnings -march=armv8-a
GB10_NASM ?= nasm
GB10_PACK_NASM := $(if $(findstring /,$(GB10_NASM)),$(abspath $(GB10_NASM)),$(GB10_NASM))
GB10_PACK_ASM := $(GB10_HEAD_DIR)/kernels_sm121.asm
GB10_PACK_SASS_DEFINES := -DSASS_SM120 -DQWEN4_GSQ
ifeq ($(RESIDENT),1)
GB10_PACK_SASS_DEFINES += -DGB_RESIDENT -DGB_MMVQ
GB10_COMBINE_INC := $(GB10_HEAD_DIR)/combine.inc
GB10_WIDE_INC := $(GB10_HEAD_DIR)/wide.inc
GB10_TILENORM_INC := $(GB10_HEAD_DIR)/tilenorm.inc
override GB10_HEAD_ASFLAGS += --defsym GB_RESIDENT=1
else
GB10_COMBINE_INC :=
GB10_WIDE_INC :=
GB10_TILENORM_INC :=
endif

ifneq (,$(findstring /,$(GB10_NASM)))
GB10_HEAD_NASM_DIR := $(dir $(abspath $(GB10_NASM)))
GB10_HEAD_PATH := $(GB10_HEAD_NASM_DIR):$$PATH
else
GB10_HEAD_PATH := $$PATH
endif

$(GB10_HEAD_BUILD):
	mkdir -p $@

.PHONY: gb10-head-force gb10-head gb10-pack
gb10-head-force:

gb10-head: $(GB10_HEAD_OBJ)

gb10-pack: $(GB10_HEAD_KERNELS)

$(GB10_HEAD_KERNELS): $(GB10_PACK_ASM) $(GB10_COMBINE_INC) $(GB10_WIDE_INC) $(GB10_TILENORM_INC) gb10-head-force | $(GB10_HEAD_BUILD)
	PATH="$(GB10_HEAD_PATH)" $(MAKE) -C "$(GB10_QWEN35_DIR)" \
		BUILD="$(abspath $(GB10_HEAD_BUILD))" \
		SASS_DEFINES="$(GB10_PACK_SASS_DEFINES)" GGML_COMMON= \
		"$(abspath $(GB10_HEAD_BUILD))/sass.flags" \
		"$(abspath $(GB10_HEAD_BUILD))/q8_imma.inc" \
		"$(abspath $(GB10_HEAD_BUILD))/decode_quant.inc" \
		"$(abspath $(GB10_HEAD_BUILD))/swiglu_q8.inc"
	cd "$(GB10_QWEN35_DIR)" && PATH="$(GB10_HEAD_PATH)" $(GB10_PACK_NASM) \
		-Werror -f elf64 $(GB10_PACK_SASS_DEFINES) \
		-I./ -I"$(GB10_HEAD_DIR)/" -I"$(abspath $(GB10_HEAD_BUILD))/" \
		-I"$(GB10_ROOT)/00-engine/runtime/http-server/" \
		-I"$(GB10_QWEN35_DIR)/../dense/" \
		-I"$(GB10_ROOT)/shared/" \
		-o "$(abspath $(GB10_HEAD_KERNELS))" "$(GB10_PACK_ASM)"

$(GB10_HEAD_INC): $(GB10_HEAD_KERNELS) $(GB10_HEAD_DIR)/extract_kernel.py | $(GB10_HEAD_BUILD)
	$(GB10_PYTHON) -B "$(GB10_HEAD_DIR)/extract_kernel.py" \
		--readelf "$(GB10_READELF)" \
		"$(GB10_HEAD_KERNELS)" "$(GB10_HEAD_INC)"

$(GB10_HEAD_OBJ): $(GB10_HEAD_DIR)/head.S $(GB10_HEAD_INC) $(GB10_HEAD_DIR)/Makefile.inc | $(GB10_HEAD_BUILD)
	$(GB10_AS) $(GB10_HEAD_ASFLAGS) \
		-I"$(GB10_HEAD_BUILD)" -o "$@" "$(GB10_HEAD_DIR)/head.S"
