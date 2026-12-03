DENSE := ../dense
MOE := ../qwen35-moe
SHARED := ../../../../shared
vpath %.asm ./base_kernels:$(DENSE):$(SHARED)
ARCH ?= sm86
BUILD := build$(if $(filter-out sm86,$(ARCH)),-$(ARCH),)
ifeq ($(ARCH),sm80)
ARCH_ASMFLAGS := -DGPU_TARGET_GA100 -DSM80_ZERO_I2F
else
ARCH_ASMFLAGS :=
endif
ASM := nasm $(ARCH_ASMFLAGS) $(ASMFLAGS) -Werror -f elf64 -I./ -I./base_kernels/ -I../../../runtime/http-server/ -I$(DENSE)/ -I$(SHARED)/ -I$(MOE)/
OBJS := $(addprefix $(BUILD)/,main.o gpu_model.o gguf_loader.o tokenizer_gguf.o nvrm.o kernels_sm86.o kernels_moe.o syscalls.o tokenizer.o pretok.o math.o)
.PHONY: all clean audit
all: $(BUILD)/multi-arch
$(BUILD):
	mkdir -p $@
$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc
	@mkdir -p $(dir $@)
	nasm -Werror -f elf64 -I$(SHARED)/ -MD $(@:.o=.d) -o $@ $<
$(BUILD)/%.o: %.asm
	@mkdir -p $(dir $@)
	$(ASM) -MD $(@:.o=.d) -o $@ $<
$(BUILD)/multi-arch: $(OBJS)
	ld -static -nostdlib -s -z noexecstack -o $@ $^
audit: all
	python3 audit.py
clean:
	rm -rf build build-*
-include $(OBJS:.o=.d)
