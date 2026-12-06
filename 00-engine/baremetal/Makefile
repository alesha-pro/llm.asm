SHELL := /bin/bash
export TMPDIR := $(CURDIR)/build

TARGET ?= nvidia-ga10x
include ../targets/$(TARGET).mk

DRV_DIR := drivers/$(GPU_DRIVER)
GPU := r610_rpc radix3 vbios_fwsec gmmu_v2
OBJECTS := $(addprefix build/,$(addsuffix .o,$(GPU)))
FIRMWARE ?= $(GSP_FIRMWARE)
MODEL ?= /mnt/ssd/models/qwen3-0.6b/asm-q8_0/qwen3-0.6b-q8_0-fp16s.asmbin
GGUF ?=
ISO_OUT ?= build/llm-asm-$(TARGET).iso
NVIDIA ?= build/open-gpu-kernel-modules-610.43.02

.PHONY: all qwen35-efi iso media boot verify clean

NET_DEPS := $(wildcard hal/*.inc drivers/net_e1000/*.inc net/*.inc)

ifeq ($(GPU_DRIVER),amd_polaris10)
# AMD Polaris: one EFI image with RLC/MEC microcode linked in, no ESP payloads.
AMD_FW_DIR ?= /lib/firmware/amdgpu
POLARIS_FW := $(addprefix build/polaris10_,$(addsuffix .bin,rlc mec ce pfp me sdma sdma1 smc smc_sk k_smc k2_smc))

all: build/BOOTX64.EFI

build/polaris10_%.bin: | build
	@src="$(AMD_FW_DIR)/polaris10_$*.bin"; \
	if [ -f "$$src" ]; then cp -f "$$src" $@; \
	elif [ -f "$$src.zst" ]; then zstd -q -d -f "$$src.zst" -o $@; \
	elif [ -f "$$src.xz" ]; then xz -d -c "$$src.xz" > $@; \
	else echo "missing $$src[.zst|.xz]: install linux-firmware or set AMD_FW_DIR"; exit 1; fi

# gfx803 kernel pack (llvm-mc with the AMDGPU target)
GFX803_SRC := ../kernels/gfx803/decode_base.s ../kernels/gfx803/decode_qwen35.s \
              ../kernels/gfx803/iq_grids.s ../kernels/gfx803/decode_qwen4.s
build/gfx803_kernels.bin build/gfx803_kernels.inc: $(GFX803_SRC) ../tools/build_gfx803.py | build
	python3 ../tools/build_gfx803.py $(GFX803_SRC) build/

build/gfx803_tests.bin: build/gfx803_kernels.inc ../tools/gfx803_testpack.py ../tools/iq_grids.py
	python3 ../tools/gfx803_testpack.py build/gfx803_kernels.inc $@

# what the EFI images link in: microcode and the gfx803 kernel / test packs
TARGET_BLOBS := $(POLARIS_FW) build/gfx803_kernels.bin build/gfx803_kernels.inc build/gfx803_tests.bin
TARGET_NASM := -w-reloc-abs-dword -w-reloc-abs-qword
QWEN35_DEPS := $(wildcard ../kernels/gfx803/host_*.asm) build/gfx803_kernels.bin build/gfx803_kernels.inc

# BOOTX64.EFI: the bring-up image (POST, DPM, test pack) without the engine
build/BOOTX64.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* drivers/nvidia_ga10x/*.asm tests/*.inc) $(NET_DEPS) $(TARGET_BLOBS) build/nasm.flags
	nasm -Wall -Werror $(TARGET_NASM) $(filter-out -DQWEN35_ENGINE,$(BAREMETAL_DEFINES)) $(NASMFLAGS) -f bin $< -o $@
else
TARGET_BLOBS := build/manifest.inc build/ga102_blobs.inc
TARGET_NASM :=
QWEN35_DEPS :=
all: build/BOOTX64.EFI build/libgpu.so
endif

build:
	mkdir -p $@

build/manifest.inc: tests/fixtures.py $(MODEL) $(FIRMWARE) | build
	python3 $< "$(MODEL)" "$(FIRMWARE)"

build/ga102_blobs.inc: tests/extract_ga102_blobs.py | build
	python3 $< "$(NVIDIA)" $@

OS_DEPS := $(wildcard os/*.inc)

.PHONY: build/nasm.flags.force
build/nasm.flags: build/nasm.flags.force | build
	@printf '%s\n' '$(TARGET) $(BAREMETAL_DEFINES) $(NASMFLAGS)' > $@.tmp
	@cmp -s $@ $@.tmp 2>/dev/null && rm -f $@.tmp || mv -f $@.tmp $@

ifneq ($(GPU_DRIVER),amd_polaris10)
build/BOOTX64.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* tests/*.inc) $(NET_DEPS) build/manifest.inc build/ga102_blobs.inc build/nasm.flags
	nasm -Wall -Werror $(NASMFLAGS) -f bin $< -o $@
endif

qwen35/build/qwen35_bm.bin: qwen35/bm_qwen35_main.asm qwen35/bm_qwen35.ld $(wildcard ../kernels/sm86/qwen35-moe/*.asm ../kernels/sm86/qwen35-moe/*.inc) $(QWEN35_DEPS) build/nasm.flags
	$(MAKE) -C qwen35 GPU_ISA=$(GPU_ISA)

build/BOOTX64_QWEN35.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* tests/*.inc) $(NET_DEPS) $(OS_DEPS) qwen35/build/qwen35_bm.bin $(TARGET_BLOBS) build/nasm.flags
	nasm -Wall -Werror $(TARGET_NASM) $(BAREMETAL_DEFINES) $(NASMFLAGS) -f bin $< -o $@

qwen35-efi: build/BOOTX64_QWEN35.EFI

iso: build/BOOTX64_QWEN35.EFI
	@if [ -z "$(GGUF)" ]; then echo "Usage: make iso GGUF=/path/to/model.gguf [PLE_GGUF=/path/to/ple.gguf] [TARGET=nvidia-ga10x] [ISO_OUT=out.iso]"; exit 1; fi
	bash qwen35/pack_iso.sh "$(GGUF)" "$(ISO_OUT)" build/BOOTX64_QWEN35.EFI build/GSP.DAT "$(PLE_GGUF)"

build/%.o: $(DRV_DIR)/%.asm $(DRV_DIR)/r610_structs.inc | build
	nasm -Wall -Werror -f elf64 $< -o $@

build/libgpu.so: $(OBJECTS)
	ld -shared -z noexecstack -o $@ $^

media: build/BOOTX64.EFI
	bash tests/media.sh

boot: media
	python3 tests/boot.py iso
	python3 tests/boot.py img
	python3 tests/boot.py img reboot
	python3 tests/boot.py img corrupt

build/native: tests/native.asm tests/shared.inc crc32.inc $(OBJECTS)
	nasm -Wall -Werror -f elf64 $< -o build/native.o
	ld -z noexecstack -o $@ build/native.o $(OBJECTS)

build/test_tiny_c: tests/native_tiny_c.asm os/tiny_c.inc os/tiny_c_state.inc | build
	nasm -Werror -f elf64 $< -o build/native_tiny_c.o
	ld -z noexecstack -o $@ build/native_tiny_c.o

build/native_http_sec: tests/native_http_sec.asm net/http_openai.inc net/net_data.inc net/tcp_layout.inc net/web_ui.inc state.inc os/tiny_c_state.inc build/nasm.flags | build
	nasm -Werror $(NASMFLAGS) -f elf64 $< -o build/native_http_sec.o
	ld -z noexecstack -o $@ build/native_http_sec.o

verify: build/libgpu.so build/native build/test_tiny_c build/native_http_sec
	build/native "$(FIRMWARE)"
	PYTHONDONTWRITEBYTECODE=1 python3 tests/verify.py "$(FIRMWARE)" "$(NVIDIA)"
	PYTHONDONTWRITEBYTECODE=1 python3 tests/test_tiny_c.py build/test_tiny_c
	PYTHONDONTWRITEBYTECODE=1 python3 tests/test_http_security.py build/native_http_sec

clean:
	rm -rf build
	$(MAKE) -C qwen35 clean
