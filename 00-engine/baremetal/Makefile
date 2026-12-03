SHELL := /bin/bash
export TMPDIR := $(CURDIR)/build

TARGET ?= nvidia-ga10x
include ../targets/$(TARGET).mk

# Ada (AD10x) shares the Ampere driver sources; only its PCI table lives in drivers/nvidia_ad10x.
GPU_DRIVER_SRC ?= $(GPU_DRIVER)
GSP_CHIP ?= GA102
TARGET_DEFINES := $(filter -DGPU_TARGET_%,$(BAREMETAL_DEFINES))
DRV_DIR := drivers/$(GPU_DRIVER_SRC)
GPU := r610_rpc radix3 vbios_fwsec gmmu_v2
OBJECTS := $(addprefix build/,$(addsuffix .o,$(GPU)))
FIRMWARE ?= $(GSP_FIRMWARE)
MODEL ?= /mnt/ssd/models/qwen3-0.6b/asm-q8_0/qwen3-0.6b-q8_0-fp16s.asmbin
GGUF ?=
ISO_OUT ?= build/llm-asm-$(TARGET).iso
NVIDIA ?= build/open-gpu-kernel-modules-610.43.02

.PHONY: all qwen35-efi iso media boot verify clean

all: build/BOOTX64.EFI build/libgpu.so

build:
	mkdir -p $@

build/manifest.inc: tests/fixtures.py $(MODEL) $(FIRMWARE) | build
	python3 $< "$(MODEL)" "$(FIRMWARE)"

# Stamp so that switching TARGET (GA102 <-> AD102 bindata) regenerates the blobs and the EFI.
build/.gsp-chip-$(GSP_CHIP): | build
	rm -f build/.gsp-chip-*
	touch $@

build/ga102_blobs.inc: tests/extract_ga102_blobs.py build/.gsp-chip-$(GSP_CHIP) | build
	python3 $< "$(NVIDIA)" $@ $(GSP_CHIP)

NET_DEPS := $(wildcard hal/*.inc drivers/net_e1000/*.inc net/*.inc)

build/BOOTX64.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* drivers/$(GPU_DRIVER)/* tests/*.inc) $(NET_DEPS) build/manifest.inc build/ga102_blobs.inc
	nasm -Wall -Werror $(TARGET_DEFINES) $(NASMFLAGS) -f bin $< -o $@

qwen35/build/qwen35_bm.bin: qwen35/bm_qwen35_main.asm qwen35/bm_qwen35.ld
	$(MAKE) -C qwen35 GPU_ISA=$(or $(GPU_KERNEL_DIR),$(GPU_ISA))

build/BOOTX64_QWEN35.EFI: loader.asm $(wildcard *.inc ui/*.inc $(DRV_DIR)/* drivers/$(GPU_DRIVER)/* tests/*.inc) $(NET_DEPS) qwen35/build/qwen35_bm.bin build/manifest.inc build/ga102_blobs.inc
	nasm -Wall -Werror $(BAREMETAL_DEFINES) $(NASMFLAGS) -f bin $< -o $@

qwen35-efi: build/BOOTX64_QWEN35.EFI

iso: build/BOOTX64_QWEN35.EFI
	@if [ -z "$(GGUF)" ]; then echo "Usage: make iso GGUF=/path/to/model.gguf [TARGET=nvidia-ga10x] [ISO_OUT=out.iso]"; exit 1; fi
	bash qwen35/pack_iso.sh "$(GGUF)" "$(ISO_OUT)" build/BOOTX64_QWEN35.EFI build/GSP.DAT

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

build/native: tests/native.asm tests/shared.inc $(OBJECTS)
	nasm -Wall -Werror -f elf64 $< -o build/native.o
	ld -z noexecstack -o $@ build/native.o $(OBJECTS)

verify: build/libgpu.so build/native
	build/native "$(FIRMWARE)"
	PYTHONDONTWRITEBYTECODE=1 python3 tests/verify.py "$(FIRMWARE)" "$(NVIDIA)"

clean:
	rm -rf build
	$(MAKE) -C qwen35 clean
