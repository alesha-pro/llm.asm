# Target profile: AMD RDNA 3 (gfx1100)
# Target SKUs: RX 7900 XTX / XT / GRE (gfx1100, Navi 31), RX 7800 XT / 7700 XT
#              (gfx1101, Navi 32), RX 7600 and Steam Deck OLED (gfx1102, Navi 33).
# Mode: Linux Static ELF over raw amdkfd ioctls (zero libc, zero ROCr/libhsakmt).
# Status: LINUX STATIC VERIFIED on RX 7900 XTX (see kernels/gfx1100/README.md
#         for the measured GEMV bandwidth and tok/s, and the greedy-token parity
#         against gfx1032/tools/qwen3_ref.py). Every hand-encoded RDNA3 kernel
#         byte matches `llvm-mc -mcpu=gfx1100`.
#         BARE-METAL M1 PROBE ONLY: the UEFI image boots, finds the card, sizes
#         VRAM and pins its firmware, but has no compute path yet. It has never
#         run on real RDNA3 silicon - see the caveats below.
# Notes:
#   - The kernel pack is kernels/gfx1100/, which builds the dense Qwen3 engine
#     `asm-llm-rdna3` plus the bring-up tests. It shares its host sources with
#     kernels/gfx1032 (compiled with -DGFX1100) rather than copying them.
#   - `make verify-isa` runs the pack's llvm-mc check; there is no SASS here, so
#     verify-sass does not apply to this target.
#   - The pure-Python gfx1100 ISA codec lives in tools/rdna-toolchain and is
#     exercised by CI independently of TARGET.
#   - Bare-metal: baremetal/drivers/amd_rdna3/ is selected by -DGPU_TARGET_RDNA3
#     (see baremetal/gpu_profile.inc). It is an M1 probe only: probe, VRAM
#     sizing and a 2 MiB-aligned VRAM bump allocator are real; PSP/SMU load,
#     GPUVM, MEC/HQD, SDMA and AQL dispatch are documented failures, not stubs
#     that pretend to work. Only BAR0 registers whose offsets were derived from
#     the shipped gc_11_0_0 / gmc_v11_0 / smu_v13_0_0 headers are touched.
#   - The 9 gfx1100 firmware blobs are embedded in the image (2 155 812 bytes)
#     rather than loaded from media, so this target needs no MODEL and no
#     GSP_FIRMWARE and ships an empty FAT manifest. tests/extract_amd_rdna3_blobs.py
#     pins each blob by decompressed SHA-256 against linux-firmware.
#   - Verified on this host under QEMU 11.1.4 q35/KVM + OVMF with no AMD card:
#     the image boots, reports `no RDNA3 (1002:744c) found` and drops to m0>.
#     The positive path was only ever exercised by spoofing a non-GPU BAR0, so
#     the register values it prints are meaningless and no RDNA3-specific
#     behaviour is confirmed. Treat the probe as unverified on real silicon.
#   - Bring-up order (PSP/SMU -> GPUVM -> MEC/HQD -> SDMA -> AQL) is in
#     PORTING_GPU.md. See kernels/gfx1100/README.md for the Linux-static path.

TARGET_NAME       := amd-rdna3
GPU_VENDOR        := amd
GPU_ISA           := gfx1100
GPU_DRIVER        := amd_rdna3
GSP_FIRMWARE      ?=
# KERNEL_PACK marks this as a pack-with-its-own-Makefile target (iso/extra
# refuse, clean delegates to the pack). PACK_ENGINE is the engine the pack
# builds, copied into $(BIN) by the top-level Makefile.
KERNEL_PACK       := gfx1100
PACK_ENGINE       := asm-llm-rdna3
TARGET_BIN        := bin/amd-rdna3
TARGET_CLI_BUILD  := build/amd-rdna3

# The NVIDIA GPU engines and the legacy boot ISO use the SM86 pack and the
# R610 driver path. They are left out until they are ported.
UNPORTED_BINS     := asm-llm-gpu qwen35 multi-arch asm-llm-gpu-os

# Machine code for this target is checked with llvm-mc, not nvdisasm.
# Recursive (=) on purpose: KERNELS is only defined after this file is included.
ISA_VERIFY        = $(MAKE) -C $(KERNELS) verify-isa

# --- Bare-metal UEFI image -------------------------------------------------
# The driver package has no r610_rpc.asm, so the top-level Makefile cannot
# recognise it by that file; it opts in here instead.
HAS_BAREMETAL     := 1
BAREMETAL_DEFINES := -DGPU_TARGET_RDNA3

# gfx1100 firmware is embedded in the image, so there is no FAT payload
# manifest and neither MODEL nor GSP_FIRMWARE is needed to build this target.
GPU_MANIFEST_GEN  :=
GPU_BLOBS_GEN     := tests/extract_amd_rdna3_blobs.py
GPU_BLOBS_OUT     := build/gfx1100_blobs.inc
GPU_BLOBS_SRC     ?= /usr/lib/firmware/amdgpu
# The AMD extractor takes no bindata chip argument.
GPU_BLOBS_CHIP    :=
