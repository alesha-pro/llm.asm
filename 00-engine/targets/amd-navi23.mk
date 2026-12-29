# Target profile: AMD Navi 23 (Dimgrey Cavefish, RDNA2, gfx1032)
# Target SKUs: RX 6600/6600 XT/6600M (73FF), RX 6650 XT/6600S (73EF),
#   PRO W6600 (73E3), Radeon PRO Navi 23 (73E0, 73E1).
#   Hardware verified on 73FF (RX 6600) only.
# Status: BARE-METAL M1 BRING-UP (UEFI): read-only PCI/BAR/MMIO probe + IP_DISCOVERY parser.
#   Linux-static gfx1032 engine and RDNA2 kernels live in 00-engine/kernels/gfx1032/.
# Notes:
#   - M1 stays in UEFI Boot Services (zero GPU state mutation, zero ExitBootServices).
#   - M2+ firmware lives in linux-firmware: $(AMD_FW_DIR)/dimgrey_cavefish_*.bin[.zst|.xz]

TARGET_NAME       := amd-navi23
GPU_VENDOR        := amd
GPU_ISA           := gfx1032
GPU_DRIVER        := amd_navi23
GSP_FIRMWARE      ?=
AMD_FW_DIR        ?= /lib/firmware/amdgpu
BAREMETAL_DEFINES := -DGPU_TARGET_NAVI23
UNPORTED_BINS     := asm-llm-gpu qwen35 multi-arch asm-llm-server llm-asm asm-llm-gpu-os
