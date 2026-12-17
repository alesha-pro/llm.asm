# Target profile: AMD RDNA 3 (gfx1100)
# Target SKUs: RX 7900 XTX / XT / GRE (gfx1100, Navi 31), RX 7800 XT / 7700 XT
#              (gfx1101, Navi 32), RX 7600 and Steam Deck OLED (gfx1102, Navi 33).
# Mode: Linux Static ELF over raw amdkfd ioctls (zero libc, zero ROCr/libhsakmt).
# Status: LINUX STATIC VERIFIED on RX 7900 XTX (see kernels/gfx1100/README.md
#         for the measured GEMV bandwidth and tok/s, and the greedy-token parity
#         against gfx1032/tools/qwen3_ref.py). Every hand-encoded RDNA3 kernel
#         byte matches `llvm-mc -mcpu=gfx1100`. No bare-metal image exists.
# Notes:
#   - The kernel pack is kernels/gfx1100/, which builds the dense Qwen3 engine
#     `asm-llm-rdna3` plus the bring-up tests. It shares its host sources with
#     kernels/gfx1032 (compiled with -DGFX1100) rather than copying them.
#   - `make verify-isa` runs the pack's llvm-mc check; there is no SASS here, so
#     verify-sass does not apply to this target.
#   - The pure-Python gfx1100 ISA codec lives in tools/rdna-toolchain and is
#     exercised by CI independently of TARGET.
#   - No bare-metal driver: baremetal/drivers/amd_rdna3/ does not exist, so
#     BOOTX64.EFI is not built (HAS_BAREMETAL finds no r610_rpc.asm). Bring-up
#     order (PSP/SMU -> GPUVM -> MEC/HQD -> SDMA -> AQL) is in PORTING_GPU.md.
#   - See kernels/gfx1100/README.md.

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
