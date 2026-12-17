# Target profile: AMD RDNA 3 (gfx1100)
# Target SKUs: RX 7900 XTX / XT / GRE (gfx1100, Navi 31), RX 7800 XT / 7700 XT
#              (gfx1101, Navi 32), RX 7600 and Steam Deck OLED (gfx1102, Navi 33).
# Mode: Linux Static ELF over raw amdkfd ioctls (zero libc, zero ROCr/libhsakmt).
# Status: LINUX STATIC VERIFIED on RX 7900 XTX (see kernels/gfx1100/README.md
#         for the measured GEMV bandwidth and tok/s, and the greedy-token parity
#         against gfx1032/tools/qwen3_ref.py). Every hand-encoded RDNA3 kernel
#         byte matches `llvm-mc -mcpu=gfx1100`.
#         BARE-METAL COMPUTE PATH WRITTEN BUT NEVER RUN ON SILICON: the UEFI
#         image boots, finds the card, sizes VRAM, pins its firmware, programs
#         the VMID 0 aperture, loads a compute HQD queue and dispatches an AQL
#         smoke kernel. None of that has ever executed on real RDNA3 hardware -
#         see the caveats below.
# Notes:
#   - The kernel pack is kernels/gfx1100/, which builds the dense Qwen3 engine
#     `asm-llm-rdna3` plus the bring-up tests. It shares its host sources with
#     kernels/gfx1032 (compiled with -DGFX1100) rather than copying them.
#   - `make verify-isa` runs the pack's llvm-mc check; there is no SASS here, so
#     verify-sass does not apply to this target.
#   - The pure-Python gfx1100 ISA codec lives in tools/rdna-toolchain and is
#     exercised by CI independently of TARGET.
#   - Bare-metal: baremetal/drivers/amd_rdna3/ is selected by -DGPU_TARGET_RDNA3
#     (see baremetal/gpu_profile.inc). Implemented: probe, VRAM sizing and a
#     2 MiB-aligned VRAM bump allocator that hands out GPU VAs
#     (rd_vram_start + offset, the amdgpu_bo_gpu_offset_no_check contract), the
#     VMID 0 gfxhub+mmhub system aperture (rdna3_gmc.inc), an MEC HQD compute
#     queue built from a v11_compute_mqd image exactly as hqd_load_v11 writes it
#     plus the NBIO doorbell aperture and CP_MEC_DOORBELL_RANGE window
#     (rdna3_queue.inc), and a 64-byte AQL dispatch of a smoke kernel whose
#     descriptor and machine code come from the kernel pack's rdna3.inc rather
#     than a second copy in the driver (rdna3_smoke.inc). Not implemented: PSP /
#     SMU / ME-MEC-RLC microcode load and SDMA - both return the documented
#     failure value rather than touching an unverified register. The copy path
#     is CPU-side over the BAR0 aperture with an HDP flush. Only registers whose
#     offsets were derived from the shipped gc_11_0_0 / gmc_v11_0 / mmhub_v5_0 /
#     nbio_7_7_0 / smu_v13_0_0 headers are touched; a BAR0 byte offset is
#     (ip_base[BASE_IDX] + reg_index) * 4, per SOC15_REG_OFFSET in soc15_common.h.
#   - The 9 gfx1100 firmware blobs are embedded in the image (2 155 812 bytes)
#     rather than loaded from media, so this target needs no MODEL and no
#     GSP_FIRMWARE and ships an empty FAT manifest. tests/extract_amd_rdna3_blobs.py
#     pins each blob by decompressed SHA-256 against linux-firmware.
#   - Verified on this host under QEMU 11.1.4 q35/KVM + OVMF with no AMD card:
#     the image boots, reports `GPU: no AMD RDNA3 device in pci_ids.inc found`
#     and drops to m0>, so the negative path is confirmed. The positive path (aperture, HQD,
#     doorbell, dispatch) has never executed anywhere: it needs an RDNA3 card,
#     and this host has none. Treat every RDNA3-specific behaviour as unverified
#     until it is seen on silicon.
#   - Bring-up order for this driver is probe -> VMID 0 aperture -> MEC/HQD ->
#     AQL, with PSP/SMU microcode load and SDMA still outstanding. Note that
#     mainline routes gfx11 user queues through MES (mes_v11_0 add_hw_queue);
#     this driver programs the HQD directly instead, which is the open question
#     for the first real-silicon run. See PORTING_GPU.md and
#     kernels/gfx1100/README.md for the Linux-static path.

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
# The bare-metal smoke kernel is checked the same way as the pack's kernels:
# its driver package shares the descriptor macros with the pack, so a wrong
# descriptor layout has to fail here rather than on the first silicon run.
ISA_VERIFY        = $(MAKE) -C $(KERNELS) verify-isa && \
                    baremetal/tests/rdna3_smoke_isa.sh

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
# drivers/amd_rdna3/driver.inc %includes this pack file to emit the smoke
# kernel's descriptor and machine code, so the EFI images have to depend on it:
# an edit to AMD_KD or a shared instruction macro has to rebuild the image, not
# only change what verify-isa assembles. Recursive on purpose, for the same
# reason as ISA_VERIFY above.
GPU_INCLUDE_DEPS  = ../kernels/$(GPU_ISA)/rdna3.inc
