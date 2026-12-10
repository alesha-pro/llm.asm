# Target profile: NVIDIA Blackwell GB20x (SM120)
# Target SKUs: RTX 5090 (2B85)
# Status: LINUX-STATIC bring-up on RTX 5090 (bin/asm-llm-gpu only); bare-metal UEFI driver HELP WANTED.
#   Bare-metal GSP boot (FSP COT -> GSP-FMC -> GSP-RM): the BM-B UEFI app in
#   drivers/nvidia_gb20x, one image per step: make bmb BMB_STEP=<2|3|4|6|7>.
#   Inputs: make bmb-media. 610.43.02 gsp_ga10x.bin carries .fwsignature_gb20x;
#   GB202 FMC and GspRmBoot come from open-gpu-kernel-modules 610.43.02 bindata
#   (tests/bmb_blobs.py).
# Notes:
#   - Compute class BLACKWELL_COMPUTE_B (0xCEC0) takes QMD v05_00; nvrm.asm converts each v03 QMD.
#   - The SM86 kernel pack is re-encoded for SM120 at build time by -DSASS_SM120 (sass_sm86.inc).
#   - See 00-engine/PORTING_SM120.md.

TARGET_NAME       := nvidia-gb20x
GPU_VENDOR        := nvidia
GPU_ISA           := sm120
GPU_KERNEL_DIR    := sm86
SASS_ARCH         := SM120
SASS_DEFINES      := -DSASS_SM120
GPU_DRIVER        := nvidia_gb20x
GSP_FIRMWARE      ?= /lib/firmware/nvidia/610.43.02/gsp_ga10x.bin
BAREMETAL_DEFINES := -DQWEN35_ENGINE -DGPU_TARGET_GB20X
# Built only for SM86/SM89 and refused by gpu_init on GB20x; left out of LINUX_BINS.
UNPORTED_BINS     := qwen35 multi-arch
