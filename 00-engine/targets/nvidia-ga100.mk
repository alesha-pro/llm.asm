# Target profile: NVIDIA Ampere GA100 (SM80) - Linux-static 00-engine (qwen35-moe, dense, multi-arch)
# Target SKUs: A100 PCIe/SXM (20B0, 20B2, 20B5, 20F1), CMP 170HX (2082)
# Status: Linux-static qwen35-moe, dense, multi-arch, and http-server verified on A100 80GB PCIe and CMP 170HX
# See 00-engine/PORTING_GA100.md for build, verify, and benchmark details.

TARGET_NAME       := nvidia-ga100
GPU_VENDOR        := nvidia
GPU_ISA           := sm80
GPU_KERNEL_DIR    := sm86
SASS_ARCH         := SM80
KERNEL_ARCH       := sm80
GPU_DRIVER        := nvidia_ga100
GSP_FIRMWARE      ?= /lib/firmware/nvidia/580.178.04/gsp_ga10x.bin
BAREMETAL_DEFINES := -DQWEN35_ENGINE -DGPU_TARGET_GA100
