# Target profile: NVIDIA GB10 (SM121, AArch64 Linux host)
# Target SKUs: GB10 (PCI 10de:2e12), Linux AArch64 with the NVIDIA open kernel module.
# Status: opt-in native Linux AArch64 Qwen4 CLI reusing the SM120 SASS encoding; no
#         x86, UEFI or bare-metal build. Variables only: baremetal/Makefile includes it.
# Build with MAIN= and PLE= (see kernels/sm121/README.md); test with test-cpu.

TARGET_NAME       := nvidia-gb10
GPU_VENDOR        := nvidia
GPU_ISA           := sm121
GPU_KERNEL_DIR    := sm121
TARGET_BIN        := bin/nvidia-gb10
TARGET_ENGINE_MK  := kernels/sm121/engine.mk
