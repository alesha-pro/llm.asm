# Target profile: NVIDIA Volta GV100 (SM70)
# Supported SKUs: Tesla V100-SXM2-16GB / 32GB, V100-PCIe-16GB / 32GB, Titan V.
# Mode: Linux Static ELF (zero libc, zero libcuda.so, NVIDIA 580.x NVRM/UVM).

TARGET_NAME       := nvidia-gv100
GPU_VENDOR        := nvidia
GPU_ISA           := sm70
GPU_DRIVER        := nvidia_gv100
BAREMETAL_DEFINES :=

# Volta GV100 Linux Static ELF core binaries (UEFI bare-metal excluded: GV100 lacks GSP-RM)
LINUX_BINS        := bin/asm-llm-gpu bin/asm-llm-server bin/llm-asm
SASS_VERIFY_DEPS  := bin/asm-llm-gpu
SASS_VERIFY_OBJS  := kernels/sm70/dense/build/kernels_sm70.o
