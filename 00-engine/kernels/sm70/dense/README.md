# Volta `SM70` (`GV100` / Tesla V100) Pure-NASM Single & Dual-GPU NVLink Engine

Pure Linux x86-64 NASM + hand-assembled NVIDIA Volta `SM70` SASS LLM inference engine for **Tesla V100 (SXM2 / PCIe) and Titan V** — built with **only `nasm` and `ld`** (zero C/C++, zero `libc`, zero `libcuda.so`, zero `cuBLAS`, zero `NCCL`, zero `nvcc`/`ptxas` at runtime).

## Key Capabilities Beyond `SM86`

- **Volta `GV100` (`SM70`) Direct NVRM/UVM Driver (`nvrm.asm`, `nvrm_consts.inc`):**
  - Talks directly to `/dev/nvidiactl`, `/dev/nvidia<N>`, and `/dev/nvidia-uvm` on proprietary NVIDIA `580.x` drivers (`368`-byte `NV_CHANNEL_ALLOC_PARAMS`).
  - Uses Volta hardware classes: `VOLTA_USERMODE_A (0xC361)`, `VOLTA_CHANNEL_GPFIFO_A (0xC36F)`, `VOLTA_COMPUTE_A (0xC3C0)`, `VOLTA_DMA_COPY_A (0xC3B5)`, and hardware-chained `QMDv02_02` (`DEPENDENT_QMD`) launch graphs.
  - Supports single-GPU (`--gpu N`) and explicit dual-GPU pair (`--gpu A,B`) selection with strict validation (rejecting duplicate GPU indices, out-of-range ordinals, conflicting single/dual flags, and unsupported `--pp`/`--tp` counts) plus cached sysmem staging (`GPU_ALLOC_CACHED`).
  - Explicitly validates bidirectional peer-to-peer HBM2 mapping (`UVM_MAP_EXTERNAL_ALLOCATION` with both GPU UUIDs on each rank plus bidirectional P2P Copy Engine sentinel roundtrip) before enabling peer mode — never treating `NV_ERR_INVALID_DEVICE` (`0x26`) as proof of peer access.
  - Propagates GPU wait timeouts (`-1`) through initialization, DMA uploads, single- and dual-GPU batched/serial prefill, decode (never advancing KV state or calling `dg_pick_winner` on timeout), and the `--serve-abi` protocol (`ABI_ERROR` + KV prefix cache invalidation).
- **Dual-V100 NVLink 2.0 Multi-GPU Engine (`gpu_dual.asm`, `kernels_nvlink_sm70.asm`):**
  - Zero-CUDA, zero-NCCL peer-to-peer HBM2 unified virtual addressing via `UVM_MAP_EXTERNAL_ALLOCATION` across both GPUs.
  - **`--pp 2` (Pipeline Parallelism):** Splits transformer layers across both GPUs (`32 GiB` combined HBM2 on 2× V100-16GB) with GPU-side NVLink activation transfer and zero host round-trips per layer.
  - **`--tp 2` (Tensor Parallelism):** Shards attention heads and MLP projections across both GPUs with a 1-CTA, 1024-thread **fused NVLink AllReduce + RMSNorm + Q8_1 quantization** kernel (`k_nvlink_allreduce_rmsnorm_q8_1`) using Volta system-scope release/acquire (`MEMBAR.ALL.SYS; ERRBAR; STG.E.STRONG.SYS` / `LDG.E.STRONG.SYS; CCTL.IVALL`) and Volta ITS `WARPSYNC 0xffffffff`.
- **58 Real Hand-Assembled Volta `SM70` SASS Kernels (`52` single-GPU + `6` NVLink, `14,544` real-kernel slots; `14,688` total slots including `9` `EXIT`-only SM86-compat stubs and `2` symbol aliases — `0` errors vs `nvdisasm -b SM70`):**
  - **Decode:** `Q8_0`, `Q4_K`, and `Q6_K` `IDP.4A.S8.S8` (`dp4a`) MatVecs with Volta evict-first streaming hints (`LDG.E.*.EF.SYS`), split-K `4w` dispatch, compacted 64-register SwiGLU (`+33%` SM70 occupancy), and fused 8-lane sub-warp Q8_1 epilogue in `k_fused_qk_rope_gqa`.
  - **VRAM-Resident Execution:** Decode QMD chains, `cbuf0` slabs, and decode/prefill dynamic state (`pos`, `batch_B`, `start_pos`) are mirrored in HBM2 to eliminate per-kernel PCIe host-sysmem reads.
  - **Volta `HMMA.884.F32.F32` Tensor Core Prefill:** Pipelined 4-slice `K8` double-buffered `HMMA.884` GEMMs (`Q8_0`, `Q4_K`, `Q6_K`) with Gray-code `STEP0..3` `.reuse` scheduling, plus a hand-assembled **Volta `HMMA.884` FlashAttention-2** kernel (`k_causal_gqa_hmma_batch_f16_outf16`, `Br=16, Bc=32, D=128`, direct coalesced `LDG.E.64` row-major `V` into `HMMA.884.F32.F32.ROW.ROW`, self-addressed `LDS.128`, zero `V` transpose).
  - **Audit transparency (`audit_sass_sm70.py`):** Explicitly separates the `58` real implemented kernels (`52` single-GPU + `6` NVLink) from the `9` unreachable `EXIT`-only SM86-compat stubs (`k_rmsnorm_quant_q8_batch`, `k_quant_q8_batch`, `k_swiglu_quant_q8_batch`, `k_gemm_imma_q8_0`, `k_gemm_imma_64x128_q8_0`, `k_gemm_imma_16x16_sk4_q8_0`, `k_causal_gqa_hmma_batch`, `k_causal_gqa_hmma_batch_f16`, `k_causal_gqa_hmma_batch_outf16`) and `2` symbol aliases (`k_gemm_q4_k_hmma_sm86 -> k_gemm_q4_k_hmma_64x128`, `k_gemm_q6_k_hmma_sm86 -> k_gemm_q6_k_hmma_64x128`).
- **Standalone `tools/sass-toolchain` `--arch SM70` Support:** Full encode, decode, scoreboard hazard audit, and differential `nvdisasm -b SM70` verification (`16/16` unit tests).

> **Scope note:** Linux Static ELF engine (`bin/asm-llm-gpu`, `bin/asm-llm-server`, `bin/llm-asm`). Bare-metal UEFI (`BOOTX64.EFI`) is excluded because Volta `GV100` predates NVIDIA's GSP-RM firmware architecture.

## Build & Verify

```bash
cd 00-engine

# Build and verify static zero-libc ELF binaries
make TARGET=nvidia-gv100 verify-static

# Run SM70 SASS audit, hardware smoke tests, and CPU/NVLink tests
# (Set NVDISASM to a CUDA 12.x nvdisasm binary; CUDA 13.x dropped SM70)
make -C kernels/sm70/dense audit test-hello test-gguf-cpu test-sampling test-nvlink
python3 -m unittest discover -s tools/sass-toolchain -v
make TARGET=nvidia-gv100 verify-sass NVDISASM="${NVDISASM:-nvdisasm}"
make TARGET=nvidia-gv100 test-cpu
```

## Run

```bash
# Single V100
./bin/asm-llm-gpu -m Qwen3-4B-Q4_K_M.gguf --gpu 0 --kv-fp16 -p "Explain NVLink in one sentence." -n 64

# Dual V100 Pipeline Parallelism (combined 32 GiB HBM2; defaults to GPUs 0,1 or pass --gpu A,B)
./bin/asm-llm-gpu -m Qwen3-4B-Q4_K_M.gguf --pp 2 --kv-fp16 -p "Explain NVLink in one sentence." -n 64

# Dual V100 Tensor Parallelism (NVLink 2.0 zero-CPU-sync AllReduce + HMMA.884 FlashAttention-2)
./bin/asm-llm-gpu -m Qwen3-4B-Q4_K_M.gguf --tp 2 --kv-fp16 -p "Explain NVLink in one sentence." -n 64
./bin/asm-llm-gpu -m Qwen3-4B-Q4_K_M.gguf --tp 2 --gpu 0,1 --kv-fp16 -p "Explain NVLink in one sentence." -n 64

# OpenAI-compatible HTTP server backed by Dual V100 TP=2
./bin/asm-llm-server --engine ./bin/asm-llm-gpu --engine-arg -m --engine-arg Qwen3-4B-Q4_K_M.gguf --engine-arg --tp --engine-arg 2 --engine-arg --serve-abi --model qwen3-4b --template qwen3 --host 127.0.0.1 --port 8080
```
