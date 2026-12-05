# Volta `SM70` (`GV100` / Dual Tesla V100) Pure-NASM Qwen3.8-27B Engine

Pure Linux x86-64 NASM + hand-assembled NVIDIA Volta `SM70` SASS inference engine for **Qwen3.8-27B** (`64` layers: `48` Gated DeltaNet + `16` full attention, `D=5120`, `F=17408`, `V=248,320`, `Q5_K_M` / mixed GGUF) on **Dual Tesla V100-SXM2-16GB (`--tp 2`)**, with **native lossless `DFlash2` block-diffusion speculative decoding** and **Compact-Planar (`--decode-compact`) decode**.

Built with **only `nasm` and `ld`** (`-static -nostdlib --gc-sections -s -z noexecstack`): **zero C/C++, zero `libc`, zero `libcuda.so`, zero `cuBLAS`, zero `NCCL`, and zero runtime `nvcc`/`ptxas`**.

## Key Architecture & Kernel Highlights (`158` SM70 Kernels, `2.2 MiB` Static ELF)

- **Prefill (`pp512`: `90.1–90.4%` of Dual-V100 `cuBLAS 12.9.2` FP16→FP32 Pure-GEMM ceiling):**
  - `256×128` double-buffered `HMMA.884.F16.F16` (`h884`) Stream-K GEMMs across all `256/256` projections with zero standalone runtime dequantization (`0/325` runtime DQ passes), fused `QKV+Gate` (`gdn_qkv_gate`, `att_qkv`), fused Dual SwiGLU (`ffn_gu_dual`), `L2-CG` weight caching, `ZeroDC-Lite` exact `Q6_K` zero-weight pre-rounding (`Mean KL = 2.368e-4` over 2,029 real tokens), and Warp-Gated Half-N Helper K-loops.
  - Native FP16 Gated DeltaNet chunked WY recurrence (`kernels_q20_gdn_f16_sm70.asm`) and `Br=32` 2-CTA Volta `HMMA.884` FlashAttention-2 (`kernels_p3_nongemm_sm70.asm`).
- **Dedicated 5-PCE Async Copy Engine NVLink 2.0 (`async_ce_nvrm.inc`, `kernels_p2_nvlink_sm70.asm`):**
  - Opens `NV2080_ENGINE_TYPE_COPY4` (`!GRCE && NVLINK_P2P`, 5 PCEs) directly via raw NVRM ioctls and chains `NVC3B5` P2P transfers from `QMD` release semaphores (`138.9 GB/s/dir` bidir with `0%` concurrent SM slowdown), paired with Sequence-Parallel TP (`SP-TP`) to cut 128× AllReduces to `3.93–4.06 ms`.
- **100% Lossless Single-Stream Decode (`--decode-compact` + `--dflash2`):**
  - **Compact-Planar Decode (`--decode-compact`, `kernels_q21_compact_decode_sm70.asm`):** Repacks `Q5_K` (`192 B/SB`), `Q6_K` (`224 B/SB`), and `Q4_K` (`160 B/SB`) at load time into 8-warp zero-bank-conflict FP16x2 `BN=8` `HMMA.884` GEMVs with wave-aligned `split_k = (1, 5, 2, 3, 20)`, saving **`3.85 GiB/GPU`** peak VRAM (`14,753 → 10,808 MiB/GPU`, or `15,859 → 11,914 MiB/GPU` with `DFlash2`).
  - **Lossless `DFlash2` Parallel Block-Diffusion Speculative Decoding (`--dflash2`, `dflash2_runtime.inc`, `gguf_dflash2.asm`):** 5-layer TP=2 parallel drafter (`Q8_0`, Split-K=16 SWA, parallel `CandidateSelector`, `W=2048` context ring, Mech-D GDN rollback, `--turn2` multi-turn flush), verifying 8 tokens per step with exact greedy parity against pure `B=1`.

## Build & Static Verification

```bash
# Build release + QMD profiler static binaries
make -C 00-engine/kernels/sm70/qwen35-dense clean
make -C 00-engine/kernels/sm70/qwen35-dense all prof

# Run all 3 static Volta SM70 SASS auditors (requires NVDISASM or nvdisasm on PATH)
make -C 00-engine/kernels/sm70/qwen35-dense audit

# Verify static ELF (0 INTERP, 0 DYNAMIC, GNU_STACK RW)
file 00-engine/kernels/sm70/qwen35-dense/build/asm-llm-qwen38
readelf -lW 00-engine/kernels/sm70/qwen35-dense/build/asm-llm-qwen38

# Run sass-toolchain unit tests (SM70, SM86, SM89)
python3 -m unittest discover -s 00-engine/tools/sass-toolchain -v
```

## Usage

```bash
# Default unified mode (peak pp512 prefill)
./build/asm-llm-qwen38 -m Qwen3.8-27B-UD-Q5_K_M.gguf --tp 2 -p "Prompt" -n 128

# Compact-Planar lossless decode (-3.85 GiB/GPU VRAM, fastest pure B=1 & DFlash2)
./build/asm-llm-qwen38 -m Qwen3.8-27B-UD-Q5_K_M.gguf --tp 2 --decode-compact -p "Prompt" -n 128

# Lossless DFlash2 speculative decoding + Compact-Planar
./build/asm-llm-qwen38 -m Qwen3.8-27B-UD-Q5_K_M.gguf --tp 2 --decode-compact \
  --dflash2 Qwen3.8-27B-DFlash2-Q8_0.gguf -p "Prompt" -n 128
```

## Benchmarks (`2× Tesla V100-SXM2-16GB`, `--tp 2`, 6-Sample Thermally-Balanced `ABBA`)

> **Test Hardware Disclosure:** `2× NVIDIA Tesla V100-SXM2-16GB` (`GV100` / `SM70`, 6-link NVLink 2.0 `NV6`), proprietary NVIDIA driver `580.196.07` (offline `nvdisasm 12.9.2` for audit only), `300 W` VBIOS TDP limit, ECC disabled, HBM2 clocks `1,147 / 1,174 MHz` (`2,322.2 GB/s` measured RO aggregate; Dual-V100 `cuBLAS 12.9.2` FP16→FP32 Pure-GEMM `pp512` ceiling `132.60 ms` = `3,861.3 tok/s`).

| Workload (`Qwen3.8-27B-UD-Q5_K_M.gguf`) | `asm-llm-qwen38` | Peak VRAM / GPU | Reference (`llama.cpp` CUDA 12.9, same box) |
|---|---:|---:|---:|
| **`pp512` prefill (default unified)** | **`146.69–147.15 ms` (`3,479–3,490 tok/s`, `90.1–90.4%` cuBLAS ceil)** | `14,753 MiB` | `1,047.3 tok/s` (**`3.33×`**) |
| **`pp512` prefill (`--decode-compact`)** | **`178.87 ms` (`2,862.4 tok/s`, `74.1%` ceil)** | `10,808 MiB` | `1,047.3 tok/s` (**`2.73×`**) |
| **Pure `B=1` `tg128` (`--decode-compact`)** | **`57.30 tok/s`** (`54.31 tok/s` @ `plen=4061`) | `10,808 MiB` | `42.22 tok/s` (**`1.36×`**) |
| **Lossless `--dflash2 --decode-compact` (`p0`, `τ=4.88`)** | **`222.50 tok/s`** (`d=2.62 ms, v=19.30 ms`) | `11,914 MiB` | `42.22 tok/s` (**`5.27×`**) |
| **Lossless `--dflash2 --decode-compact` (`p4_code`, `τ=4.23`)** | **`191.19 tok/s`** (`d=2.66 ms, v=19.45 ms`) | `11,914 MiB` | `42.22 tok/s` (**`4.53×`**) |
| **Lossless `--dflash2 --decode-compact` (`plen=3361`, `τ=7.94`)** | **`328.70 tok/s`** (`d=2.92 ms, v=21.18 ms`) | `11,914 MiB` | `42.22 tok/s` (**`7.79×`**) |
| **Lossless `--dflash2 --decode-compact` (`plen=4061`, `τ=5.83`)** | **`240.53 tok/s`** (`d=2.71 ms, v=21.46 ms`) | `11,914 MiB` | `42.22 tok/s` (**`5.70×`**) |
