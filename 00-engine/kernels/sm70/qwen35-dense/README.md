# Volta `SM70` (`GV100` / Dual Tesla V100) Pure-NASM Qwen3.8-27B Engine

Pure Linux x86-64 NASM + hand-assembled NVIDIA Volta `SM70` SASS inference engine for **Qwen3.8-27B** (`64` layers: `48` Gated DeltaNet + `16` full attention, `D=5120`, `F=17408`, `V=248,320`, `Q5_K_M` / mixed GGUF) on **Dual Tesla V100-SXM2-16GB (`TP=2`)**, with **native lossless `DFlash2` block-diffusion speculative decoding**, **RD32 register-direct Compact-Planar (`--decode-compact`) decode**, **1-QMD fused 48-layer Gated DeltaNet decode**, and a **pure-SASS SM70 multimodal Vision Engine (`--image` + `--mmproj`, `0.00 MiB` explicit engine VRAM)**.

Built with **only `nasm` and `ld`** (`-static -nostdlib --gc-sections -s -z noexecstack`): **zero C/C++, zero `libc`, zero `libcuda.so`, zero `cuBLAS`, zero `NCCL`, and zero runtime `nvcc`/`ptxas`**.

## Key Architecture & Kernel Highlights (`190` SM70 Kernels, `2.4 MiB` Static ELF)

- **Prefill (`pp512`: `90.1–90.4%` of Dual-V100 `cuBLAS 12.9.2` FP16→FP32 Pure-GEMM ceiling):**
  - `256×128` double-buffered `HMMA.884.F16.F16` (`h884`) Stream-K GEMMs across all `256/256` projections with zero standalone runtime dequantization (`0/325` runtime DQ passes in default unified mode), fused `QKV+Gate` (`gdn_qkv_gate`, `att_qkv`), fused Dual SwiGLU (`ffn_gu_dual`), `L2-CG` weight caching, `ZeroDC-Lite` exact `Q6_K` zero-weight pre-rounding (`Mean KL = 2.368e-4` over 2,029 real tokens), and Warp-Gated Half-N Helper K-loops.
  - Native FP16 Gated DeltaNet chunked WY recurrence (`kernels_q20_gdn_f16_sm70.asm`) and `Br=32` 2-CTA Volta `HMMA.884` FlashAttention-2 (`kernels_p3_nongemm_sm70.asm`).
- **Dedicated 5-PCE Async Copy Engine NVLink 2.0 (`async_ce_nvrm.inc`, `kernels_p2_nvlink_sm70.asm`):**
  - Opens `NV2080_ENGINE_TYPE_COPY4` (`!GRCE && NVLINK_P2P`, 5 PCEs) directly via raw NVRM ioctls and chains `NVC3B5` P2P transfers from `QMD` release semaphores (`138.9 GB/s/dir` bidir with `0%` concurrent SM slowdown), paired with Sequence-Parallel TP (`SP-TP`) to cut 128× AllReduces to `3.93–4.06 ms`.
- **100% Lossless Single-Stream Decode (`--decode-compact` + `--dflash2`):**
  - **RD32 Register-Direct Compact-Planar Decode & Fused SwiGLU FFN (`--decode-compact`, `kernels_q21_compact_decode_sm70.asm`, `kernels_q22_decode_bw_sm70.asm`):** Repacks `Q5_K` (`192 B/SB`), `Q6_K` (`224 B/SB`), `Q4_K` (`160 B/SB`), `IQ4_XS`/`IQ4_NL` (`144 B/SB` via 25-instruction algebraic `SHFL.IDX` warp-register LUT), and `Q8_0` (`272 B/SB`) at load time into 8-warp zero-W-SMEM register-direct (`RD32`) `BN=8` `HMMA.884` GEMVs (`split_k = (1, 1, 1, 1, 10)`), fuses `61/64` FFN SwiGLU layers (`44` homogeneous Split-Lane `BM=16` + `17` mixed-quant Split-Warp `BM=32`), uses XOR-swizzled 0-conflict DQ kernels for compact prefill and an 8-warp RD32 LM-head, and saves **`3.80 GiB/GPU`** peak VRAM (`14,753 → 10,866 MiB/GPU`, or `11,972 MiB/GPU` with `DFlash2`).
  - **1-QMD Fused 48L Gated DeltaNet Decode (`Q23_FUSED_GDN=1` default ON, overrideable via `-DQ23_FUSED_GDN=0`, `kernels_q23_m6lite_sm70.asm`):** Collapses the 4/5-kernel GDN decode chain (`alpha/beta` FP16 dot + `Conv4+SiLU+L2` + `Delta128` recurrence / DFlash2 Mech-D lazy commit & verify + `RMSNorm*SiLU(z) → FP16`) into a single 96-CTA × 256-thread micro-megakernel (`< 12 KiB` L0I$, `64` regs, `11 KiB` SMEM, 100% co-resident on 80 SMs, `+0 MiB` VRAM), cutting decode QMDs by `-144` (`B<=8: 747 → 603`) and `-192` (`DFlash2 verify: 937 → 745`).
  - **Lossless `DFlash2` Parallel Block-Diffusion Speculative Decoding (`--dflash2`, `dflash2_runtime.inc`, `gguf_dflash2.asm`):** 5-layer TP=2 parallel drafter (`Q8_0`, Split-K=16 SWA, parallel `CandidateSelector`, `W=2048` context ring, Mech-D GDN rollback, `--turn2` multi-turn flush), verifying 8 tokens per step with exact greedy parity against pure `B=1`.
- **Pure-SASS Multimodal Vision Engine (`--image`, `--mmproj`, `kernels_vision_sm70.asm`, `vision_runtime.inc`, `vision_engine.inc`):**
  - **9 Audited Volta SM70 Vision Kernels:** Pillow-exact bicubic resize + patchify (`k_vit_resize_patchify_sm70`), bilinear position interpolation (`k_vit_pos_interp_add_sm70`), LayerNorm (`k_vit_layernorm_f16_sm70`), 2D RoPE QKV (`k_vit_rope2d_qkv_sm70`), `D=72` varlen FlashAttention-2 (`k_vit_fa2_d72_varlen_sm70`), GELU-tanh (`k_vit_bias_gelu_tanh_sm70`), residual add (`k_vit_bias_res_add_sm70`), 2×2 patch merger with exact `erf` GELU (`k_vit_merger_gelu_erf_sm70`), and interleaved 3D mRoPE `[11, 11, 10]` (`k_mrope_3d_interleaved_sm70`).
  - **Zero Explicit Engine VRAM (`--decode-compact`):** All `334` visual tensors (`898 MiB`) and `4 MiB` transfer staging live in Socket-0 NUMA-pinned GPU-mappable DDR4 (`NV01_MEMORY_SYSTEM`), streamed double-buffered via `COPY4` (`NVC3B5`) into idle `G_ACT_VA[0..64M]` while all ViT activations (`<= 8,192` patches/pass = `1080p`, with automatic `smart_resize` downscale for `1440p`/`4K`) reuse `G_WF16_VA[0..176M]`.
  - **SHA-256 Embedding Cache & Lossless Multimodal `DFlash2`:** Demand-paged host DDR4 ring cache delivers `0.00 ms` repeat-turn and duplicate-image hits; `DFlash2` `fill_df2_rope` consumes exact `thw[pos].T` and `pos + rope_delta` for 100% bit-exact multimodal speculative decoding; `0.00 ns` and `0 MiB` overhead when `--image` is omitted.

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
# Default unified mode (peak pp512 prefill, Dual-V100 TP=2)
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf -p "Prompt" -n 128

# RD32 Compact-Planar + 1-QMD Fused GDN lossless decode (-3.80 GiB/GPU VRAM, fastest pure B=1 & DFlash2)
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact -p "Prompt" -n 128

# Lossless DFlash2 speculative decoding + Compact-Planar
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact --dflash2 Qwen3.8-27B-DFlash2-Q8_0.gguf -p "Prompt" -n 128

# Multimodal Vision (Unsloth GGUF + standalone mmproj-F16.gguf + lossless DFlash2)
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --mmproj mmproj-F16.gguf --decode-compact \
  --dflash2 Qwen3.8-27B-DFlash2-Q8_0.gguf --image image.ppm \
  -p "Read every line of text and code in this image verbatim." -n 128

# Multi-image + explicit pixel cap + visual embedding dump
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --mmproj mmproj-F16.gguf --decode-compact \
  --image img1.ppm --image img2.ppm --vision-max-pixels 262144 --dump-vision-emb emb.bin \
  -p "Compare <image> and <image> briefly." -n 64
```

### Vision CLI Flags

| Flag | Description |
|---|---|
| `--image <path.ppm>` | Input binary PPM (`P6`) image (repeatable up to 64; replaces `<image>` tags in-place or auto-prepends) |
| `--mmproj <path.gguf>` | Required standalone `mmproj-F16.gguf` vision projector for GGUF models |
| `--vision-max-pixels <N>` | Override `smart_resize` pixel ceiling (automatically capped at `2,097,152` px = `8,192` patches per pass) |
| `--vision-max-patches <N>` | Override total multi-image patch budget (default `65536`) |
| `--dump-vision-emb <path.bin>` | Diagnostic dump of merged `[N_merged, 5120]` FP16 visual embeddings |

## Benchmarks (`2× Tesla V100-SXM2-16GB`, `TP=2`, 6-Sample Thermally-Balanced `ABBA`)

> **Test Hardware Disclosure:** `2× NVIDIA Tesla V100-SXM2-16GB` (`GV100` / `SM70`, 6-link NVLink 2.0 `NV6`), proprietary NVIDIA driver `580.196.07` (offline `nvdisasm 12.9.2` for audit only), `300 W` VBIOS TDP limit, ECC disabled, HBM2 clocks `1,147 / 1,174 MHz` (`2,322.2 GB/s` measured RO aggregate; Dual-V100 `cuBLAS 12.9.2` FP16→FP32 Pure-GEMM `pp512` ceiling `132.60 ms` = `3,861.3 tok/s`).

| Workload (`Qwen3.8-27B-UD-Q5_K_M.gguf`) | `asm-llm-qwen38` | Peak VRAM / GPU | Reference (`llama.cpp` CUDA 12.9, same box) |
|---|---:|---:|---:|
| **`pp512` prefill (default unified)** | **`147.19 ms` (`3,478.4 tok/s`, `90.1%` cuBLAS ceil)** | `14,753 MiB` | `1,047.3 tok/s` (**`3.32×`**) |
| **`pp512` prefill (`--decode-compact`)** | **`178.40 ms` (`2,870.0 tok/s`, `74.3%` ceil)** | `10,866 MiB` | `1,047.3 tok/s` (**`2.74×`**) |
| **Pure `B=1` `tg128` (`--decode-compact`, `p0_france_raw`)** | **`75.47 tok/s`** (`71.60 tok/s` @ `plen=4061`) | `10,866 MiB` | `42.22 tok/s` (**`1.79×`**) |
| **Lossless `--dflash2 --decode-compact` (`p0_france_raw`, `τ=4.92`)** | **`292.32 tok/s`** (`d=2.26 ms, v=14.55 ms`) | `11,972 MiB` | `42.22 tok/s` (**`6.92×`**) |
| **Lossless `--dflash2 --decode-compact` (`p4_code_raw`, `τ=7.53`)** | **`442.57 tok/s`** (`d=2.28 ms, v=14.68 ms`) | `11,972 MiB` | `42.22 tok/s` (**`10.48×`**) |
| **Lossless `--dflash2 --decode-compact` (`plen=3361`, `τ=8.00`)** | **`421.95 tok/s`** (`d=2.54 ms, v=16.31 ms`) | `11,972 MiB` | `42.22 tok/s` (**`9.99×`**) |
| **Lossless `--dflash2 --decode-compact` (`plen=4061`, `τ=7.75`)** | **`398.38 tok/s`** (`d=2.56 ms, v=16.71 ms`) | `11,972 MiB` | `42.22 tok/s` (**`9.44×`**) |

### Multimodal Vision Engine (`Qwen3.8-27B-UD-Q5_K_M.gguf` + `mmproj-F16.gguf`, `--decode-compact`)

| Workload | Cold ViT Latency | Warm Cache (`SHA-256`) | Prefill / Decode Throughput | Parity & Peak VRAM (`GPU0 / GPU1`) |
|---|---:|---:|---|---:|
| **Golden `256×256` (`256` patches → `64` tok, `rope_delta=-56`)** | **`154.90 ms`** | **`0.00 ms`** (`hits=1/1`) | `pp=756.6 tok/s`, `B=1 75.33 tok/s` | `0` NaN/Inf, `l2=472.62` vs ref `472.54` (`0.017%`), `10,868 / 10,868 MiB` |
| **OCR/Code `576×576` (`1,296` patches → `324` tok, `rope_delta=-306`) — `B=1`** | **`157.81 ms`** | **`0.00 ms`** (`hits=1/1`) | `pp=1,814.0 tok/s`, **`B=1 75.09 tok/s`** | Verbatim OCR (`847291`, `def fib(n)`, `1379`), `10,868 / 10,868 MiB` |
| **OCR/Code `576×576` — Lossless `--dflash2`** | **`157.88 ms`** | **`0.00 ms`** (`hits=1/1`) | `pp=1,743.4 tok/s`, **`311.45 tok/s`** (`τ=5.33`) | **`81/81` 100% bit-exact** vs `B=1`, `11,974 / 11,974 MiB` |
| **Full `1080p` (`1920×1080` → `1920×1088`, `8,160` patches → `2,040` tok)** | **`463.60–463.90 ms`** | **`0.00 ms`** (`hits=1/1`) | `pp=2,377.1 tok/s`, `B=1 74.01` / `DF2 138.46 tok/s` | `0` NaN/Inf, **`48/48` bit-exact** `B=1` vs `DFlash2`, `10,868 / 11,974 MiB` |
| **`4K` Auto-Downscale (`3840×2160` → `1920×1056`, `7,920` patches → `1,980` tok)** | **`453.46 ms`** | **`0.00 ms`** (`hits=1/1`) | `pp=2,596.2 tok/s`, `B=1 73.86 tok/s` | `0` NaN/Inf, `rope_delta=-1920`, `10,868 / 10,868 MiB` |

> *Vision VRAM & Text-Only Zero-Regression Accounting:* Zero bytes of explicit engine VRAM (`NV01_MEMORY_LOCAL_USER`) are allocated for ViT weights, activations, or embeddings under `--decode-compact` (`898 MiB` weights + `4 MiB` staging live in NUMA Node-0 `NV01_MEMORY_SYSTEM` host DDR4; compute reuses `G_WF16_VA` `176 MiB` + `G_ACT_VA` `64 MiB`). `nvidia-smi` reports a constant `+2 MiB/GPU` delta (`10,866 → 10,868 MiB` for `B=1`, `11,972 → 11,974 MiB` for `DFlash2`) independent of resolution (`256p`–`4K`) from NVIDIA UVM GPU page-table (PTE) metadata for the pinned sysmem mapping. When `--image` is omitted, text-only symmetric `ABBA` benchmarks show `0 MiB` VRAM delta (`10,866 / 10,866 MiB`), `+0.01%` to `+0.04%` throughput delta across `pp512`, `B=1 tg128`, and `DFlash2`, and `128/128` bit-exact token parity.
