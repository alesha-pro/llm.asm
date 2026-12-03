# Porting `llm.asm` to NVIDIA Ampere GA100 (`SM80`)

This note documents the Linux-static `00-engine` port (`qwen35-moe`, `dense`, `multi-arch`, and `runtime/http-server`) to NVIDIA Ampere GA100 (`sm_80`), verified on native `NVIDIA A100 80GB PCIe` and `CMP 170HX` cards across both Stock NVIDIA `615.71.09` and the open-source Rust driver `nvidia_rs.ko` (`nvdriver-ga100-cmp`).

## Hardware Deltas vs GA10x (`SM86`)

1. **NVRM Class IDs:**
   - Usermode: `0xC561` (`AMPERE_USERMODE_A`, replacing `0xC461`)
   - Compute: `0xC6C0` (`AMPERE_COMPUTE_A`, replacing `0xC7C0`)
   - Copy: `0xC6B5` (`AMPERE_DMA_COPY_A`, replacing `0xC7B5`)
2. **Unified R615 / R580 Runtime NVRM ABI:**
   - `NV_CHANNEL_ALLOC_PARAMS` is `376` bytes in R610/R615+ (`hUserdMemory` at `+36`, `userdOffset` at `+72`, `engineType` at `+136`) and `368` bytes in R580 (`+32`, `+64`, `+128`).
   - `nvrm.asm` (`alloc_gpfifo_channel`) tries R610/R615 (`376` bytes) first and falls back to the `368`-byte R580/R595 layout on `NV_ERR_INVALID_ARGUMENT` (`0x1f`) / `NV_ERR_INVALID_PARAM_STRUCT` (`0x20`), so a single static binary works unmodified across R615, R595, and R580 drivers (Stock NVIDIA and `nvidia_rs.ko`).
   - Skip vGPU-only `NV_ESC_RM_MAP_MEMORY_DMA` (`0x57`), which bare-metal GSP-RM rejects with `NV_ERR_INVALID_FUNCTION` (`0x2a`); `UVM_MAP_EXTERNAL_ALLOCATION` installs the GPU MMU PTEs directly.
   - Clear `NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED` (`0x00014101`) when allocating CPU BAR1-mappable VRAM.
3. **QMD Format (`NVC6C0_QMDV02_04`, not `QMDV03_00`):**
   - `dw4[10]` (`0x00000400`): `SEMAPHORE_RELEASE_ENABLE0`
   - `dw4[17:13]` (`0x00026000` / mask `0x0003e000`): `DEPENDENT_QMD0` enable, schedule action, and prefetch
   - `dw11[14]` (`0x00004000`): `RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR`
   - `dw18[7:0]` (`0x24`): `QMD_MAJOR_VERSION=2, QMD_VERSION=4`
   - `dw23..25` (`+92/+96/+100`): `RELEASE0` address low, address high | `RELEASE0_STRUCTURE_SIZE_ONE_WORD` (`1<<31`), and 32-bit payload (or 4-word GPU timestamp release when `-DPROFILE_QMD` is enabled)
   - `dw29` / `dw30`: `SHADER_LOCAL_MEM_LOW_SIZE | BARRIER_COUNT` and `SHADER_LOCAL_MEM_HIGH_SIZE`
   - `dw31`: `PROGRAM_PREFETCH_ADDR_UPPER | PROGRAM_PREFETCH_SIZE | SASS_VERSION (0x80)`
4. **GA100 Hardware Register Headroom:**
   - On GA100 (`SM80`), `REGISTER_COUNT_V` includes 2 hardware-reserved top registers; kernels using `R(k_regs-2)` or `R(k_regs-1)` raise `Xid 13: Out Of Range Register`.
   - `dense/gpu_model.asm` and `multi-arch/gpu_model.asm` bump `k_embed_q6_k` / `k_embed_batch_q6_k` (`max_R=30`) from `32 -> 40` and `k_qk_norm_rope_kv_batch_bias` (`max_R=39`) from `40 -> 48` under `GPU_TARGET_GA100`.
5. **`SM80` SASS Encoding & GA100 Kernel Optimizations:**
   - `I2FP.F32.S32` (`0x0245`) is SM86+ only and faults on SM80. `tools/sass-toolchain/` (`isa.py`, `codec.py`, `hazards.py`, `sass.py`) and `qwen35-moe/tests/verify_sass.py` support `--arch SM80` and validate both SM80 `I2F` (`0x0306`) and pure-ALU zero-I2F paths.
   - `SM80_ZERO_I2F`: replaces variable-latency XU `I2F` in `S_I2F_S32`, `EMIT_IMMA64x128_ACC8`, and `EMIT_Q4K_DP4A_COMPUTE` with full-rate IEEE-754 magic-bias `IADD3 +0x4b400000` (6-cycle cross-pipe stall) + `FADD -0xcb400000` (exact for signed 22-bit integers, zero XU stalls).
   - `GA100_DELTA_1W`: launches `k_delta128_prefill` at 1 warp/CTA (`block_x=32`, 4 columns/CTA, `1,024` CTAs on 35B) to eliminate tail waves across wide GA100 SM counts (`108` to `128` SMs).
   - `GA100_Q8_PIPE`: 2-stage software-pipelined `k_gemv_q8_dp4a` (`max_R=59` in `k_regs=64`).
   - `GA100_FUSE_DECODE`: eliminates `160` dependent QMD launches per decode token on 40-layer MoE models with 100% bit-exact logit parity (`max_abs_diff = 0.000000e+00`, `exact_bytes = True` across all `248,320` logits):
     - `k_rmsnorm_swiglu_heads_q8` & `k_attn_gate_256_half_q8`: fuse warp-level `Q8_1` quantization directly onto DeltaNet and Full-Attention outputs (`-40` `k_quant_q8_1_vec` QMDs/tok).
     - `k_router_shared_gu_2048`: fuses F32 router (`256 + 1` rows, bit-exact 2-pass reduction) and shared-expert Q8 Gate/Up/SwiGLU (`512` rows) into one grid (`-40` QMDs/tok).
     - `k_moe_gate_up_dp4a_topk`: replaces `k_router_rank256` with an in-register Warp-0 256-expert top-8 + softmax prologue (`-40` QMDs/tok).
     - `k_moe_down_q5k_shared512`: fuses shared-expert Q8 planar down-projection + `sigmoid(*ssroute)` directly into `k_moe_down_q5k_accum` (`-40` QMDs/tok and `-40` residual read-modify-writes).

## Build & Verify

```sh
# Build all Linux-static GA100 (SM80) binaries into 00-engine/bin/ (skips UEFI EFI)
make -C 00-engine TARGET=nvidia-ga100

# Verify SM80 SASS encodings across dense and qwen35-moe:
make -C 00-engine TARGET=nvidia-ga100 verify-sass

# Or directly with full SM80 SASS & hazard verification:
make -C 00-engine/kernels/sm86/qwen35-moe ARCH=sm80 verify

# Build GA100 dense and multi-arch engines + OpenAI HTTP/SSE server:
make -C 00-engine/kernels/sm86/dense ARCH=sm80
make -C 00-engine/kernels/sm86/multi-arch ARCH=sm80
make -C 00-engine/runtime/http-server

# Build standalone 256-thread GA100 QMDV02_04 + I2F hardware smoke test:
make -C 00-engine/kernels/sm86/qwen35-moe ARCH=sm80 smoke_sm80
```

Default `ARCH=sm86` builds of `qwen35-moe`, `dense`, and `multi-arch` keep `.text`, `.rodata`, and `.data` byte-for-byte identical to upstream.

## Measured Results (`Qwen3.5-35B-A3B-Q4_K_M.gguf`, Zero `libcuda.so` / Zero `libc`)

Comparison of `llama-bench` (`-ngl 99 -fa 1 -p 128,512 -n 64,128 -r 3`) against `llm.asm` `qwen35` (`ARCH=sm80`, `472 KiB` static ELF) matched by exact PCI device (`CUDA_DEVICE_ORDER=PCI_BUS_ID`):

| GPU & Driver | Metric | `llama-bench` (CUDA) | `llm.asm` (`ARCH=sm80`) | vs CUDA `llama.cpp` |
|---|---|---:|---:|---:|
| **NVIDIA A100 80GB PCIe** (`128 SMs`, `1410 MHz`, `1512 MHz` HBM2e, `300 W`, Stock `615.71.09`) | `pp128` | `3,173.73 tok/s` | **`3,479.32 tok/s`** | `+9.6%` |
| | `pp512` | `5,739.82 tok/s` | **`7,275.20 tok/s`** | **`+26.7%`** |
| | `tg64` | `154.18 tok/s` | **`302.32 tok/s`** | **`1.96x` (`+96.1%`)** |
| | `tg128` | `155.33 tok/s` | **`297.92 tok/s`** | **`1.92x` (`+91.8%`)** |
| **CMP 170HX 80GB** (`126 SMs`, `1695 MHz` P0, `1728 MHz` HBM2e, `290 W`, Stock `615.71.09`) | `pp128` | `3,225.47 tok/s` | **`3,655.55 tok/s`** | `+13.3%` |
| | `pp512` | `5,782.23 tok/s` | **`7,153.80 tok/s`** | **`+23.7%`** |
| | `tg64` | `165.39 tok/s` | **`335.90 tok/s`** | **`2.03x` (`+103.1%`)** |
| | `tg128` | `167.51 tok/s` | **`331.12 tok/s`** | **`1.98x` (`+97.7%`)** |
| **CMP 170HX 48GB** (`1140 MHz` / `1215 MHz` HBM2e, `nvidia_rs.ko` `gsp_abi=580` vs Stock `615.71.09` CUDA) | `pp512` | `4,144.74 tok/s` | **`5,251.32 tok/s`** | **`+26.7%`** |
| | `tg128` | `152.43 tok/s` | **`285.53 tok/s`** | **`1.87x` (`+87.3%`)** |

Additional silicon verification:
- **Logit & generation parity:** `max_abs_diff = 0.000000e+00` (`exact_bytes = True`) on all `248,320` logits for both single-token decode and prefill vs unoptimized SM80 baseline; identical 48-token greedy generation, `0` Xids.
- **Full `00-engine` stack on A100 80GB PCIe & CMP 170HX:** `dense` (`asm-llm-gpu`, `321 KiB`) and `multi-arch` (`325 KiB`) verified coherent on `Qwen3-4B-Q4_K_M.gguf` (`155.9` to `162.8 tok/s` decode, `0` Xids); `asm-llm-server` (`49 KiB`) verified serving `qwen35 --serve-abi` over OpenAI `/v1/chat/completions` (JSON + streaming SSE), `/v1/models`, `/health`, and `/metrics`.
- **`smoke_sm80`:** `256/256` exact IEEE-754 SM80 `I2F` outputs (`RELEASE0=0x12345678`, exit `0`) on both Stock `615.71.09` and `nvidia_rs.ko`.

Bare-metal UEFI (`baremetal/drivers/nvidia_ga100/`) is not included in this Linux-static PR.
