# Porting `llm.asm` to NVIDIA Ampere GA100 (`SM80`)

This note documents the Linux-static `qwen35-moe` port to NVIDIA Ampere GA100 (`sm_80`), verified on a single `48 GiB` CMP 170HX running the open-source Rust driver `nvidia_rs.ko` (`nvdriver-ga100-cmp`) with R580 GSP-RM ABI.

## Hardware Deltas vs GA10x (`SM86`)

1. **NVRM Class IDs:**
   - Usermode: `0xC561` (`AMPERE_USERMODE_A`, replacing `0xC461`)
   - Compute: `0xC6C0` (`AMPERE_COMPUTE_A`, replacing `0xC7C0`)
   - Copy: `0xC6B5` (`AMPERE_DMA_COPY_A`, replacing `0xC7B5`)
2. **R580 Bare-Metal NVRM ABI:**
   - `NV_CHANNEL_ALLOC_PARAMS` is `368` bytes (`hUserdMemory` at `+32`, `userdOffset` at `+64`, `engineType` at `+128`) rather than R610's `376` bytes.
   - Skip vGPU-only `NV_ESC_RM_MAP_MEMORY_DMA` (`0x57`), which bare-metal R580 GSP-RM rejects with `NV_ERR_INVALID_FUNCTION` (`0x2a`); `UVM_MAP_EXTERNAL_ALLOCATION` installs the GPU MMU PTEs directly.
   - Clear `NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED` (`0x00014101`) when allocating CPU BAR1-mappable VRAM.
3. **QMD Format (`NVC6C0_QMDV02_04`, not `QMDV03_00`):**
   - `dw4[10]` (`0x00000400`): `SEMAPHORE_RELEASE_ENABLE0`
   - `dw4[17:13]` (`0x00026000` / mask `0x0003e000`): `DEPENDENT_QMD0` enable, schedule action, and prefetch
   - `dw11[14]` (`0x00004000`): `RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR`
   - `dw18[7:0]` (`0x24`): `QMD_MAJOR_VERSION=2, QMD_VERSION=4`
   - `dw23..25` (`+92/+96/+100`): `RELEASE0` address low, address high | `RELEASE0_STRUCTURE_SIZE_ONE_WORD` (`1<<31`), and 32-bit payload
   - `dw29` / `dw30`: `SHADER_LOCAL_MEM_LOW_SIZE | BARRIER_COUNT` and `SHADER_LOCAL_MEM_HIGH_SIZE`
   - `dw31`: `PROGRAM_PREFETCH_ADDR_UPPER | PROGRAM_PREFETCH_SIZE | SASS_VERSION (0x80)`
4. **`SM80` SASS Encoding & XU Scoreboarding:**
   - `I2FP.F32.S32` (`0x0245`) is SM86+ only and faults on SM80.
   - GA100 uses `I2F` (`0x0306`, hi `0x00201400`), which executes on the variable-latency XU pipe and requires explicit scoreboard write/wait barriers in the quantized DP4A and IMMA kernels.
   - `tools/sass-toolchain/` (`isa.py`, `codec.py`, `hazards.py`, `sass.py`) and `qwen35-moe/tests/verify_sass.py` support `--arch SM80` and reject `I2FP` or unbarriered `I2F`.

## Build & Verify

```sh
# Build static GA100 (SM80) binary (zero libc, zero libcuda.so)
make -C 00-engine TARGET=nvidia-ga100 bin/qwen35

# Or directly in qwen35-moe with full SM80 SASS & hazard verification:
make -C 00-engine/kernels/sm86/qwen35-moe ARCH=sm80 verify

# Build standalone 256-thread GA100 QMDV02_04 + I2F hardware smoke test:
make -C 00-engine/kernels/sm86/qwen35-moe ARCH=sm80 build/smoke_sm80
```

## Measured Results (Single GA100 CMP 170HX `48 GiB`, `Qwen3.5-35B-A3B-Q4_K_M.gguf`)

Measured on a single GA100 CMP 170HX (`48 GiB` VRAM, locked clocks `1140 MHz` core / `1215 MHz` HBM, zero P2P) comparing `llama-bench` (`-ngl 99 -fa 1 -p 512,2048 -n 128 -r 3`) against `llm.asm` `qwen35` (`436 KiB` static ELF, zero `libc`, zero `libcuda.so`):

| Stack | `pp512` | `tg128` | vs Stock `llama.cpp` |
|---|---:|---:|---|
| Stock NVIDIA `615.71.09` + `llama-bench` | `4,144.74 tok/s` | `152.43 tok/s` | baseline |
| `nvidia_rs.ko` (`gsp_abi=615`) + `llama-bench` | `4,055.93 tok/s` | `148.36 tok/s` | `-2.1%` / `-2.7%` |
| **`nvidia_rs.ko` (`gsp_abi=580`) + `llm.asm` (`ARCH=sm80`)** | **`5,251.32 tok/s`** (`5,252.81` `--prefill-imma`) | **`285.53 tok/s`** (`285.64` `--prefill-imma`) | **`+26.7%` prefill / `+87.4%` decode** |

Additional verification:
- `smoke_sm80`: `256/256` exact IEEE-754 SM80 `I2F` outputs (`RELEASE0=0x12345678`, exit `0`).
- `qwen35` generation: coherent prose and exact iterative Python Fibonacci output (`fib(10) = 55`), `0` Xids, `0` kernel warnings on module teardown.

Bare-metal UEFI (`baremetal/drivers/nvidia_ga100/`) is not included in this Linux-static PR.
