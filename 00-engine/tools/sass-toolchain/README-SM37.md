# SM37 (Tesla K80 / Kepler GK210): kernel status, roadmap, and sources

The goal is a Linux inference path for Tesla K80 hardware with a pre-AVX
host, without adding CUDA libraries to the shipped engine. See the
[SM37 codec and test instructions](README.md#sm37-kepler-gk210-tesla-k80).

## Kernel inventory

Status at submission, 2026-12-11 (Pacific). The SM37 assembler/disassembler
([#240](https://github.com/alesha-pro/llm.asm/pull/240)) and SSE2 host
support ([#246](https://github.com/alesha-pro/llm.asm/pull/246)) are merged
upstream. The CPU reference emulator
([#255](https://github.com/alesha-pro/llm.asm/pull/255)) and build-only GK210
target ([#256](https://github.com/alesha-pro/llm.asm/pull/256)) are submitted
separately. None of this verifies inference on a physical K80.

| Slice | Kernels or work | Evidence and upstream status |
| --- | --- | --- |
| Smoke | `k_smoke` | NASM pack and CUDA 11.4 byte comparison in #256; not a hardware launch. |
| 4b | `k_embed_dequant`, `k_rmsnorm`, `k_matvec_q8_0`, `k_argmax_p1`, `k_argmax_p2` | [Fork #13](https://github.com/dlworrell/llm.asm/pull/13) reports emulator/NumPy and `ptxas` byte checks. First kernel-code submission after #255 and #256 land. |
| 4c | `k_matvec_swiglu_q8_0`, `k_matvec_q8_0_4w`, `k_fused_qk_rope_gqa` | [Fork #14](https://github.com/dlworrell/llm.asm/pull/14) reports the same kinds of checks. Submit after 4b. Attention covers the FP32 cache without bias. |
| Next | Q4_K mat-vec (`k_gemv_q4k`), prefill GEMM, remaining FP16-cache and bias attention variants, and the `k_swiglu_vec` fallback | Planned; no upstream implementation or hardware result claimed. |

The [pinned fork kernel directory](https://github.com/dlworrell/llm.asm/tree/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/kernels/sm37)
contains `kernels_sm37.asm`, the original `kernels_sm37.ptx`, macro
definitions in `sass_sm37.inc`, ASM/SASS fixtures, the `sass2nasm.py`
conversion tool, and the NumPy reference tests. Keep each kernel slice on
current upstream `main` and rerun the CUDA byte and emulator parity checks.
The emulator does not verify timing or shared-memory races.

## Roadmap

1. Land the emulator and the GK210 build target. Submit 4b and 4c separately,
   then implement the remaining kernels above.
2. Run a small model forward pass through the emulator using the host's
   launch order. Compare the layer results against the CPU reference within
   a documented tolerance and compare the next tokens.
3. After the fork's [cooling and power gate](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/PORTING_SM37.md#6-hardware-gate)
   is satisfied, characterize one physical card with the R470 test kit.
   Then bring up the Linux driver path, run the smoke kernel on the card,
   and verify a first token. The nouveau path is exploratory; there is no
   claim of working GK210 support through nouveau.
4. After one GPU works, validate transfers and scale to a layer split across
   eight GPUs. Treat bare-metal bring-up as a later, separate project.

## Physical test environment

Bring-up is in progress: a Mac Pro 5,1 host, a CUBIX Xpander, a Pico-based
[Fanpico](https://github.com/tjko/fanpico) controller, and dedicated K80
cooling. See the fork's [VM plan](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/PORTING_SM37.md#3-virtual-machine-requirements)
and [hardware gate](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/PORTING_SM37.md#6-hardware-gate)
for the intended setup and qualification criteria. This does not report
a powered K80 result, cooling qualification, or completion of the rig.

## Source provenance

| Source | Role |
| --- | --- |
| [NASM](https://www.nasm.us/) and [GNU binutils / ld](https://sourceware.org/binutils/docs/ld/) | NASM assembles the x86-64 host code and the NASM-encoded kernel pack; GNU `ld` links native executables. CI names the distribution packages. |
| [llm.asm's SM37 codec](kepler.py) and [PTX fixtures](sm37_reference.ptx) | In-tree assembler/disassembler and comparison input. Existing SM86 kernels provide the operation order and launch conventions for the inference port; SM86 encodings were not reused as SM37. |
| [NVIDIA CUDA 11.4.4 redistributable manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_11.4.4.json) and [PTX ISA manual](https://docs.nvidia.com/cuda/archive/11.4.4/parallel-thread-execution/index.html) | The pinned 11.4.152 `ptxas` compiles reference PTX; `nvdisasm` verifies the resulting encodings and disassembly. CI checks both archive SHA-256 hashes. The binaries are fetched for tests, not committed or linked into the engine. |
| [envytools GK110 tables](https://github.com/envytools/envytools/blob/f102b82381f3f11cee113d16374c87091db039d9/envydis/gk110.c) and [KeplerAs](https://github.com/xiuxiazhang/KeplerAs) | Instruction-field and schedule-notation references, respectively; no source code copied from either. The meaning of schedule bits is not hardware-verified. |
| [NumPy](https://numpy.org/) and [QEMU](https://www.qemu.org/) | CPU-side parity checks and Westmere/boot rehearsal, respectively. Neither is an engine runtime dependency. |
| [NVIDIA open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc) and [K80 test kit build recipe](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/scripts/k80/README.md) | Kepler class/header references and the documented Debian 12/R470/CUDA sources for the kit. The scripts are published; the image containing NVIDIA's driver and runtime is not. |

The fork's [source credits and work log](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/PORTING_SM37.md#7-prior-work-and-credits)
record versions, licenses, and whether each source was used, consulted, or
reserved for later investigation.
