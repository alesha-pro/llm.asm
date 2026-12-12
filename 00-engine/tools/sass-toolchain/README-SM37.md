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

The bench inventory includes four NVIDIA Tesla K80 cards, two NVIDIA Quadro
6000 cards, and one Intel graphics card (model not yet recorded). The
Quadro and Intel cards are inventory only; the SM37 validation targets are
the K80s. The cards have not been qualified as a combined configuration.

## Where the implementation came from

Claude's original porting notes include a [source ledger](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/PORTING_SM37.md#7-prior-work-and-credits) that records versions, licenses,
and whether each source was adapted, run, read, or deferred. Its
[work log](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/PORTING_SM37.md#8-work-log) ties those sources to changes and test results.

- **Westmere host:** Fabian Giesen's [half-to-float](https://gist.github.com/rygorous/2144712)
  and [float-to-half](https://gist.github.com/rygorous/2156668) techniques
  informed [`f16_sse2.inc`](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/shared/f16_sse2.inc). The port reused llm.asm's SSE2
  compatibility macros and ISA scanner; QEMU's Westmere CPU model was used
  to run the host tests, not to emulate the K80.
- **Assembler and disassembler:** [envytools' GK110 instruction table](https://github.com/envytools/envytools/blob/f102b82381f3f11cee113d16374c87091db039d9/envydis/gk110.c)
  supplied the initial opcode and field positions for [`kepler.py`](kepler.py).
  NVIDIA's CUDA 11.4.152 `nvdisasm` checked those fields and the later
  forms. [KeplerAs](https://github.com/xiuxiazhang/KeplerAs/tree/74786bb8671cfba56bc02e510f695cfc401a1d88) was read for schedule-byte notation;
  its interpretation of the bits is unverified. No source code from either
  project was copied.
- **Inference kernels:** llm.asm's [SM86 kernel pack](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/kernels/sm86/dense/kernels_sm86.asm) and
  [host launch code](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/kernels/sm86/dense/gpu_model.asm) supplied the interfaces, launch shapes
  and operation order, not the SM37 opcodes. The port's own
  [PTX](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/kernels/sm37/kernels_sm37.ptx) was compiled with NVIDIA's `ptxas`; the generated
  instruction and schedule bytes were transcribed into the
  [NASM pack](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/kernels/sm37/kernels_sm37.asm). The [conversion helper](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/kernels/sm37/sass2nasm.py)
  and parity tests make that process reproducible.
- **Emulator:** the port's [PTX semantics fixtures](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/tools/sass-toolchain/sm37_semantics.ptx) supply
  comparison inputs, CUDA 11.4.152 `ptxas` emits the SASS, and
  [NumPy references](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/kernels/sm37/reference_sm37.py) check the outputs. The
  [proposed upstream emulator](https://github.com/alesha-pro/llm.asm/pull/255/commits/86f30f972becee96182f54316cc744ea6236076d) is functional only:
  no hardware timing or race results.
- **Driver and test image:** NVIDIA's [compute/QMD](https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/cla1c0qmd.h),
  [channel/USERD](https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/host/cla16f.h) and
  [DMA-copy](https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/dma-copy/cla0b5.h) headers supply
  documented interfaces, not a verified R470 launch sequence. The
  [test-kit build](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/scripts/k80/stage-samples.sh) combines Debian 12, its R470 packages,
  the pinned CUDA redistributables, and [NVIDIA CUDA samples v11.4.1](https://github.com/NVIDIA/cuda-samples/tree/ba04faaf7328dbcc87bfc9acaf17f951ee5ddcf3).
  The ISO was rehearsed without a GPU and is not distributed.

- **Surveyed or deferred:** Claude's notes record that [Mesa's GK110 encoder](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/gallium/drivers/nouveau/codegen/nv50_ir_emit_gk110.cpp)
  and [Multi2Sim](https://github.com/Multi2Sim/multi2sim) were not used.
  [ollama37](https://github.com/dogkeeper886/ollama37) was read for K80
  bandwidth studies, and [llamacpp-kepler](https://github.com/babal35/llamacpp-kepler)
  is a planned comparison for the dual-GPU split. Neither supplied the
  assembly in the SM37 pack. The notes also list proposed driver,
  firmware-inspection, and performance research separately from completed work.

The [NVIDIA board specification](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-product-literature/Tesla-K80-BoardSpec-07317-001-v05.pdf#page=9), [CUBIX manual](https://www.cubix.com/wp-content/uploads/2019/03/xpander-desktop-elite-g3-20190201.pdf#page=8),
and [Fanpico project](https://github.com/tjko/fanpico) are hardware references. The inventory
is reported by the project owner; those references do not establish that
the rig, cooling, or mixed-card configuration is qualified.

## Build and test tools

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

## Full prior work and credits

Copied from [section 7 of the fork's porting notes](https://github.com/dlworrell/llm.asm/blob/1517f2c02664c3bf7250cce05b2d9a69440b694f/00-engine/PORTING_SM37.md#7-prior-work-and-credits). Section and step references in this excerpt refer to the fork's notes.

<details>
<summary>Read all source, license, and usage notes</summary>

Nothing below is a dependency of a core binary (see `CONTRIBUTING.md`). **How it was used** says whether code or a technique was taken from a source, or the source was only read or planned; each PR updates it. Licences are as GitHub reports them for each repository, checked on 2026-12-06, unless the row says otherwise.

### Kepler and NVIDIA

| Source | Licence | What it provides | How it was used | Steps |
|---|---|---|---|---|
| [NVIDIA/open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc) | MIT | Kepler class headers: `cla1c0.h` + `cla1c0qmd.h` (compute, QMD v00_06), `cla16f.h` (GPFIFO, USERD layout), `cla0b5.h` (copy) | **Read.** The class numbers, QMD version and `GPPut` offset in §1 come from these headers. | 4, 6 |
| Mesa nouveau [`src/gallium/drivers/nouveau/codegen/nv50_ir_emit_gk110.cpp`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/gallium/drivers/nouveau/codegen/nv50_ir_emit_gk110.cpp) | MIT | A maintained GK110 instruction encoder, including scheduling words | Located; not used. Step 2 did not need it: envytools and `nvdisasm` were enough. | 2 |
| [envytools/envytools](https://github.com/envytools/envytools) | MIT | `envydis` / `envyas -m gk110`, the `rnndb` register database, the `nvbios` VBIOS decoder, and `demmio`, which decodes traces of a driver's register writes | **Read** (`envydis/gk110.c`, at `f102b82`): the starting point for the SM37 field positions and opcodes in `kepler.py` (PR #5). Every field was then confirmed with CUDA 11.4 `nvdisasm`. No code was copied. The forms added in PRs #8 and #13 came from the same `nvdisasm` probe, without envytools. `nvbios` and `demmio` are planned for step 6's second route (PR #12). | 2, 6, 8 |
| [xiuxiazhang/KeplerAs](https://github.com/xiuxiazhang/KeplerAs), [PAA-NCIC/PPoPP2017_artifact](https://github.com/PAA-NCIC/PPoPP2017_artifact) | MIT | Kepler assembler derived from maxas; an SGEMM at 88% of peak, with its scheduling analysis | **Read** (KeplerAs at `74786bb`) for its notation of the schedule bytes and its reading of their bits, recorded as unverified in the toolchain README (PR #5). No code was copied. The SGEMM is still a reference for step 4. | 2, 4 |
| [0xD0GF00D/DocumentSASS](https://github.com/0xD0GF00D/DocumentSASS) | MIT | Extracts the instruction and latency tables embedded in `nvdisasm` | Not used yet. Whether CUDA 11.4's `nvdisasm` still carries `sm_37` tables is unchecked. | 2 |
| NVIDIA CUDA 11.4.152 `nvdisasm` and `ptxas`, from the redistributable archives `cuda_nvdisasm` and `cuda_nvcc` | NVIDIA CUDA EULA (proprietary; free download) | The last disassembler and compiler that support `sm_37` | **Used as test tools** (PR #5): `ptxas` compiled the reference kernels, and `nvdisasm` checks every encoding. They are downloaded by CI and by whoever runs the tests; neither is committed, linked or shipped. `k_smoke` in `kernels/sm37/` copies the instructions and schedule bytes `ptxas` emits for the smoke kernel (PR #6). `ptxas` is also the reference for the emulator (PR #8): it compiles `sm37_semantics.ptx`, and the emulator's results for its SASS must match NumPy's evaluation of the PTX. It compiled the step 4b kernels from `kernels_sm37.ptx` (PR #13), and the step 4c kernels (PR #14); the pack copies their instructions and schedule bytes, and its tests hold it to `ptxas`'s bytes. | 2, 3, 4 |
| NVIDIA *Kepler GK110/GK210 Architecture Whitepaper* | NVIDIA publication | GK210 register-file and shared-memory sizes | Not used yet | 4 |
| llm.asm's own SM86 pack, `kernels/sm86/dense/kernels_sm86.asm`, and its host code, `gpu_model.asm` | MIT (this repository) | The dense engine's RTX 3090 kernels, and how the host launches them | **Followed** by the step 4b kernels (PR #13): their parameters, grids and blocks, and their structure (one warp per row with two partial sums in the mat-vec, a two-kernel argmax over 64 blocks). **Followed** by the step 4c kernels (PR #14): the same, plus the order of every FP32 operation in SwiGLU, the four-warp merge and the fused attention (its online softmax, the clamp at -80, the merge of 16 partial results, and its shared-memory layout). `gpu_model.asm` was read for the parameters the host writes beyond the kernel's header (`gqa_group` and `has_norm`) and for which kernels it launches. No SASS was copied: SM86 and SM37 encodings differ. | 4 |
| [dogkeeper886/ollama37](https://github.com/dogkeeper886/ollama37) | MIT | K80-tested Ollama fork on CUDA 11.4; issues #563, #567, #584 and #585 study K80 q4_K/q6_K mat-vec bandwidth | **Read** (issues) as the reference for step 4; planned baseline for step 5 | 4, 5 |
| [babal35/llamacpp-kepler](https://github.com/babal35/llamacpp-kepler) | MIT | llama.cpp for `sm_35`/`sm_37`, with a dual-GK210 tensor split | Planned baseline for step 5. Its tensor split is the reference for step 7's same-board option. | 5, 7 |
| [benaiahehud/kepler-llama-community-patch](https://github.com/benaiahehud/kepler-llama-community-patch) | MIT | Hand-written Kepler (`sm_30`) mat-vec kernels for Q3_K to Q8_0 | Not used yet; ideas for step 4 | 4 |
| [joanbm/nvidia-470xx-linux-mainline](https://github.com/joanbm/nvidia-470xx-linux-mainline) | None stated | Patches that keep driver 470.256.02 building on current kernels | Not needed for the step 5 test image: Debian's package builds for Debian 12's 6.1 kernel. Still planned for a guest OS with a newer kernel. Read what its new passthrough option does before enabling it. | 5 |
| [wilicc/gpu-burn](https://github.com/wilicc/gpu-burn) | BSD-2-Clause | Multi-GPU stress test; build with `COMPUTE=37` | Planned; not in the step 5 test image yet | 5, §6 |
| [shinpei0208/gdev](https://github.com/shinpei0208/gdev) | MIT (its README also says "All Rights Reserved") | Open CUDA driver and runtime, with an NVRM (proprietary-driver) back end and Kepler support | Not used yet; reference for the R470 ioctl sequence | 6 |
| nouveau (Linux kernel) | Linux kernel; not checked per file | GK110/GK110B bring-up and open context-switch firmware; no GK210 support (kernel bug 209345) | **Read** for step 8's note that GK210 is unsupported. Read again in PR #12 for step 6's second route: `nvkm/engine/device/base.c` (no entry for chip `0x0f2`) and `nouveau_hwmon.c` (power readings only), at `master` on 2026-12-07. To be patched in N1. | 6, 8 |
| [Kernel bug 209345](https://bugzilla.kernel.org/show_bug.cgi?id=209345) and its attached patch | None stated | nouveau's error on a K80, and an untested `nvf2` entry copied from GK110B's | **Read** (PR #12); the starting point for N1 | 6 |
| Mesa nouveau [`src/gallium/drivers/nouveau/nvc0/nve4_compute.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/gallium/drivers/nouveau/nvc0/nve4_compute.c) | MIT | Kepler compute launches through nouveau: the push buffer and the launch descriptor | Planned reference for N3 | 6 |
| [Multi2Sim/multi2sim](https://github.com/Multi2Sim/multi2sim) | GPL-3.0 | Kepler SASS disassembler and functional emulator (C++, last changed in 2019) | Not used. The open decision in §8 suggested it as a cross-check for the emulator. PR #8 checks the emulator against `ptxas`'s compilation of PTX instead, which needs no second simulator. Multi2Sim was neither built nor run. | — |

### Ghidra option (§2, after step 8)

Licences are as each project states them, read on 2026-12-07.

| Source | Licence | What it provides | How it was used | Steps |
|---|---|---|---|---|
| [NationalSecurityAgency/ghidra](https://github.com/NationalSecurityAgency/ghidra) 12.1.4 | Apache-2.0 | Disassembler and decompiler, run headless with `analyzeHeadless` | Planned for G1 | 4, 6 |
| [aleph-void/ghidra-rare](https://github.com/aleph-void/ghidra-rare), its `SASS` module | MIT (its `LICENSE`) | `SASS:LE:64:SM35`: Kepler SASS (`sm_35`, `sm_37`), built clean-room from `nvdisasm`'s output | **README read** (PR #12); planned for G1 | 4 |
| ghidra-rare's Falcon module, first written as [marysaka/ghidra_falcon](https://github.com/marysaka/ghidra_falcon) | ISC, as ghidra-rare's README states | NVIDIA Falcon microcontroller code, versions 0 and 3–6 | Planned for G2 | 6 |

### Host CPU (step 1) and emulation

| Source | Licence | What it provides | How it was used | Steps |
|---|---|---|---|---|
| Fabian Giesen, [half→float variants](https://gist.github.com/rygorous/2144712) and [float→half variants](https://gist.github.com/rygorous/2156668) | Public domain; float→half also CC0 | Branch-free SSE2 binary16 conversion techniques | **Technique adapted** in `shared/f16_sse2.inc` (PR #2). The header of that file says what was taken and what differs. | 1 |
| llm.asm's own `shared/sse2_compat.inc` and `scripts/check_isa.py` | MIT (this repository) | VEX→SSE2 lowering, and the SSE2 instruction scan, from the bare-metal OS's SSE2 build | **Reused and extended** in PR #2 | 1 |
| [QEMU](https://www.qemu.org/) | GPL-2.0 | The `q35` machine; user mode with `-cpu Westmere`; TCG emulation of AVX | **Used** for step 1's emulated-CPU tests, and to rehearse the step 5 test image (PR #11); a test dependency only. `q35` is the VM machine type in §3. | 1, 5, §3 |
| [intelxed/xed](https://github.com/intelxed/xed) | Apache-2.0 | `-chip-check WESTMERE` | Planned for step 1, not used: `check_isa.py --profile sse2` covers it and is stricter | 1 |
| [NumPy](https://numpy.org/) | BSD-3-Clause | Array arithmetic | **Used** by the SM37 emulator and its tests (PR #8), and by the kernel pack's tests (PR #13); a test dependency only. CI installs Ubuntu's `python3-numpy`. | 4 |
| Intel SDE | Closed source, free download | Emulates newer instructions for one process | Considered in §3; not used | §3 |
| [jeremistderechte/pytorch-kepler-wheels](https://github.com/jeremistderechte/pytorch-kepler-wheels) | Not checked | PyTorch wheels for `sm_35`, built without AVX2 | Surveyed; not needed | — |
| Open GPU hardware designs: [MIAOW](https://github.com/VerticalResearchGroup/miaow) (BSD-3-Clause, Verilog), [Vortex](https://github.com/vortexgpgpu/vortex) (Apache-2.0, Verilog), FlexGrip / FlexGripPlus (licence not checked) | See row | GPU RTL that runs on simulators or FPGAs | Surveyed for Verilog emulation; not applicable. They implement AMD Southern Islands, RISC-V and G80-era NVIDIA instruction sets, not Kepler. | — |

### Test image (step 5)

Licences of the Debian packages are from their copyright files in Debian 12, and cuda-samples' from its `LICENSE` file at the tag used. The others are as each project states them, not checked per file. Nothing below is committed: the build fetches it, and the image that contains it is not published.

| Source | Licence | What it provides | How it was used | Steps |
|---|---|---|---|---|
| Debian 12 `linux-image-amd64` (6.1.0-57) | GPL-2 | The image's kernel | **Used** in the image (PR #11) | 5 |
| Debian 12 non-free: `nvidia-tesla-470-kernel-dkms`, `nvidia-tesla-470-smi`, `libnvidia-tesla-470-cuda1`, `libnvidia-tesla-470-ml1` (470.256.02-1~deb12u1) | NVIDIA's driver licence (proprietary) | Driver 470.256.02: its kernel module, built by DKMS for Debian's kernel, `nvidia-smi`, `libcuda` and `libnvidia-ml` | **Used** in the image (PR #11), in place of NVIDIA's `.run` installer (§8) | 5 |
| BusyBox (`busybox-static`), kmod, pciutils and `pci.ids`, from Debian 12 | GPL-2; LGPL-2.1+; GPL-2+; GPL-2+ or BSD-3-Clause | The image's shell and tools, `insmod` and `modprobe`, `lspci` | **Used** in the image (PR #11) | 5 |
| GRUB 2 (`grub-efi-amd64-bin`), xorriso, mtools and dosfstools, from Debian 12 | GPL-3+; GPL-2+; GPL-3; GPL-3+ | The UEFI boot loader, the ISO, and its FAT partitions | **Used** to build the image (PR #11) | 5 |
| llm.asm's own `scripts/mkiso.sh` | MIT (this repository) | Its UEFI path: GRUB from `grub-mkstandalone`, which finds its file system by a known file, and `xorriso` | **Layout followed** by `stage-live.sh` (PR #11). The image adds a GPT, so the ISO also works as a USB stick, and a third, writable partition. | 5 |
| [NVIDIA/cuda-samples](https://github.com/NVIDIA/cuda-samples) at tag `v11.4.1` (`ba04faa`) | BSD-3-Clause | `deviceQuery`, `bandwidthTest`, `p2pBandwidthLatencyTest` | **Built from source** for `sm_37` only, after checking the commit (PR #11) | 5 |
| NVIDIA CUDA 11.4 `nvcc` 11.4.152 and `cudart` 11.4.148, from the redistributable archives | NVIDIA CUDA EULA (proprietary; free download) | The compiler for the samples, and the runtime they link statically | **Used** to build the samples, checked against the SHA-256 in `redistrib_11.4.4.json` (PR #11) | 5 |
| Docker Engine or Podman, with the `ubuntu:20.04` and `debian:bookworm` images | Apache-2.0; the images' packages under their own licences | The two build containers | **Used** by `mklive.sh` (PR #11) | 5 |
| OVMF (EDK II), from Ubuntu's `ovmf` package | BSD-2-Clause-Patent | UEFI firmware for QEMU | **Used** by `rehearse.sh` and CI (PR #11); a test dependency only | 5 |
| [UTM](https://github.com/utmapp/UTM) | Apache-2.0 | A QEMU front end for macOS | **Documented** in `scripts/k80/README.md` for rehearsing on the owner's M2 Mac; not run here | 5 |

</details>
