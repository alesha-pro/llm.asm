# Porting `llm.asm` to a New GPU Architecture

`llm.asm` separates hardware bring-up and GPU machine code from the UEFI boot loader, `>4 GiB` BlockIO GGUF streamer, auto-VRAM context sizer, and `1280x800` TUI + `nvtop` HUD. Adding a new GPU family does **not** require rewriting the OS shell, UI, or GGUF engine.

---

## 1. Pick the Right Scope

- **Adding another NVIDIA Ampere (`SM86`) SKU** (e.g., mobile/OEM GA102/GA104/GA106/GA107):
  - Append a single `GPU_SKU` row to [`baremetal/drivers/nvidia_ga10x/pci_ids.inc`](baremetal/drivers/nvidia_ga10x/pci_ids.inc). Done!
- **Adding another AMD RDNA 3 (`gfx1100`) SKU** (e.g. RX 7900 GRE, RX 7800 XT, RX 7600):
  - The Linux-static path needs no work at all: `kernels/gfx1100/` accepts any `gfx_target_version` in 110000..110099. Only a bare-metal SKU table would need a row.
- **Adding a new GPU generation or vendor** (e.g., Ada `SM89` RTX 4090, Blackwell `SM120` RTX 5090, Intel Arc):
  - Follow the 4-step checklist below.

---

## 2. Four-Step Checklist for a New GPU Family

### Step 1: Create a Target Manifest (`targets/<vendor>-<arch>.mk`)

Copy [`targets/template.mk`](targets/template.mk) to `targets/<vendor>-<arch>.mk` (see [`targets/nvidia-ga10x.mk`](targets/nvidia-ga10x.mk) and [`targets/nvidia-ad10x.mk`](targets/nvidia-ad10x.mk)):

```makefile
TARGET_NAME       := nvidia-ad10x
GPU_VENDOR        := nvidia
GPU_ISA           := sm89
GPU_DRIVER        := nvidia_ad10x
GSP_FIRMWARE      ?= /lib/firmware/nvidia/610.43.02/gsp_ga10x.bin
BAREMETAL_DEFINES := -DQWEN35_ENGINE -DGPU_TARGET_AD10X
```

### Step 2: Implement the 8-Function Bare-Metal HAL Driver (`baremetal/drivers/<vendor_arch>/`)

Copy [`baremetal/drivers/template/`](baremetal/drivers/template/) and implement the contract defined in [`baremetal/hal/gpu_ops.inc`](baremetal/hal/gpu_ops.inc):

| Function / Table | Responsibility |
|---|---|
| `gpu_pci_id_table` | Null-terminated 32B entries (`dev_vendor`, `flags`, card name, arch string, TDP string). Automatically drives PCI discovery and HUD labels. |
| `init_hw()` | Cold-boot GPU from UEFI (firmware/GSP or PSP bring-up, MMU page tables, compute & DMA queues). Must populate `[m1_usable_fb]`, `[m2_vram_base]`, `[m2_vram_cur]`, `[m2_vram_limit]`. |
| `alloc(size, flags)` | `flags & 2`: identity-mapped coherent CPU+GPU sysmem (`PA == GPU_VA`). Otherwise: 2 MiB huge-page VRAM bump allocator. |
| `dma_copy(dst, src, bytes)` | Copy weights from coherent staging sysmem into GPU VRAM and wait on completion fence. |
| `submit_compute(pb_va, dwords)` | Ring compute queue doorbell for a prepared command/pushbuffer. |
| `wait_u64(sem_ptr, target)` | Spin until GPU writes `>= target` to 64-bit coherent semaphore (and optionally sample GPU busy register into `[hud_wait_busy]` / `[hud_wait_tot]` for the live `nvtop` sparkline). |
| `fill_launch(...)` | Populate hardware kernel launch descriptor (NVIDIA QMD, AMD AQL packet, or Intel Xe batch). |
| `query_telemetry()` | Update `[hud_temp_c]` (die temp in °C) and `[hud_pstate_num]` (current P-state). |

> **First milestone (`M2 PASS`):** Before running a full LLM, run the single 256-thread smoke kernel (`out[tid] = tid * 3 + base`) and verify VRAM→Sysmem DMA readback. Everything above `M2` is model-agnostic.

### Step 3: Add the GPU ISA Kernel Pack (`kernels/<isa>/`)

- Create `kernels/<isa>/` mirroring `kernels/sm86/`.
- Use [`tools/sass-toolchain/`](tools/sass-toolchain/) to assemble and verify NVIDIA SM86/SM89 encodings and scoreboard hazards against `nvdisasm`.
- Start with the minimal decode set (`k_embed`, `k_rmsnorm`, `k_gemv_q4k`, `k_gemv_q8`, `k_rope`, `k_attn`, `k_swiglu`, `k_argmax`) before adding Tensor Core IMMA/HMMA prefill tiles.

### Step 4: Verify & Open a PR

```sh
cd 00-engine
make TARGET=<your-target>
make verify-static TARGET=<your-target>
make -C baremetal verify TARGET=<your-target>
make iso MODEL=/path/to/Qwen3.5-0.8B-Q8_0.gguf TARGET=<your-target>
```

---

## 3. Architecture Notes by Upcoming Target

### NVIDIA Ada Lovelace (`SM89` — RTX 4090 / 4080 / 4070 / L40S / L4) — Linux-Static Verified!
- **Linux-Static NVRM Path (unified binary):** Already supported out of the box with zero compile-time flags (`make TARGET=nvidia-ad10x` or default `make`). `kernels/sm86/dense/nvrm.asm` auto-detects `ADA_COMPUTE_A` (`0xC9C0`, QMD DW51 `SASS_VERSION=0x89`) vs `AMPERE_COMPUTE_B` (`0xC7C0`, `SASS_VERSION=0x86`) and R580/R595 (368 B) vs R610 (376 B) `NV_CHANNEL_ALLOC_PARAMS` at runtime. See [`PORTING_SM89.md`](PORTING_SM89.md) for live L40S and L4 verification and benchmarks.
- **Exact `sm86 -> sm89` hardware delta (verified on L40S `10de:26b9`):**
  - Compute class changes `0xC7C0` (`AMPERE_COMPUTE_B`) → `0xC9C0` (`ADA_COMPUTE_A`).
  - Copy class stays `0xC7B5` (`AMPERE_DMA_COPY_B`) — `0xC8B5` (`HOPPER_DMA_COPY_A`) is Hopper-only and rejected on Ada with `NV_ERR_NOT_SUPPORTED` (`0x56`).
  - QMD stays **QMD v03_00** (256 B, `QMD_MAJOR_VERSION=3`, zero offset changes) with DW51 `SASS_VERSION` `0x86` → `0x89` — QMD v04_00 (512 B) is Hopper-only (`0xCBC0`).
- **Boot & GSP (Bare-Metal UEFI):** Verified on RTX 4090 (`10de:2684`) with `TARGET=nvidia-ad10x`. Shares the VBIOS `FWSEC-FRTS` → SEC2 `BooterLoad` → R610 `gsp_ga10x.bin` → GMMU v2 flow and sources of `nvidia_ga10x`; the five-item delta (AD102 booter bindata, `.fwsignature_ad10x`, `0xC9C0`/`0xC997` + DW51 `0x89`, GR context buffer sizes, `MAIN` promote size) is listed in [`PORTING_SM89.md`](PORTING_SM89.md) §4.
- **ISA (`SM89`):** 100% binary-compatible with all 158 existing `SM86` kernels (verified 0 errors via `nvdisasm -b SM89`).

### NVIDIA Kepler (`SM37` — Tesla K80)
- **In progress (`TARGET=nvidia-gk210`: the SM37 kernel pack in [`kernels/sm37/`](kernels/sm37/README.md), checked by `tools/sass-toolchain --arch SM37`, and the host programs built with `SSE2=1`; no driver path yet):** no GSP, driver R470, no usermode doorbell, 64-bit SASS with scheduling control words, and no Tensor Cores; K80 hosts are often pre-AVX Xeons.

### NVIDIA Blackwell (`SM120` — RTX 5090 / 5080)
- **Boot & GSP:** Uses **GSP-FMC** (direct RISC-V boot on GSP without SEC2 `BooterLoad`), compute class `0xCEC0` (`BLACKWELL_COMPUTE_B`; `0xCD97` is the 3D class), copy class `0xCAB5`, and QMD v05_00.
- **ISA (`SM120`):** New Blackwell SASS encodings + warp-level `mma.sync` FP4/FP6/FP8 Tensor Core instructions (`tcgen05` is `sm_100a`/`sm_103a` only). Linux-static port: [`PORTING_SM120.md`](PORTING_SM120.md).

### AMD Polaris (`gfx803` — RX 470/480/570/580/590) — Bare-Metal M2 Bring-Up
- `make TARGET=amd-polaris10` builds `BOOTX64.EFI` with [`baremetal/drivers/amd_polaris10/`](baremetal/drivers/amd_polaris10/): SMC firmware start + SMU `LoadUcodes` (RLC/CE/PFP/ME/MEC/SDMA via a VRAM TOC), one MEC HQD programmed through `SRBM_GFX_CNTL` with a BAR2 doorbell, PM4 `DISPATCH_DIRECT` of a hand-encoded GCN3 smoke kernel. **M2 PASS on a real RX 580**, plus M2b (SDMA0 sysmem↔VRAM, compute writes to system RAM through the AGP aperture, pool mapped WC) and M2c (the `hal/gpu_ops.inc` entry points, verified by a 1024-thread dispatch). See [`PORTING_POLARIS.md`](PORTING_POLARIS.md).

### AMD RDNA 3 (`gfx1100` — RX 7900 XTX / XT)
- **Linux-static: done.** `TARGET=amd-rdna3` builds the `kernels/gfx1100/` pack, which drives the GPU over raw `amdkfd` ioctls and runs dense Qwen3 as `asm-llm-rdna3`. It is verified on an RX 7900 XTX; see [`kernels/gfx1100/README.md`](kernels/gfx1100/README.md). `make verify-isa TARGET=amd-rdna3` checks every hand-encoded kernel byte against `llvm-mc -mcpu=gfx1100` (there is no SASS, so `verify-sass` refuses for this target).
- **ISA:** RDNA3 keeps the RDNA1/2 instruction *formats* but renumbers several opcodes and moves `m0`/`null` to VGPR-file slots 124/125, so `kernels/gfx1100/rdna3.inc` is a separate macro file while the kernel sources stay shared with `gfx1032` through `-DGFX1100`. One gfx11-only field: `v_cvt_f32_f16` reads its f16 half selector from bit 7 of the Src0 field, which RDNA2 has no equivalent of. Do **not** put the `.l`/`.h` text suffix in a shared `.s` source: llvm-mc 18 and 20 accept the bare form and reject `.l`, llvm-mc 23 wants the suffix and rejects the bare form, and both spellings encode the same bytes - so a suffix in the source breaks the `gfx1201` job while a bare source breaks llvm-mc 23. `kernels/gfx1032/verify_isa.sh` probes the installed llvm-mc and adds the selector to the *reference* only; `gfx1100/reference.awk` owns it. Pass `V(n)` for the low half and `V(n+128)` for the high half in macros.
- **Codec:** [`tools/rdna-toolchain/`](tools/rdna-toolchain/) is a pure-Python gfx1100 assembler/disassembler with a golden corpus captured from `llvm-mc`, run in CI independently of `TARGET`. Use it to check an encoding before adding a macro to `rdna3.inc`.
- **Bare-metal: compute path written, never run on RDNA3 silicon.** `baremetal/drivers/amd_rdna3/` builds with `-DGPU_TARGET_RDNA3` via `make -C 00-engine/baremetal TARGET=amd-rdna3`. Implemented: PCI match against 19 Navi 31/32/33 SKUs; the AMD BAR map (BAR5 MMIO, BAR0 VRAM aperture, BAR2 doorbells — not the NVIDIA convention); VRAM sizing from `RCC_CONFIG_MEMSIZE` (MiB) with the aperture from the **mmhub** `MMMC_VM_FB_LOCATION_BASE`/`_OFFSET` in 16 MiB units, clamped to the BAR0 aperture (`GCMC_VM_FB_LOCATION_TOP` is not read by amdgpu at all, and `FB_LOCATION_BASE` is 16 MiB units, not 256 MiB, so the `TOP - BASE` heuristic is wrong twice over); a 2 MiB-aligned VRAM bump allocator that hands out *GPU virtual addresses* (`rd_vram_start + offset`, the `amdgpu_bo_gpu_offset_no_check` contract); the VMID 0 gfxhub+mmhub system aperture; an MEC HQD compute queue built from a `v11_compute_mqd` image exactly as `hqd_load_v11` writes it, with the NBIO doorbell aperture and `CP_MEC_DOORBELL_RANGE_{LOWER,UPPER}` window; and a 64-byte AQL dispatch of a 64-byte kernel-descriptor smoke kernel that stores a magic value to VRAM, built from the same `kernels/gfx1100/rdna3.inc` macros the Linux-static pack uses. IMU telemetry temperature feeds the HUD, and the 9 gfx1100 firmware blobs are embedded and pinned by SHA-256 (2 155 812 bytes). Not done: PSP/SMU load, ME/MEC/RLC microcode upload, and SDMA — each returns the documented failure value rather than touching an unverified register; the copy is CPU-side over the BAR0 aperture with an HDP flush. Verified only under QEMU/OVMF with no AMD card, where it prints `GPU: no AMD RDNA3 device in pci_ids.inc found` and drops to `m0>`; the positive path has never executed anywhere, so no RDNA3-specific behaviour is confirmed. The open question for the first silicon run is that mainline routes gfx11 user queues through MES (`mes_v11_0 add_hw_queue`) while this driver programs the HQD directly. Register ground truth is the shipped `gc_11_0_0`/`gmc_v11_0`/`mmhub_v5_0`/`nbio_7_7_0`/`mp_13_0_0`/`smu_v13_0_0` headers: a byte offset is `(ip_base[BASE_IDX] + reg_index) * 4` per `SOC15_REG_OFFSET`. Do not guess an offset — return the documented failure value until it is verified.
- **Telemetry:** Direct MMIO reads from SMU/THM registers for die temperature and GRBM_STATUS for the live `nvtop` HUD sparkline.

### AMD CDNA (`gfx942` — MI300X)
No driver package and no kernel pack yet. The bring-up order mirrors RDNA3 (PSP → SMU → GPUVM → MEC → SDMA → AQL) with the MI300 register blocks substituted; the ISA differences are the CDNA matrix cores and the 64-wide wavefront.
