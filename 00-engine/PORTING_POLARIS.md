# AMD Polaris (RX 580, gfx803) — Bare-Metal UEFI Bring-Up

Status: **M2 PASS on real hardware** (RX 580 8 GB, `1002:67df` rev `e7`, Z170 +
Pentium G4400, UEFI GOP, no Linux running). The 256-thread gfx803 smoke kernel
dispatched and checked out: `out[0]=0x1000 out[255]=0x12FD`. **M2b PASS** as well:
SDMA0 copies sysmem↔VRAM, and the same kernel writes straight into system RAM
(`out[255]=0x22FD`). Each hardware step prints
its own result, so a failed boot log tells you which step to fix next.

| | |
|---|---|
| Target | `make TARGET=amd-polaris10` ([`targets/amd-polaris10.mk`](targets/amd-polaris10.mk)) |
| Driver | [`baremetal/drivers/amd_polaris10/`](baremetal/drivers/amd_polaris10/) |
| SKUs | `1002:67df` RX 470/480/570/580/590, `1002:6fdf` RX 580 2048SP, `1002:67c4` WX 7100, `1002:67c7` WX 5100 |
| Firmware | `polaris10_{smc,smc_sk,k_smc,k2_smc,rlc,ce,pfp,me,mec,sdma,sdma1}.bin` from linux-firmware, linked into the EFI image (~950 KiB) |
| Not covered | Polaris 11/12 (RX 460/550/560: different firmware), SDMA1, a snooped GART, the LLM kernel pack |

## How it works

The UEFI GOP option ROM has already posted the ASIC: the memory controller is trained
and the display is running. The driver skips the VBIOS ATOM interpreter and power
management, but it **does** need the SMU, because that is the only way to load
microcode on Polaris:

1. **Probe**: match the PCI ID, enable MEM+BusMaster, then take BAR0 (VRAM, 64-bit), BAR2 (doorbells) and BAR5 (MMIO, 256 KiB). It prints `CONFIG_MEMSIZE`, `MC_VM_FB_LOCATION`, `GRBM/SRBM_STATUS` and the SMC die temperature.
2. **VRAM window**: the 64 KiB work area sits on the first 16 MiB boundary past the GOP scanout buffer, inside BAR0. Writing through BAR0 and reading back through `MM_INDEX/MM_DATA` proves that the BAR offset equals the VRAM offset.
3. **SMC** ([`polaris_smu.inc`](baremetal/drivers/amd_polaris10/polaris_smu.inc), from `polaris10_smumgr.c`): after the GOP the SMC RAM firmware is *not* running (`SMC_PC` is around `0x2A44`, below `0x20100`). `SMU_FIRMWARE.SMU_SEL` and the PCI revision pick the image, the same way `amdgpu_cgs_get_firmware_info` does (rev `e7` uses `polaris10_k_smc.bin`). The image is uploaded to SMC SRAM `0x20000` with auto-increment, and the SMC is started in protection mode (`SMU_MODE=1`: `PPSMC_MSG_Test`, then `SMU_STATUS` DONE|PASS) or in non-protection mode.
4. **LoadUcodes** (`smu7_request_smu_load_fw`): RLC, CE, PFP, ME, MEC (and the MEC jump table at `ALIGN(ucode_size, 4K)`), SDMA0 and SDMA1 are copied into VRAM, and a 9-entry `SMU_DRAMData_TOC` is built. The driver sends `SMU_DRAM_ADDR_HI/LO` (scratch), `DRV_DRAM_ADDR_HI/LO` (TOC) and `LoadUcodes(0x47E)`, then waits until `UcodeLoadStatus` (soft regs) contains the mask. On hardware it reads `0x5FE`.
5. **RLC + MEC up**: stop the RLC, soft-reset it, turn CGCG/CGLS and PG off, start F32, then `CP_MEC_CNTL=0`.
6. **HQD**: program ME1/pipe0/queue0 directly through `SRBM_GFX_CNTL` (no KIQ, no HWS, VMID 0). The wptr is rung through the **BAR2 doorbell** (`BIF_DOORBELL_APER_EN`, `CP_MEC_DOORBELL_RANGE`, `CP_HQD_PQ_DOORBELL_CONTROL`). This is the pre-KIQ `gfx_v8_0_cp_compute_resume` sequence.
7. **Dispatch**: send PM4 `SET_SH_REG` (PGM, RSRC, thread mgmt, user data), then `DISPATCH_DIRECT 1x1x1` and `RELEASE_MEM` (TC writeback + fence).
8. **Verify**: check `out[tid] == tid*3 + 0x1000` for all 256 threads. The kernel is 11 hand-encoded GCN3 instructions (14 dwords) that use `s_load` and a raw `buffer_store_dword` with a V#. It uses no FLAT, so the `SH_MEM_BASES` apertures don't matter.

Every buffer the GPU touches (ring, EOP, MQD, writeback, kernarg, code, output, ucode
images, SMU TOC and scratch) is in a 3 MiB VRAM work window.
VMID 0 runs with `VM_CONTEXT0` off, so GPU addresses are plain MC addresses
(`FB_LOCATION.BASE<<24 + offset`). No GART or page tables are needed for M2.

## M2b: SDMA and system memory

Source: [`polaris_sdma.inc`](baremetal/drivers/amd_polaris10/polaris_sdma.inc). It runs right after M2 passes.

1. **Sysmem pool**: the loader allocates 8 MiB (`EfiLoaderData`) before `ExitBootServices`. It is identity-mapped WB for the CPU (`pol_sys_pa`).
2. **SDMA0** (`sdma_v3_0_start`): the Polaris10 golden registers, a 4 KiB ring in VRAM, rptr writeback, and doorbell `0x1E0` through BAR2 (with an MMIO `RB_WPTR` fallback). A `WRITE_LINEAR` self-test runs first.
3. **GPU view of the pool**: the driver tries a VM context-0 GART first (flat table, `VALID|SYSTEM|SNOOPED|R|W`, identity range). If the first copy does not match, it falls back to the **AGP aperture** (`AGP_BASE=BOT=0`, so MC address == physical address) and `pol_sys_clflush=1`.
4. **`pol_sdma_copy(dst, src, bytes)`**: this is the HAL `dma_copy`. It splits the copy into `COPY_LINEAR` chunks of at most `0x3fffe0` bytes, up to 64 per batch, and waits on a `FENCE` in VRAM after each batch. In clflush mode it flushes both sysmem ranges before the copy and the destination again after it.
5. **Checks**: 1 MiB sysmem→VRAM, 1 MiB VRAM→sysmem, then the M2 kernel with its V# pointing into sysmem.

Expected log on this board:

```
M2b SDMA0 ring alive (WRITE_LINEAR) via doorbell 0x1E0
M2b GART ctx0 snooped identity map, sysmem pool PA=...73B0E000 ...
M2b sysmem->VRAM MISMATCH dword=0 got=...69329800        <- GART reads the wrong data (open issue)
GART PTE[0] lo=...73B0E067 hi=0 VRAM@PA=...
M2b fallback: AGP identity aperture (not snooped) + CPU clflush
M2b SDMA sysmem->VRAM 1 MiB OK last=...12D6864F
M2b SDMA VRAM->sysmem 1 MiB OK first=...5A5A0000
M2b sysmem mode: AGP aperture + clflush (non-snooped)
*** M2b PASS: SDMA sysmem<->VRAM + compute->sysmem (256/256) *** out[255]=22FD
```

## Build and boot (Linux host)

```sh
sudo apt install nasm make zstd llvm        # llvm only for the ISA check
cd 00-engine
python3 tools/check_polaris.py isa                       # gfx803 encodings vs llvm-mc
python3 tools/check_polaris.py regs --linux /usr/src/linux-source-*   # offsets/masks vs amdgpu headers
make TARGET=amd-polaris10                                # -> bin/BOOTX64.EFI
```

Firmware is read from `/lib/firmware/amdgpu` (`.bin`, `.bin.zst` or `.bin.xz`).
To use another directory, pass `AMD_FW_DIR=/path`.

Boot the image on the RX 580 machine:

1. Copy `bin/BOOTX64.EFI` to a FAT32 USB stick as `EFI/BOOT/BOOTX64.EFI`.
2. In the firmware setup, turn off CSM (the card has to come up through its **UEFI GOP**) and turn off Secure Boot. Above-4G decoding can stay on or off.
3. Boot the stick. Output goes to the screen and to COM1 at 115200 baud. Type `gpu` at the `m0>` prompt to run the probe again.

On success the log ends with:

```
SMC_PC=...2A44 SMC_CLK0=...1000000 SMU_FIRMWARE=...30006
SMC: uploading polaris10_k_smc.bin (P20 kicker)
SMU_STATUS=...3
SMC started PC=...39834 FW_FLAGS=...1
SMU soft_regs_start=...3FA24
SMU_DRAM_ADDR resp=...1
SMU TOC entries=...9 TOC MC=...F4012D0000
LoadUcodes resp=...1 UcodeLoadStatus=...5FE
M2 SMU loaded ucodes, RLC restarted, MEC enabled. MEC ver=...2C1
M2 HQD ME1/P0/Q0 VMID0 CP_HQD_ACTIVE=1
M2 Launching 256-thread gfx803 kernel on REAL Polaris (ZERO LINUX) PM4 dwords=...
M2 RELEASE_MEM fence signaled rptr=...
*** M2 PASS: 256/256 gfx803 THREADS VERIFIED ON POLARIS (ZERO LINUX!) *** out[0]=1000 out[255]=12FD
```

## Reading a failure (`POLARIS M2 ERR step=N`)

| step | Meaning | First thing to check |
|---|---|---|
| 1 | `MC_VM_FB_LOCATION` reads `0xffffffff`, or `CONFIG_MEMSIZE` is 0 | BAR5 not decoded: PCI_CMD, BAR5 address and length in the log |
| 2 | BAR0 too small for GOP fb + 16 MiB | BAR0 `len=`; turn on Above-4G / ReBAR |
| 3 | BAR0 offset does not match the VRAM offset | `HDP_NONSURFACE_BASE` was programmed by the VBIOS; the window needs an offset |
| 4 | SMC did not start (`SMU_STATUS` without PASS, or `FW_FLAGS.INTERRUPTS_ENABLED` never set) | Wrong SMC image for `SMU_SEL`/revision, or the image is truncated |
| 5 | `soft_regs_start=0`, a bad firmware header, or `UcodeLoadStatus` missing bits | Missing bit = that image (`0x400` RLC, `0x40` MEC, `0x8/0x10/0x20` CE/PFP/ME, `0x2/0x4` SDMA); check the TOC MC address is in VRAM |
| 6 | HQD stuck active, or `CP_HQD_ACTIVE` never reads 1 | MEC not running: `CP_MEC_CNTL`, RLC state |
| 8 | Fence timeout (registers are dumped) | `PQ_RPTR == PQ_WPTR`: the CP consumed the PM4, so check the kernel/V#. `PQ_RPTR = 0` with `DB_CONTROL` HIT: the MEC is not running its microcode (step 5) |
| 9 | Wrong `out[]` | ISA encoding or V# `dword3` (`0x27fac`) |
| 10 | SDMA0 self-test timed out on both the doorbell and MMIO `RB_WPTR` | `SDMA F32_CNTL` (HALT bit), `STATUS`, `RPTR/WPTR`, SDMA bits in `UcodeLoadStatus` |
| 12 | No sysmem pool below the FB MC range | `pol_sys_pa` in the log; the loader's `AllocatePages` |
| 13 / 14 | Copy mismatch or SDMA fence timeout | `VM ctx0 FAULT_STATUS/ADDR`, the mode line, the `GART PTE[0]` dump |
| 15 | Compute to sysmem failed | Same as 8/9, with the V# base in sysmem |

## What hardware bring-up showed

1. **Direct microcode load does not work on Polaris.** The `RLC_GPM_UCODE_ADDR/DATA` and `CP_MEC_ME1_UCODE_ADDR/DATA` writes are silently dropped: readback is 0/8 and the queue never advances (`PQ_RPTR=0`). That is why amdgpu forces `AMDGPU_FW_LOAD_SMU` for Polaris. The driver now loads through the SMU only.
2. **The SMC firmware is not left running by the GOP**, so the driver uploads and starts it itself, and the card is in protection mode (`SMU_FIRMWARE=0x30006`).
3. **The MEC needs the doorbell.** MMIO `CP_HQD_PQ_WPTR` and the wptr-poll slot alone did not wake the queue. The BAR2 doorbell did.
4. **The firmware may not report BAR2/BAR5 sizes** in the UEFI PCI list. `pol_fixup_bar_lengths` assumes 2 MiB and 256 KiB.
5. **No AVX is required.** `setup_cpu` turns on AVX only when it is present (tested on a Pentium G4400).
6. `CP_MEC_ME1_HEADER_DUMP` reads `DEADBEEF` even when the MEC runs correctly, so it is not a health signal on Polaris.
7. **AGP aperture accesses are not snooped.** The routing is correct (data matches after `WBINVD`), but the GPU misses dirty CPU lines, and the CPU keeps stale lines after GPU writes. The current mode therefore uses `clflush`.
8. **The context-0 GART is open.** The PTE reads back correctly, there is no protection fault, and yet SDMA reads a constant (`0x69329800`) that is neither the pool data nor VRAM at that offset. Suspects: the VBIOS left `SYSTEM_APERTURE_LOW=HIGH=0`, `VM_L2` state, or the snoop/system path in BIF. A working snooped GART would make sysmem truly coherent and remove the `clflush`.

## Next milestones

- **M2c**: fix the snooped GART (see finding 8), then fill the HAL vtable (`alloc`, `dma_copy`, `submit_compute`, `wait_u64`, `fill_launch`) on top of `pol_alloc` / `pol_sdma_copy` / `pol_submit_compute`.
- **M3**: `kernels/gfx803/` decode pack (`k_embed`, `k_rmsnorm`, `k_gemv_q8`, `k_rope`, `k_attn`, `k_swiglu`, `k_argmax`), plus the QWEN35 bridge for the HUD.
