# AMD RDNA3 (`gfx1100`) bare-metal driver package

Selected by `-DGPU_TARGET_RDNA3` (`../../gpu_profile.inc`) from
`targets/amd-rdna3.mk`. Included once from `loader.asm`; the base never names
this directory except through that flag. See `../template/README.md` for the
HAL contract and `../../../PORTING_GPU.md` for the porting order.

## What is here

| File | Role |
|---|---|
| `driver.inc` | The package's include order and the `fw_sections` contract stub |
| `pci_ids.inc` | `gpu_pci_id_table` entries for the gfx1100/gfx1101/gfx1102/gfx1103 SKUs |
| `rdna3_regs.inc` | MMIO offsets, GMC/aperture, MQD/HQD dwords, AQL packet offsets |
| `rdna3_strings.inc` | Probe output strings |
| `rdna3_access.inc` | `rd_reg_read`/`rd_reg_write` resolvers, the `RLOAD`/`RSTORE`/`RRMW` macros, VRAM read/write over the BAR0 aperture with the MM-window tail, HDP flush, doorbell write, `rd_ip_base_{set,get}` |
| `rdna3_discovery.inc` | IP discovery table from VRAM: TMR location, per-die IP records, `rd_ip_base[]` |
| `rdna3_gmc.inc` | VMID 0 gfxhub + mmhub system aperture |
| `rdna3_probe.inc` | `gpu_probe`, VRAM sizing, the smoke-test tail |
| `rdna3_queue.inc` | v11 MQD image, HQD load, doorbell aperture, AQL ring |
| `rdna3_smoke.inc` | The compute smoke kernel and `rd_smoke_run()` |
| `rdna3_hal.inc` | The 8 HAL entry points |

## Why the kernel object lives in `kernels/gfx1100/`

`rdna3_smoke.inc` used to carry its own copy of everything needed to build a
dispatchable kernel: a hand-written kernel descriptor plus nine literal
machine-code words. That duplicated `../../../kernels/gfx1100/rdna3.inc`, which
already had both, and the copy was the worse of the two.

**The descriptor was the wrong layout.** The driver wrote the legacy 256-byte
HSAIL `amd_kernel_code_t`. gfx1100 consumes the modern 64-byte descriptor, so
under the layout the CP actually reads those words landed in different fields:

| written | intended | field it actually hit | value the CP saw |
|---|---|---|---|
| `dd 1` | version major | `group_segment_fixed_size` | LDS = 1 |
| `dd 2` | version minor | `private_segment_fixed_size` | private = 2 |
| `dw 1`, `dw 11` | machine kind, version | `kernarg_segment_byte_size` | `0x000b0001` |
| `KCS_RSRC1_WAVE32_8VGPR` | `compute_pgm_rsrc1` | same field | `0x000c0000` |

`rsrc1 = 0x000c0000` is missing `0xE0AC0000`: DX10 clamp, denorms, IEEE, WGP
mode, MEM_ORDERED and FWD_PROGRESS. `llvm-mc -mcpu=gfx1100` emits
`0xE0AC0000` for the same kernel, and `RSRC1_GFX11(8)` computes exactly that.
`rsrc2 = 0x84` and `kernel_code_properties = 0x0408` did agree with the modern
layout, which is what let the mistake survive review — a partial match reads as
a correct one.

`AMD_KD` in `rdna3.inc` emits the layout `llvm-mc` produces and that the
silicon-measured kernels in that pack use. Its trailing `align 256` places the
code at `+0x100`, which is the `entry_byte_offset` this driver already assumed,
so `QUEUE_OFF_PROG` and the AQL `kernel_object` needed no change. What the
merged object now produces:

```
@0x00 group seg 0   @0x04 private 0   @0x08 kernarg 8   @0x10 entry offset 0x100
@0x2c rsrc3 0   @0x30 rsrc1 0xE0AC0000   @0x34 rsrc2 0x84   @0x38 props 0x0408
```

The 41 `KCS_*` / `F_KCS_*` symbols that described the legacy header were
deleted from `rdna3_regs.inc` rather than kept "for reference". A second copy
of a layout that is wrong for this GPU is not reference material; it is the
same bug waiting to be re-copied.

**What the driver kept.** The run loop in `rd_smoke_run()` has no equivalent in
the kernel pack and is the better code: upload through the VMID 0 aperture,
clear `cbuf0[0]` so the wait cannot succeed by luck, `rd_hdp_flush`, fill and
submit the AQL packet, then a *bounded* spin for the magic qword. Bounded and
hand-rolled on purpose — `driver_wait_u64` compares `>= target`, which is
meaningless against a 64-bit pattern rather than a counter.

**What the driver gave back.** The store's GLC+DLC reasoning. `rdna3.inc` only
had a GLC-only variant, and this store is the completion signal the host CPU
polls, so GLC alone is not enough: it bypasses L0 on the write-back path, while
DLC is what invalidates the L0 line. Rather than downgrade the store to match
the macro, `rdna3.inc` gained `G_STOREX_GLC_DLC`. The emitted bytes are
unchanged from the hand-written words, which is the point of the check below.

**NASM include paths.** `%include` resolves relative to the *primary* file
(`baremetal/loader.asm`), not the including file, so the path here is
`../kernels/gfx1100/rdna3.inc` — the same way `../../data.inc` reaches
`../kernels/sm86/dense/sass_sm86.inc`. `rdna3.inc` is self-contained and
defines no name the bare-metal base already used, with one exception:
`runtime.inc` used `V` as the IDT vector-number loop counter, which collides
with `rdna3.inc`'s `%define V(n)`. It is now `VEC`; it is a preprocessor-only
counter and the emitted IDT is byte-identical.

## Checking it

```sh
tests/rdna3_smoke_isa.sh        # from 00-engine/baremetal
```

Checks the merged kernel object the way the kernel pack checks its own kernels:
descriptor fields against what `llvm-mc -mcpu=gfx1100` emits, and the
instruction bytes at `entry_byte_offset` against `tests/rdna3_smoke_kernel.s`.
Against the pre-merge header this fails on four fields, which is the whole
reason it exists. `make -C 00-engine TARGET=amd-rdna3 verify-isa` runs it
together with the pack's 41-kernel check.

## Status

Linux-static is verified on an RX 7900 XTX (see `../../../kernels/gfx1100/README.md`
for measured tok/s and greedy-token parity). **This bare-metal path has never
run on silicon.** The negative path is confirmed under QEMU/OVMF with no AMD
card: the image boots and reports no RDNA3 device. Note that mainline routes
gfx11 user queues through MES (`mes_v11_0` `add_hw_queue`); this driver programs
the HQD directly, which is the open question for a first real run.
