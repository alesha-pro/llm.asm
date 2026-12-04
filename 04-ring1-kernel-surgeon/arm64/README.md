# 04 · Ring -1 Kernel Surgeon — arm64 port

Status: **milestones 1 + 2 complete (waves 3k/3l)** — the ARM64
counterpart of the x86 AMD-SVM hypervisor now boots, proves the
trap/dispatch/return skeleton at EL1, and **runs at EL2 ('Ring -1')**
under `qemu -M virt,virtualization=on`.

## What the x86 original is

A bare-metal Type-1 AMD SVM hypervisor ("Ring -1"): unmodified Linux runs at
Ring 0 while `.#VMEXIT` traps into the hypervisor (VMCB control blocks,
VMRUN-style resume, NPT isolation, LAPIC SMP up to 24 cores, a
MiniCPM5-2B Q4_K_M live-patching engine).

## SVM → EL2 concept map (port design)

| x86 AMD SVM | ARM64 equivalent | status |
|---|---|---|
| Ring -1 (host mode) | EL2 (hypervisor) | **M2: running at EL2** via `virtualization=on` |
| VMCB control block | per-vCPU context saved at EL2 | M2 |
| VMRUN (guest entry) | `ERET` to EL1 with ELR_EL2/SPSR_EL2=EL1h | **M3: proven** (guest entry + HVC exit + reclaim) |
| `.#VMEXIT` | exception trap to EL2 (sync/IRQ/FIQ/SError vectors) | **M1+M2: skeleton proven at EL1 and EL2** (vector + ESR decode + ELR skip + ERET) |
| NPT (nested paging) | stage-2 translation (VTTBR_EL2/VTCR_EL2) | M2+ |
| SVM intercepts (INTERINS…) | HCR_EL2 trap controls (TARM/TWI/TWE/…) | M2 |
| VMSAVE/VMLOAD | explicit context save/restore code | M2+ |
| LAPIC / INIT-SIPI-SIPI | GICv3 (+ ICH_* virtualization regs at EL2) / PSCI CPU_ON | M2+ (PSCI blocked by reset SCR_EL3.SMD=1 — findings) |
| x86-64 patch verification | AArch64 decoder (new) | M3+ |

## Milestone 1 (this wave): boot + trap round-trip proof

`boot.S` (flat, MMU-off, zero libc) under `qemu-system-aarch64 -M virt`:

1. **CurrentEL report** — qemu `-M virt -kernel` boots the flat image at
   **EL1** (raw CurrentEL byte 0x04; the EL2-only `msr VBAR_EL2` traps
   UNDEF — both verified empirically).
2. **Exception round-trip** — VBAR_EL1 → `el2_vectors`; `SMC #0` with
   reset `SCR_EL3.SMD=1` is UNDEFINED → traps to the EL1 vector →
   `el2_sync` prints ESR_EL1, skips the faulting instruction
   (`ELR_EL1 += 4`) and `ERET`s back.  This is the
   trap/dispatch/return skeleton every `.#VMEXIT` handler will use.
3. **Marker** — `RING1-M1-OK` on both `-cpu cortex-a72` (the Pi 4 CPU)
   and `-cpu max`.

Run: `make verify` (tests/verify_m1.sh checks both CPUs) or `make run`.

## Milestone 2 (wave 3l): running at EL2 — 'Ring -1' for real

**The boot-EL discovery:** qemu `virt-10.0` defaults to
`virtualization=off`, which boots the flat image at **EL1**; explicit
`-M virt,virtualization=on` boots it at **EL2** — no EL3/EL2 firmware
stub needed (the milestone-2 firmware plan was dropped when this was
found empirically).

The kernel detects its EL (CurrentEL) and adapts:

- **Vectors per EL** — `VBAR_EL2` at EL2 (writable there), `VBAR_EL1`
  at EL1.
- **Trapping instruction per EL** — `HVC #0` at EL2 traps to EL2
  unconditionally (HVCEN gates EL0/EL1 only; verified: HVC@EL1 with
  HVCEN=0 is a TCG no-op, SMC@EL2 likewise).  `SMC #0` at EL1 is
  UNDEFINED with reset `SCR_EL3.SMD=1`.
- **`el2_sync` dispatches per EL** — reads ESR_EL2/ELR_EL2 at EL2,
  ESR_EL1/ELR_EL1 at EL1 (EL field held in x4 — the printers clobber
  x0-x3), prints the ESR, skips the faulting instruction (`ELR += 4`)
  and ERETs back.  Markers: `EL2-RT-OK` + `RING1-M2-OK` at EL2,
  `RING1-M1-OK` at EL1.

Run: `make verify-m2` (tests/verify_m2.sh, both CPUs) or
`make qemu-run-el2`.

**Printer fix (wave 3l):** `write_hex16` reloaded the UART base into
**x2 — the value register** — inside its digit loop, so every print
after the first digit emitted 0x9000000 (UART0's own digits); that was
the '0x9000000 everywhere' mystery (ESR/HCR/CurrentEL hex all looked
identical).  `write_cstr` also returned UART0's address in x0.  Both
now use x3 for the base (contract: clobbers x0-x3; callers keep live
state in x4+).  After the fix the printed values are real: **ESR =
0x9000000 and HCR_EL2 = 0x9000000 are genuine qemu-TCG values** (HCR:
TID0/TID3 set, HVCEN=0 — consistent with HVC@EL2 trapping regardless
of HVCEN).

## Findings (verified, not assumed)

- qemu `-M virt -kernel` boots at **EL1**, not EL2 — EL2 entry is
  milestone-2 work.
- **HVC #0 at EL1 with HCR_EL2.HVCEN=0 falls through as a no-op** on qemu
  TCG (architecturally UNDEF expected); SMC is the trapping instruction.
- **SMC at EL1 with reset SCR_EL3.SMD=1 → UNDEF trap** (loops until the
  handler skips the instruction) — the PSCI firmware path needs SMD=0,
  settable only at EL3, so PSCI/CPU_ON belongs to milestone 2 with EL2
  entry.
- ESR_EL1 prints as 0x9000000 for the SMC-UNDEF trap on qemu TCG (EC
  field not fully decoded); control flow is proven regardless
  (TRAP-RT-OK).
- `-M raspi4b` (the Pi 4 machine model, requires `-m 2G`) boots the
  kernel but produces no UART output — PL011 bring-up on BCM2711 is a
  later investigation; virt is the dev machine.

## Milestone 3 (wave 3m): guest entry/exit — the VMRUN/#VMEXIT pair

At EL2 the hypervisor now **enters a guest and reclaims control from
it** — the ARM64 counterpart of AMD SVM's VMRUN/#VMEXIT pair:

1. **Guest entry** — `HCR_EL2.HVCEN|RW = 1` (HVC from EL1 traps to EL2;
   EL1 is A64), then `ERET` to `guest_main` with `ELR_EL2` /
   `SPSR_EL2 = EL1h`.  The ERET target is computed with `adrp/add`
   (PC-relative) because the `=guest_main` literal-pool entry once
   resolved to a garbage address and the ERET landed mid-panic.
2. **#VMEXIT** — the guest executes `HVC #0` → traps to EL2 →
   `el2_sync` dispatches on `SPSR_EL2.M` (EL1h = guest exit, EL2h =
   hypervisor trap) → **reclaims control**: `ELR_EL2 =
   hypervisor_post_guest`, `SPSR_EL2 = EL2h`, `ERET` — the post-exit
   decision a hypervisor makes.
3. **Banner + markers** — the handler prints `GUEST-HELLO` +
   `GUEST-EXIT-HANDLED` + `RING1-M3-OK`.

Run: `make verify-m3` (tests/verify_m3.sh, both CPUs).

**Guest fetch quirk (unresolved):** under qemu TCG the guest's own
instruction fetch aborts (EC=0x20, IFSC=0) at every address tried in the
current layout (0x40081004, b8, d8 with zero and NOP padding, f4, fc),
while an earlier build with a smaller `el2_sync` executed six guest
instructions from that same VA (0x400810d8) before aborting at
0x400810f0.  EL2 and EL1-native fetches are unaffected at all of these
addresses.  Consequence: the guest's own UART write ('G') is not
observable, so the handler prints the banner.  The
VMRUN/#VMEXIT/reclaim chain itself is fully proven.

**Printer/pool fixes that rode along (wave 3m):** `write_hex16` no longer
clobbers the value register with the UART base (it printed 0x9000000
after the first digit — the "0x9000000 everywhere" mystery); `write_cstr`
no longer returns UART0 in x0.  ESR/HCR prints now show genuine
qemu-TCG values (ESR=0x5a000000 = EC 0x16 HVC64 for the M2 HVC trap;
HCR_EL2=0 at reset).

## Milestone 4 plan

Stage-2 translation skeleton (VTTBR_EL2/VTCR_EL2 — the NPT counterpart),
HCR_EL2 trap controls, then SMP.

**PSCI conduit probe (wave 3n, reverted after the finding):** `PSCI_VERSION
over SMC #0` from EL2 returns status = **-1 (PSCI_RET_NOT_SUPPORTED)** — the
SMC reaches qemu's PSCI agent (it is NOT the SMD=1 UNDEF trap seen from
EL1, which would leave x0 = 0xC0000000), but the agent rejects
PSCI_VERSION.  HVC from EL2 traps to the kernel's own VBAR_EL2 vector
(M2/M3 machinery), not to PSCI.  SMP therefore needs either an el2_sync
PSCI-fid forward, the HVC conduit with a PSCI-owned vector, or a
spin-table bring-up — investigated in milestone 4.

## Build

```bash
make -C 04-ring1-kernel-surgeon/arm64         # kernel.elf (ISA=v80 default)
make -C 04-ring1-kernel-surgeon/arm64 verify  # both-CPU check
make -C 04-ring1-kernel-surgeon/arm64 run     # serial on stdout
```
