# 04 · Ring -1 Kernel Surgeon — arm64 port

Status: **milestone 1 complete (wave 3k)** — the boot-environment proof for
the ARM64 counterpart of the x86 AMD-SVM hypervisor.

## What the x86 original is

A bare-metal Type-1 AMD SVM hypervisor ("Ring -1"): unmodified Linux runs at
Ring 0 while `.#VMEXIT` traps into the hypervisor (VMCB control blocks,
VMRUN-style resume, NPT isolation, LAPIC SMP up to 24 cores, a
MiniCPM5-2B Q4_K_M live-patching engine).

## SVM → EL2 concept map (port design)

| x86 AMD SVM | ARM64 equivalent | status |
|---|---|---|
| Ring -1 (host mode) | EL2 (hypervisor) | M1: trap round-trip proven at EL1; EL2 entry = M2 |
| VMCB control block | per-vCPU context saved at EL2 | M2 |
| VMRUN (guest entry) | `ERET` to EL1 with ELR_EL1/SPSR_EL1 | M2 |
| `.#VMEXIT` | exception trap to EL2 (sync/IRQ/FIQ/SError vectors) | M1: vector + ESR decode + ERET skeleton proven at EL1 |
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

## Milestone 2 plan

EL2 entry (investigate `-machine virt` boot-EL options / firmware path /
the HVCEN–SMD unlock chain), VBAR_EL2 + SP_el2 + HCR_EL2 setup, guest
entry/exit (ERET/ELR/SPSR), stage-2 skeleton, then PSCI CPU_ON SMP.

## Build

```bash
make -C 04-ring1-kernel-surgeon/arm64         # kernel.elf (ISA=v80 default)
make -C 04-ring1-kernel-surgeon/arm64 verify  # both-CPU check
make -C 04-ring1-kernel-surgeon/arm64 run     # serial on stdout
```
