/* smp_arm64.S -- m124: ARM64 secondary-CPU entry for the hv/ C worker pool.
 *
 * PSCI CPU_ON (r1_smp_init, smp.c) releases each secondary here with
 * x0 = context_id = the CPU index.  QEMU's arm_set_cpu_on_async_work does
 * cpu_reset + firmware reset + cpu_set_pc, so the AP lands in AArch64 at the
 * caller's exception level with SP = 0 and VBAR = 0 -- retro #282: the first
 * stp on an undefined SP faulted, and boot.S/02 both had to establish SP (and
 * VBAR, so a stray exception does not vector into unmapped address 0) before
 * the first call.  This stub mirrors 02's secondary_entry: build a per-CPU
 * stack, point VBAR at a shared all-park table, then join ap_c_entry's job
 * loop (smp.c).  The EL2 variant (VBAR_EL2) is selected by CurrentEL so the
 * same stub serves both the EL1 test and the EL2 hypervisor. */
    .section .text
    .globl secondary_entry
secondary_entry:
    mov   x19, x0                  /* tid = context_id (PSCI CPU_ON x3) */

    /* per-CPU stack: ap_stacks + (tid + 1) * 64 KiB, 16 B aligned */
    adrp  x1, ap_stacks
    add   x1, x1, :lo12:ap_stacks
    add   x0, x19, #1
    lsl   x0, x0, #16              /* (tid + 1) * 65536 */
    add   x1, x1, x0
    mov   sp, x1

    /* VBAR: EL2 -> VBAR_EL2, otherwise VBAR_EL1; every slot -> ap_park so an
     * unexpected exception is observable (a park loop) instead of fetching
     * from unmapped address 0. */
    adrp  x1, ap_vectors
    add   x1, x1, :lo12:ap_vectors
    mrs   x2, CurrentEL
    lsr   x2, x2, #2
    and   x2, x2, #3
    cmp   x2, #2
    b.ne  1f
    msr   VBAR_EL2, x1
    b     2f
1:  msr   VBAR_EL1, x1
2:  isb

    mov   x0, x19                  /* ap_c_entry(tid), defined in smp.c */
    bl    ap_c_entry
ap_park:
    b     ap_park

    .section .bss
    .balign 16
ap_stacks:
    .space 65536 * 32              /* R1_MAX_CPUS x 64 KiB AP stacks */

    .section .rodata
    .align 11                      /* 2 KiB base, matches boot.S el2_vectors */
ap_vectors:
    .rept 16                       /* 16 slots x 128 B, every one -> ap_park */
    b     ap_park
    .skip 124
    .endr
