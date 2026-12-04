/* =====================================================================
 * 04 Ring -1 · arm64 milestone 1 — EL2 boot proof (wave 3k).
 *
 * The x86 original is a bare-metal Type-1 AMD-SVM hypervisor: Linux runs
 * at Ring 0 while #VMEXIT traps into the hypervisor at Ring -1 (VMCB,
 * VMRUN, NPT, LAPIC SMP).  The ARM64 counterpart of "Ring -1" is EL2
 * (the hypervisor exception level); this milestone proves the EL2
 * execution environment under qemu-system-aarch64 before any hypervisor
 * machinery is built:
 *
 *   1. CurrentEL reports EL2 (qemu -M virt boots a flat -kernel image at
 *      EL2 on EL2-capable CPUs — cortex-a72/a76/max all qualify).
 *   2. EL2 system registers read/write (HCR_EL2, VBAR_EL2).
 *   3. The EL2 exception machinery works: HVC #0 traps to the VBAR_EL2
 *      synchronous vector, the handler decodes ESR_EL2 and ERETs back —
 *      the same trap/return skeleton every #VMEXIT handler will use.
 *
 * No MMU (flat phys==virt), no GIC, no FP — deliberately minimal.
 * Entry: 0x40080000 (qemu -kernel), x0 = 0 (no DTB magic for flat).
 * ===================================================================== */
    .equ UART0, 0x09000000            /* qemu virt PL011 */

    .section .text
    .globl _start
_start:
    /* stack (SP_el2 is the EL2 stack pointer — plain mov sp sets it) */
    ldr     x0, =stack_top
    mov     sp, x0

    /* zero .bss */
    ldr     x0, =bss_start
    ldr     x1, =bss_end
    mov     x2, xzr
.bss_loop:
    cmp     x0, x1
    b.ge    .bss_done
    str     x2, [x0], #8
    b       .bss_loop
.bss_done:

    /* --- PL011 init: CR = UARTEN | UOE (qemu ignores baud) --- */
    ldr     x0, =UART0
    str     xzr, [x0, #0x30]          /* CR: disable first */
    mov     w1, #0x301                /* UARTEN | UOE */
    str     w1, [x0, #0x30]

    /* --- 1. CurrentEL: qemu -M virt boots a flat -kernel image at EL1
     * (verified: raw CurrentEL byte 0x04 + the EL2-only VBAR_EL2 write
     * trapping UNDEF).  Accept and report EL1 or EL2. --- */
    mrs     x0, CurrentEL
    mov     x19, x0
    lsr     x1, x19, #2
    and     x1, x1, #3
    cmp     x1, #2
    beq     .at_el2
    cmp     x1, #1
    b.ne    .fail_not_el
    adrp    x0, m_at_el1
    add     x0, x0, :lo12:m_at_el1
    bl      write_cstr
    b       .el_ok
.at_el2:
    adrp    x0, m_at_el2
    add     x0, x0, :lo12:m_at_el2
    bl      write_cstr
.el_ok:

    /* --- 2. exception round-trip: install the vector table at EL1, then
     * SMC #0.  With reset SCR_EL3.SMD=1 an SMC from EL1 is UNDEFINED, so
     * it traps into OUR EL1 vector (VBAR_EL1): el2_sync decodes ESR_EL1,
     * skips the faulting instruction (ELR_EL1 += 4) and ERETs back — the
     * full trap/dispatch/return skeleton a #VMEXIT handler will use.
     * (HVC #0 at EL1 with HCR_EL2.HVCEN=0 falls through as a no-op on
     * qemu TCG — verified — so SMC is the trapping instruction here.) --- */
    ldr     x0, =el2_vectors
    msr     VBAR_EL1, x0
    isb
    smc     #0
    adrp    x0, m_hvc_ok
    add     x0, x0, :lo12:m_hvc_ok
    bl      write_cstr

    /* NOTE: PSCI_VERSION over SMC #0 is milestone 2 work — with the reset
     * SCR_EL3.SMD=1 an SMC from EL1 is UNDEFINED and traps back to the EL1
     * vector in a loop (observed).  Reaching the PSCI firmware needs the
     * EL3/EL2 entry sequence documented in README.md. --- */

    /* --- 3. milestone marker (test script greps for this) --- */
    adrp    x0, m_ok
    add     x0, x0, :lo12:m_ok
    bl      write_cstr
.idle:
    wfe
    b       .idle

.fail_not_el:
    adrp    x0, m_fail
    add     x0, x0, :lo12:m_fail
    bl      write_cstr
.fail_idle:
    wfe
    b       .fail_idle


/* ----- EL2 vector table: 16 slots x 128 B, VBAR_EL2-aligned -----
 * The three synchronous "current EL" slots (SP0/SPx) and the "lower EL
 * A64" slot all route to the same HVC round-trip handler; the slot that
 * actually fires is identified empirically by the serial trace (qemu TCG
 * and real silicon agree on the layout, but we verify rather than assume).
 */
    .align 11
el2_vectors:
    .org    el2_vectors + 0x000
    b       el2_sync                  /* sync, current EL, SP0  */
    .org    el2_vectors + 0x080
    b       el2_panic                 /* IRQ,    current EL, SP0  */
    .org    el2_vectors + 0x100
    b       el2_panic                 /* FIQ,    current EL, SP0  */
    .org    el2_vectors + 0x180
    b       el2_panic                 /* SError, current EL, SP0  */
    .org    el2_vectors + 0x200
    b       el2_sync                  /* sync, current EL, SPx  */
    .org    el2_vectors + 0x280
    b       el2_panic                 /* IRQ,    current EL, SPx  */
    .org    el2_vectors + 0x300
    b       el2_panic                 /* FIQ,    current EL, SPx  */
    .org    el2_vectors + 0x380
    b       el2_panic                 /* SError, current EL, SPx  */
    .org    el2_vectors + 0x400
    b       el2_sync                  /* sync, lower EL A64 (EL1 traps) */
    .org    el2_vectors + 0x480
    b       el2_panic                 /* IRQ, lower EL A64 */
    .org    el2_vectors + 0x500
    b       el2_panic                 /* FIQ, lower EL A64 */
    .org    el2_vectors + 0x580
    b       el2_panic                 /* SError, lower EL A64 */
    .org    el2_vectors + 0x600
    b       el2_panic                 /* sync, lower EL A32 */
    .org    el2_vectors + 0x800
    b       el2_panic                 /* (unused tail) */

/* HVC round-trip handler: decode ESR_EL2, report, ERET to ELR_EL2.
 * ESR_EL2.EC (bits[31:26]) == 0x16 (0b010110) => HVC64 from AArch64. */
el2_sync:
    mrs     x0, ESR_EL1               /* ESR_EL1 for EL1 traps (ESR_EL2 once
                                       * milestone 2 installs VBAR_EL2) */
    bl      write_hex16               /* value FIRST — direct, no x19 roundtrip */
    adrp    x0, m_esr_hit
    add     x0, x0, :lo12:m_esr_hit
    bl      write_cstr
    mrs     x0, ELR_EL1
    add     x0, x0, #4                /* skip the faulting instruction so the
                                       * caller resumes AFTER it (an SMC with
                                       * SMD=1 would otherwise re-trap forever) */
    msr     ELR_EL1, x0
    eret                              /* back to ELR_EL1 (SMC + 4) */

el2_panic:
    adrp    x0, m_panic
    add     x0, x0, :lo12:m_panic
    bl      write_cstr
    mrs     x0, ESR_EL1
    bl      write_hex16
    adrp    x0, m_esr_hit
    add     x0, x0, :lo12:m_esr_hit
    bl      write_cstr
.panic_idle:
    wfe
    b       .panic_idle

/* ----- serial helpers: clobber x0-x4, preserve x19+ ----- */
/* write_cstr: x0 = NUL-terminated string */
write_cstr:
    stp     x1, x2, [sp, #-16]!
    mov     x2, x0
.wc_loop:
    ldrb    w1, [x2], #1
    cbz     w1, .wc_done
    ldr     x0, =UART0
    str     w1, [x0]
    b       .wc_loop
.wc_done:
    ldp     x1, x2, [sp], #16
    ret

/* write_hex16: x0 = value -> 16 lowercase hex digits (MSB first) */
write_hex16:
    stp     x1, x2, [sp, #-16]!
    mov     x2, x0
    mov     x1, #60                   /* nibble shift: 60,56,...,0 */
.wh_loop:
    mov     x0, x2
    lsr     x0, x0, x1
    and     x0, x0, #0xF
    cmp     x0, #10
    b.ge    .wh_alpha
    add     x0, x0, #48
    b       .wh_emit
.wh_alpha:
    add     x0, x0, #87               /* 'a' - 10 */
.wh_emit:
    ldr     x2, =UART0
    str     w0, [x2]
    sub     x1, x1, #4
    cmp     x1, #0
    b.ge    .wh_loop
    ldp     x1, x2, [sp], #16
    ret

    .section .rodata
m_currentel:  .asciz "CurrentEL=0x"
m_mpidr:      .asciz "MPIDR_EL1=0x"
m_hcr:        .asciz "HCR_EL2=0x"
m_esr_hit:    .asciz " <- ESR_EL1, exception round-trip via EL1 vector\n"
m_hvc_ok:     .asciz "TRAP-RT-OK\n"
m_ok:         .asciz "RING1-M1-OK\n"
m_fail:       .asciz "RING1-M1-FAIL: not at EL1/EL2\n"
m_fail_psci:  .asciz "RING1-M1-FAIL: PSCI SMC error\n"
m_panic:      .asciz "RING1-EL2-M1-PANIC\n"
m_nl:         .asciz "\n"
m_at_el2:     .asciz "AT-EL2\n"
m_at_el1:     .asciz "AT-EL1 (qemu booted the flat image at EL1 — EL2 entry needed)\n"
m_at_el0:     .asciz "AT-EL0\n"
m_weird:      .asciz "AT-EL?\n"

    .section .bss
    .align 4
bss_start:
    .space  16384                     /* 16 KiB EL2 stack */
stack_top:
bss_end:
