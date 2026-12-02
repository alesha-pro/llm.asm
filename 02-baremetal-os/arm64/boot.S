/* ======================================================================
 * Hardware-boot trampoline: runs on reset, no MMU, no bootloader.
 * QEMU virt -kernel loads the image at 0x40080000 and enters at _start.
 * qemu-system-aarch64 -M virt passes no magic to a flat image (x0 = 0).
 * ====================================================================== */
.globl _start
.section .text

/* ----- exception vector table (16 slots x 128 bytes = 2 KiB) ----- */
.align 11
vector_table:
    /* AArch64 vectors: 16 slots x 128B (VBAR-aligned). Only the
       current-EL-with-SPx IRQ slot (offset 0x280) has a real handler;
       everything else panics. */
    .org    vector_table + 0x000
    b       .panic                            /* 0x000 sync,   EL1 SP0 */
    .org    vector_table + 0x080
    b       .panic                            /* 0x080 IRQ,    EL1 SP0 */
    .org    vector_table + 0x100
    b       .panic                            /* 0x100 FIQ,    EL1 SP0 */
    .org    vector_table + 0x180
    b       .panic                            /* 0x180 SError, EL1 SP0 */
    .org    vector_table + 0x200
    b       .panic                            /* 0x200 sync,   EL1 SPx */
    .org    vector_table + 0x280
    b       irq_handler                       /* 0x280 IRQ,    EL1 SPx */
    .org    vector_table + 0x300
    b       .panic                            /* 0x300 FIQ,    EL1 SPx */
    .org    vector_table + 0x380
    b       .panic                            /* 0x380 SError, EL1 SPx */
    .org    vector_table + 0x400
    b       .panic                            /* 0x400 sync,   lower EL A64 */
    .org    vector_table + 0x480
    b       .panic                            /* 0x480 IRQ,    lower EL A64 */
    .org    vector_table + 0x500
    b       .panic                            /* 0x500 FIQ,    lower EL A64 */
    .org    vector_table + 0x580
    b       .panic                            /* 0x580 SError, lower EL A64 */
    .org    vector_table + 0x600
    b       .panic                            /* 0x600 sync,   lower EL A32 */
    .org    vector_table + 0x680
    b       .panic                            /* 0x680 IRQ,    lower EL A32 */
    .org    vector_table + 0x700
    b       .panic                            /* 0x700 FIQ,    lower EL A32 */
    .org    vector_table + 0x780
    b       .panic                            /* 0x780 SError, lower EL A32 */
    .org    vector_table + 0x800

/* panic handler — prints fault info and waits forever */
.panic:
    /* save ESR and FAR on the kernel stack */
    mrs     x0, ESR_EL1
    str     x0, [sp, #-16]!
    mrs     x1, FAR_EL1
    str     x1, [sp, #8]
    /* print "[PANIC] ESR= " */
    adrp    x0, msg_panic
    add     x0, x0, :lo12:msg_panic
    bl      write_cstr_raw
    /* print ESR */
    ldr     x0, [sp]
    bl      print_u64_raw
    /* print " FAR= " */
    adrp    x0, msg_far
    add     x0, x0, :lo12:msg_far
    bl      write_cstr_raw
    /* print FAR */
    ldr     x0, [sp, #8]
    bl      print_u64_raw
    /* newline */
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    wfe
    b       .panic_idle
.panic_idle:
    wfe
    b       .panic_idle

/* ----- stack: 64 KiB, top-down ----- */
.section .bss
    .align 16
stack_start:
    .fill   0x10000, 1, 0
stack_end:
    .align 16
pagetab_pgd:
    .space  4096
pagetab_l1:
    .space  4096
    .section .text

_start:
    /* stack */
    ldr     x1, =stack_end
    mov     sp, x1

    /* zero .bss */
    ldr     x0, =bss_start
    ldr     x1, =bss_end
    mov     x2, #0
.bss_loop:
    cmp     x0, x1
    b.ge    1f
    str     x2, [x0], #8
    b       .bss_loop
1:

    /* ===- 4-level page tables (identity map) === */
    /* L1[0] = 1GB page at 0x00000000 (covers UART 0x09000000) */
    ldr     x0, =pagetab_l1
    mov     x1, #0x44
    str     x1, [x0]
    /* L1[1] = 1GB page at 0x40000000 (covers RAM + kernel) */
    ldr     x0, =pagetab_l1
    add     x0, x0, #8
    mov     x1, #0x40000
    add     x1, x1, #0x44
    str     x1, [x0]
    /* PGD[0] = L1 table | Table (0x03) */
    ldr     x0, =pagetab_pgd
    ldr     x1, =pagetab_l1
    orr     x1, x1, #0x03
    str     x1, [x0]

    /* MMU setup */
    ldr     x0, =0x100404000F00
    msr     MAIR_EL1, x0
    ldr     x0, =0x81000000
    msr     TCR_EL1, x0
    ldr     x0, =pagetab_pgd
    msr     TTBR0_EL1, x0
    ldr     x0, =0x1000
    msr     SCTLR_EL1, x0

    /* enable FP/NEON at EL1 (CPACR_EL1.FPEN=0b11; reset default traps: EC=0x07) */
    mov     x0, #(3 << 20)
    msr     CPACR_EL1, x0
    isb

    /* set exception vector table */
    ldr     x0, =vector_table
    msr     VBAR_EL1, x0

    /* kernel handoff */
    bl      kernel_main
    /* kernel never returns — idle forever */
    wfe
    b       .idle
.idle:
    wfe
    b       .idle
