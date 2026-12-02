/* ======================================================================
 * Hardware-boot trampoline: runs on reset, no MMU, no bootloader.
 * QEMU virt -kernel loads the image at 0x40080000 and enters at _start.
 * qemu-system-aarch64 -M virt passes no magic to a flat image (x0 = 0).
 * ====================================================================== */
.globl _start
.section .text

/* ----- exception vector table (16 entries, 32 bytes each) ----- */
.align 2048
vector_table:
    .rept 16
    b       .panic
    .space  28
    .endr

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
