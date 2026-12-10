/* ======================================================================
 * Hardware-boot trampoline: runs on reset, no MMU, no bootloader.
 * QEMU virt -kernel loads the image at 0x40080000 and enters at _start.
 * qemu-system-aarch64 -M virt passes no magic to a flat image (x0 = 0).
 * ====================================================================== */
.globl _start
.section .text

/* ----- exception vector table (16 slots x 128 bytes = 2 KiB) ----- */
.align 11
.globl vector_table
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
    /* round-95 dbg: capture the faulted SP first.  Layout from sp:
       ESR=0 FAR=8 x29=16 x22=32 x30=40 x21=48 x0=56 x19=64 x20=72 xsp=80 */
    mov     x9, sp
    str     x9, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!
    stp     x21, x0, [sp, #-16]!
    stp     x22, x30, [sp, #-16]!
    str     x29, [sp, #-16]!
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
    adrp    x0, msg_elr
    add     x0, x0, :lo12:msg_elr
    bl      write_cstr_raw
    mrs     x0, elr_el1
    bl      print_u64_raw
    /* round-95 dbg: dump fault-context registers */
    adrp    x0, msg_dbg_x19
    add     x0, x0, :lo12:msg_dbg_x19
    bl      write_cstr_raw
    ldr     x0, [sp, #64]
    bl      print_u64_raw
    adrp    x0, msg_dbg_x20
    add     x0, x0, :lo12:msg_dbg_x20
    bl      write_cstr_raw
    ldr     x0, [sp, #72]
    bl      print_u64_raw
    adrp    x0, msg_dbg_x21
    add     x0, x0, :lo12:msg_dbg_x21
    bl      write_cstr_raw
    ldr     x0, [sp, #48]
    bl      print_u64_raw
    adrp    x0, msg_dbg_x0
    add     x0, x0, :lo12:msg_dbg_x0
    bl      write_cstr_raw
    ldr     x0, [sp, #56]
    bl      print_u64_raw
    adrp    x0, msg_dbg_x22
    add     x0, x0, :lo12:msg_dbg_x22
    bl      write_cstr_raw
    ldr     x0, [sp, #32]
    bl      print_u64_raw
    adrp    x0, msg_dbg_x30
    add     x0, x0, :lo12:msg_dbg_x30
    bl      write_cstr_raw
    ldr     x0, [sp, #40]
    bl      print_u64_raw
    adrp    x0, msg_dbg_x29
    add     x0, x0, :lo12:msg_dbg_x29
    bl      write_cstr_raw
    ldr     x0, [sp, #16]
    bl      print_u64_raw
    adrp    x0, msg_dbg_xsp
    add     x0, x0, :lo12:msg_dbg_xsp
    bl      write_cstr_raw
    ldr     x0, [sp, #80]
    bl      print_u64_raw
    /* round-95: EL / SP-select / SPSR at crash (named regs; SP_EL1 and
       HCR_EL2 reads trap on cortex-a72, so they stay out of the dump) */
    adrp    x0, msg_dbg_cur
    add     x0, x0, :lo12:msg_dbg_cur
    bl      write_cstr_raw
    mrs     x0, CurrentEL
    bl      print_u64_raw
    adrp    x0, msg_dbg_spsel
    add     x0, x0, :lo12:msg_dbg_spsel
    bl      write_cstr_raw
    mrs     x0, SPSel
    bl      print_u64_raw
    adrp    x0, msg_dbg_spsr
    add     x0, x0, :lo12:msg_dbg_spsr
    bl      write_cstr_raw
    mrs     x0, SPSR_EL1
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

/* Page tables live in their own NOLOAD section OUTSIDE the boot zero-loop's
   [bss_start,bss_end) range: they are written by the identity-map builder, and
   a NOBITS .bss zeroing pass (which runs BEFORE the builder, but whose end
   symbol moves every time a buffer is added) must not reach them. Placing them
   inside .bss after a 64 KiB stack used to be "just fine" — until the kernel
   bss grew: the tables then sat at the loop's far edge and got wiped mid-flight,
   which the TLB hid until an unmapped page was touched. Lesson: no live tables
   in a region whose bounds depend on unrelated allocation growth. */
.section .pgtab, "aw", %nobits
    .align 12
pagetab_pgd:      /* spare: T0SZ=39 starts the walk at L1 */
    .space  4096
.globl par_t4g
par_t4g:
    .space  8
.globl par_low
par_low:
    .space  8
    .align 12
pagetab_l1:                       /* TTBR0 base: MUST stay 4 KiB aligned — the
                                      walker ignores low TTBR bits */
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
    /* === 4-level page tables (identity, 1 GiB blocks) ===
       TCR.T0SZ=39 (VA = bits[38:0]) makes L1 the WALK START, so
       TTBR0 points at the L1 block table directly: L1[i] = (i<<30)|AF|AP_EL1rw|
       AttrIndx1|block(0b01) = (i<<30)|0x445, 37 entries -> 0..37 GiB identity.
       (The previous hand-written 0x44 descriptors had bit0=0 — technically
       invalid encodings that qemu TCG happened to walk; and the 2-entry table
       left every address above 2 GiB translation-faulted, with the TLB masking
       it until a new buffer grew into that hole.)  PGD page now spare. */
    ldr     x0, =pagetab_l1
    mov     x1, #0x445                    /* AF | AP(EL1 only) | AttrIndx=1 | block */
    mov     x2, xzr
.pt_fill:
    lsl     x3, x2, #30                   /* i * 1 GiB */
    orr     x3, x3, x1
    str     x3, [x0, x2, lsl #3]
    add     x2, x2, #1
    cmp     x2, #37                       /* 0..37 GiB: covers RAM, model, slack */
    b.lt    .pt_fill

    /* MMU setup */
/* MMU setup */
    /* self-test: translate 0x100000000 (4 GiB) and 0x400C0000 through the new
       tables via AT S1E1R and stash results for kernel_main to print */
    ldr     x0, =0x100000000
    at      s1e1r, x0
    mrs     x1, PAR_EL1
    tbz     x1, #0, 2f                    /* F=0 -> translated OK */
    b       .panic_idle
2:
    ldr     x0, =0x400c0000
    at      s1e1r, x0
    mrs     x1, PAR_EL1
    tbz     x1, #0, 3f
    b       .panic_idle
3:

    ldr     x0, =0x100404000F00
    msr     MAIR_EL1, x0
    ldr     x0, =0x280270027              /* IPS=0b0010 (40-bit PA; A72 PARange=40) |
                                             EPD1 | T1SZ=39 | T0SZ=39.
                                             NOTE: IPS=0 means 32-bit PA — with it,
                                             the identity walk "worked" only under the
                                             legacy 44-bit-table accident; real 4 GiB+
                                             blocks (model @0x48000000) raise an
                                             address size fault level 1 (DFSC=0b100001). */
    msr     TCR_EL1, x0
    ldr     x0, =pagetab_l1
    msr     TTBR0_EL1, x0
    ldr     x0, =0x1000
    msr     SCTLR_EL1, x0
    isb


    /* enable FP/NEON + SVE at EL1 (CPACR_EL1.FPEN=0b11 bits[21:20],
     * ZEN=0b11 bits[17:16]; Capy #7: ZEN was left clear so the ISA=v88 SVE
     * kernels trapped at EL1 even on an SVE-capable CPU) */
    mov     x0, #(3 << 20 | 3 << 16)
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
