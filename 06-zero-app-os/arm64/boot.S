/* ======================================================================
 * 06 Zero-App Ephemeral OS — arm64 bare-metal boot (MILESTONE 1).
 *
 * qemu -M virt -kernel loads the flat image at 0x40080000 and enters at
 * _start (x0 = 0; ARM64 has no Multiboot magic).  Adapted from
 * 02-baremetal-os/arm64/boot.S.
 *
 * Boot trampoline: _start sets up stack/.bss/UART/VBAR, then hands off to
 * kernel_main (kernel.S — milestone 3: GIC + timer IRQ; the real entry
 * ports src/kernel.asm's 1338 lines incrementally).  MMU is OFF here
 * (physical addressing); 02's identity-mapped MMU-on boot lands with a
 * later kernel milestone.
 * ====================================================================== */
.globl _start
.equ    UART0, 0x09000000          /* qemu virt PL011 */
.section .text

/* ----- EL1 exception vectors (16 slots x 128B); 0x280 IRQ -> irq_handler (m3), rest panic ----- */
.align 11
vector_table:
    .macro Vec off
    .org  vector_table + \off
    b     .panic
    .endm
    Vec   0x000
    Vec   0x080
    Vec   0x100
    Vec   0x180
    Vec   0x200
    .org  vector_table + 0x280
    b     irq_handler                      /* 0x280 IRQ EL1 SPx (milestone 3) */
    Vec   0x300
    Vec   0x380
    .org  vector_table + 0x400
    b     el0_exit                         /* 0x400 SVC from EL0 (m4d) */
    .org  vector_table + 0x480
    b     irq_handler                      /* 0x480 IRQ from EL0 (m8d watchdog:
                                            * timer preempts a running sandbox
                                            * app; same handler, eret returns
                                            * to EL0 via SPSR=EL0t) */
    Vec   0x500
    Vec   0x580
    Vec   0x600
    Vec   0x680
    Vec   0x700
    Vec   0x780

.panic:
    adrp x0, msg_panic
    add  x0, x0, :lo12:msg_panic
    bl   write_cstr
    b    .panic

_start:
    /* stack (top of the .bss reserve below) */
    ldr  x1, =stack_end
    mov  sp, x1

    /* zero .bss */
    ldr  x0, =bss_start
    ldr  x1, =bss_end
    mov  x2, #0
.bss_loop:
    cmp  x0, x1
    b.ge .bss_done
    str  x2, [x0], #8
    b    .bss_loop
.bss_done:

    /* --- PL011 UART0 init: CR = UARTEN | UOE (04's pattern; qemu ignores
     * baud).  Without this TXFF stays set and the serial never emits. --- */
    ldr  x0, =UART0
    str  xzr, [x0, #0x30]            /* CR: disable first */
    mov  w1, #0x301                  /* UARTEN | UOE */
    str  w1, [x0, #0x30]

    /* === MMU identity map (1 GiB blocks) + FP/NEON enable — lift 02 boot.S:131 ===
     * TCR.T0SZ=39 => L1 is the walk start; TTBR0 -> pagetab_l1; L1[i]=(i<<30)|0x445
     * for i in 0..37 (0..37 GiB identity).  SCTLR=0x1001 (M|I): 02 ran 0x1000 (I only,
     * MMU OFF) — bit0(M) added so the MMU is genuinely on (sandbox foundation); C stays
     * OFF because the identity map marks MMIO as normal memory (caching it breaks UART).
     * CPACR.FPEN=0b11 untraps FP/NEON (reset traps; zapp_llm's NEON kernels need it). */
    ldr  x0, =pagetab_l1
    mov  x1, #0x401                  /* AF|block; AP=00 EL1rw AttrIndx=0 -> MAIR[0]=0xFF NormalWB (02 0x445 -> MAIR[0]=0x00 Device, faulted on fetch) */
    mov  x2, xzr
.pt_fill:
    lsl  x3, x2, #30
    orr  x3, x3, x1
    str  x3, [x0, x2, lsl #3]
    add  x2, x2, #1
    cmp  x2, #37
    b.lt .pt_fill
    ldr  x0, =0x100404000FFF          /* MAIR[0]=0xFF NormalWB (kernel/RAM); 02 had 0x00 Device */
    msr  MAIR_EL1, x0
    ldr  x0, =0x280270019            /* IPS=0b010 (40-bit PA, A72) | T1SZ=39 | T0SZ=25
                                      * (39-bit VA: 64-39=25 => TTBR0->L1 walk start).
                                      * 02's T0SZ=39 was a LATENT BUG — 02 runs MMU-off
                                      * (SCTLR bit0=0) so never translated; region=2^(64-T0SZ)
                                      * => T0SZ=39 is a 25-bit VA, faulting the 1GiB identity
                                      * map at 0x40080xxx once the MMU is genuinely on. */
    msr  TCR_EL1, x0
    ldr  x0, =pagetab_l1
    msr  TTBR0_EL1, x0
    ldr  x0, =0x1001                 /* SCTLR M(bit0)|I(bit12): MMU on + icache */
    msr  SCTLR_EL1, x0
    isb
    mov  x0, #(3 << 20)              /* CPACR_EL1.FPEN: FP/NEON at EL1 */
    msr  CPACR_EL1, x0
    isb

    /* EL1 vector base */
    adrp x0, vector_table
    add  x0, x0, :lo12:vector_table
    msr  VBAR_EL1, x0

    /* hand off to the kernel (kernel.S kernel_main, milestone 2) */
    bl   kernel_main
    b    .                          /* unreachable until the kernel halts */

/* ----- PL011 UART0 @ 0x09000000 (qemu virt) -----
 * write_cstr: 02-baremetal's proven pattern — indexed load + callee-saved
 * x19/x20 (NO post-index writeback: that burned milestone-1 via the w0/x0
 * aliasing, RETRO R3), x0 hoisted to the UART base, no TXFF poll.
 * EXPORTED — kernel.S kernel_main calls it (lift-don't-derive, RETRO #50). */
.globl write_cstr
write_cstr:                          /* x0 = NUL-terminated string */
    stp  x19, x20, [sp, #-16]!
    mov  x19, x0                     /* x19 = string pointer */
    mov  x20, #0                     /* x20 = index */
    mov  x0, #UART0                  /* UART base (x0 free once ptr saved) */
.wcs_loop:
    ldrb w1, [x19, x20]
    cbz  w1, .wcs_done
    str  w1, [x0]
    add  x20, x20, #1
    b    .wcs_loop
.wcs_done:
    ldp  x19, x20, [sp], #16
    ret

.section .rodata
msg_boot:
    .asciz "ZERO-APP-OS ARM64 BOOT — milestone 1: kernel_main reached (MMU off)\n"
msg_panic:
    .asciz "PANIC (06 arm64 boot)\n"

.section .bss
.align 4
stack_start:
    .space 65536                     /* 64 KiB boot stack */
stack_end:

.align 12
.globl pagetab_l1
pagetab_l1:
    .space 4096                      /* L1 block table (TTBR0, identity 1GiB map) */
