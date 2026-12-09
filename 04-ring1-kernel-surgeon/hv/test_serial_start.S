/* test_serial_start.S -- m122: bare-metal entry for the hv/serial.c runtime
 * test.  qemu -kernel does not provide a usable SP, so _start is assembly:
 * point SP at a static buffer (stack grows down), call the C body, park.
 * gcc ignores __attribute__((naked)) on AArch64, so this cannot live in C. */
    .section .text
    .globl _start
_start:
    /* m122: enable FP/SIMD before any C code.  kprintf is variadic, so gcc
     * emits an UNCONDITIONAL q0-q7 save in its prologue (AAPCS64: a variadic
     * callee saves every incoming vararg register, even when the call passes
     * only integers).  With CPACR_EL1.FPEN==0 that vector access traps -- and
     * kprintf is the FIRST code here to touch a vector register: the asm probe
     * and serial_putc are pure integer/MMIO, which is exactly why they printed
     * while kprintf died silently.  At EL2, CPTR_EL2.TFP/TDA can additionally
     * trap FP/SVE to EL2; mrs of CPTR_EL2 is UNDEFINED at EL1, so gate that
     * clear on CurrentEL ([3:2]==2). */
    mrs     x0, cpacr_el1
    orr     x0, x0, #(0x3 << 20)        /* FPEN = 0b11: EL1+EL0 FP/SIMD */
    msr     cpacr_el1, x0
    mrs     x0, CurrentEL
    lsr     x0, x0, #2
    cmp     x0, #2
    b.ne    1f
    mrs     x0, cptr_el2
    bic     x0, x0, #(0x3 << 10)        /* TFP(bit10)+TDA(bit11): no FP/SVE trap */
    msr     cptr_el2, x0
1:  isb
    adrp  x0, g_test_stack
    add   x0, x0, :lo12:g_test_stack
    add   x0, x0, #16384          /* SP = top of the 16 KiB buffer */
    mov   sp, x0
    bl    hv_test_main
park:   b     park

    .section .bss
    .balign 16
g_test_stack:
    .space 16384



