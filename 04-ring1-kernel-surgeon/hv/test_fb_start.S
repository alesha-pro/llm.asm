/* test_fb_start.S -- m126: entry for the framebuffer test.  Sets SP
 * (qemu -kernel provides none) and branches to the C body; FP/SIMD is enabled
 * by test_fb_main's enable_avx2_cpu() call (kprintf's variadic q0-q7 save
 * then works -- m122 lesson).  fb.c is pure portable C, no SMP/PSCI needed:
 * a single-core EL1 run is enough. */
    .section .text
    .globl _start
_start:
    adrp  x0, g_fb_stack
    add   x0, x0, :lo12:g_fb_stack
    add   x0, x0, #16384          /* SP = top of the 16 KiB buffer */
    mov   sp, x0
    bl    test_fb_main
park:   b     park

    .section .bss
    .balign 16
g_fb_stack:
    .space 16384
