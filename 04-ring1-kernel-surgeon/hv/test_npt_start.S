/* test_npt_start.S -- m125: entry for the NPT/guest-memory test.  Sets SP
 * (qemu -kernel provides none) and branches to the C body; FP/SIMD is enabled
 * by test_npt_main's enable_avx2_cpu() call (kprintf's variadic q0-q7 save
 * then works -- m122 lesson).  No atomics in this test, so no PSCI/SMP needed:
 * a single-core EL1 run is enough. */
    .section .text
    .globl _start
_start:
    adrp  x0, g_npt_stack
    add   x0, x0, :lo12:g_npt_stack
    add   x0, x0, #16384          /* SP = top of the 16 KiB buffer */
    mov   sp, x0
    bl    test_npt_main
park:   b     park

    .section .bss
    .balign 16
g_npt_stack:
    .space 16384
