/* test_x86_decode_start.S -- m127: entry for the instruction-length decoder
 * test.  Sets SP (qemu -kernel provides none) and branches to the C body;
 * FP/SIMD is enabled by test_x86_decode_main's enable_avx2_cpu() call
 * (kprintf's variadic q0-q7 save then works -- m122 lesson).  Single-core:
 * the decoder is pure C, no SMP/PSCI needed. */
    .section .text
    .globl _start
_start:
    adrp  x0, g_dec_stack
    add   x0, x0, :lo12:g_dec_stack
    add   x0, x0, #16384          /* SP = top of the 16 KiB buffer */
    mov   sp, x0
    bl    test_x86_decode_main
park:   b     park

    .section .bss
    .balign 16
g_dec_stack:
    .space 16384
