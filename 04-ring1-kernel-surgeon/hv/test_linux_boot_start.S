/* test_linux_boot_start.S -- m128: entry for the linux_boot test.
 * qemu -kernel passes x0 = DTB address (booting.rst; the T5 real-DTB path
 * uses it).  Save x0 to a global BEFORE the SP setup overwrites it, then set
 * SP (qemu -kernel provides none) and branch to the C body.  FP/SIMD is
 * enabled by test_linux_boot_main's enable_avx2_cpu() call (m122 lesson).
 * Single-core: the parser is pure C, no SMP/PSCI needed. */
    .section .text
    .globl _start
_start:
    adrp  x1, g_dtb_from_stub
    add   x1, x1, :lo12:g_dtb_from_stub
    str   x0, [x1]                  /* g_dtb_from_stub = qemu's x0 (DTB or 0) */
    adrp  x0, g_lb_stack
    add   x0, x0, :lo12:g_lb_stack
    add   x0, x0, #16384            /* SP = top of the 16 KiB buffer */
    mov   sp, x0
    bl    test_linux_boot_main
park:   b     park

    .section .bss
    .globl g_dtb_from_stub          /* m128: referenced by test_linux_boot.c --
                                     * gas labels are file-local without this */
    .balign 8
g_dtb_from_stub:
    .space 8
    .balign 16
g_lb_stack:
    .space 16384
