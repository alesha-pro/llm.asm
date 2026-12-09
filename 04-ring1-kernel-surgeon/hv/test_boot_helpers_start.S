/* test_boot_helpers_start.S -- m123: entry for the boot-helper test.  Sets SP
 * (qemu -kernel hands the kernel none) and branches to the C body, but
 * deliberately does NOT enable FP/SIMD -- test_boot_main calls
 * enable_avx2_cpu() itself, so the CPACR_EL1.FPEN write is exercised from a
 * cold FP state.  kprintf's variadic q0-q7 save (m122) then works because
 * enable_avx2_cpu runs before the first kprintf. */
    .section .text
    .globl _start
_start:
    adrp  x0, g_bh_stack
    add   x0, x0, :lo12:g_bh_stack
    add   x0, x0, #16384          /* SP = top of the 16 KiB buffer */
    mov   sp, x0
    bl    test_boot_main
park:   b     park

    .section .bss
    .balign 16
g_bh_stack:
    .space 16384
