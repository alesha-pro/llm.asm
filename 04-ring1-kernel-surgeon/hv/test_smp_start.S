/* test_smp_start.S -- m124: entry for the SMP worker-pool test.  Sets SP
 * (qemu -kernel provides none) and branches to the C body; FP/SIMD is enabled
 * by test_smp_main's enable_avx2_cpu() call (kprintf's variadic q0-q7 save
 * then works -- m122 lesson).  Runs at EL1 (qemu -M virt default), matching
 * 02's EL1 HVC PSCI conduit; the secondary is released by r1_smp_init's
 * PSCI CPU_ON at secondary_entry (smp_arm64.S). */
    .section .text
    .globl _start
_start:
    adrp  x0, g_smp_stack
    add   x0, x0, :lo12:g_smp_stack
    add   x0, x0, #16384          /* SP = top of the 16 KiB buffer */
    mov   sp, x0
    bl    test_smp_main
park:   b     park

    .section .bss
    .balign 16
g_smp_stack:
    .space 16384
