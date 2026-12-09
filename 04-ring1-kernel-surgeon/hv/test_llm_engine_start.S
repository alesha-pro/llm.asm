/* test_llm_engine_start.S -- m129: entry for the llm_engine kernel-layer
 * test.  Sets SP (qemu -kernel provides none) and branches to the C body;
 * FP/SIMD is enabled by test_llm_engine_main's enable_avx2_cpu() call
 * (kprintf's variadic q0-q7 save then works -- m122 lesson; the NEON kernel
 * code under test needs FP enabled too).  Single-core: the kernels are pure
 * C/NEON, no SMP/PSCI needed. */
    .section .text
    .globl _start
_start:
    adrp  x0, g_le_stack
    add   x0, x0, :lo12:g_le_stack
    add   x0, x0, #16384          /* SP = top of the 16 KiB buffer */
    mov   sp, x0
    /* m132: install the exception vector table (debug) so a data abort in
     * transformer_forward reports ESR/ELR instead of looping on VBAR=0. */
    adr   x0, vtable_m132
    msr   vbar_el1, x0
    /* m130: enable FP/SIMD (CPACR) BEFORE calling main -- T10-T14 made main
     * use v15, so its prologue now saves d15, and an FP register access with
     * CPACR_EL1.FPEN=0 traps as an undefined instruction.  enable_avx2_cpu is
     * idempotent; main calls it again harmlessly. */
    bl    enable_avx2_cpu
    bl    test_llm_engine_main
park:   b     park

    .section .text
    .align 11                     /* VBAR_EL1 low 11 bits RES0 -> 2 KiB align */
vtable_m132:
    .rept 16
    b        exc_dbg
    .fill    124, 1, 0            /* pad each vector to 0x80 */
    .endr

exc_dbg:
    mrs    x1, esr_el1
    mrs    x2, elr_el1
    mrs    x3, spsr_el1
    adr    x0, exc_dbg_msg
    bl     kprintf
    b      .                      /* park after one report (no re-print flood) */

exc_dbg_msg:
    .asciz "EXC esr=%x elr=%x spsr=%x\n"

    .section .bss
    .balign 16
g_le_stack:
    .space 16384


