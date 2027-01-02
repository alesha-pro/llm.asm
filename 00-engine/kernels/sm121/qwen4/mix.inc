/* GB10 mixer helpers and shared persistent state.
 * Kernel arg layouts follow kernels/sm86/qwen35-moe/kernels_decode.asm.
 */
.ifdef GB_RESIDENT
    .equ MIX_GB_STATE_BYTES, ((30 * 0x200000 + 10 * 0x800080 + 4095) & ~4095)
.else
    .equ MIX_GB_STATE_BYTES, ((30 * 0x200000 + 10 * 0x40080 + 4095) & ~4095)
.endif
    .text
.ifdef GB_RESIDENT
    .globl mix_gb_ready
    .hidden mix_gb_ready
.endif
    .type mix_gb_ready, %function
mix_gb_ready:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    bl      gb_scratch
    cbz     x0, q4_gpu_error
    mov     x19, x0
    adrp    x9, mix_gb_state
    add     x9, x9, :lo12:mix_gb_state
    ldr     x0, [x9]
    cbnz    x0, .Lmix_gb_have
    ldr     x0, =MIX_GB_STATE_BYTES
    bl      gb_alloc
    cbz     x0, q4_gpu_error
    mov     x20, x0
    mov     x9, x20
    ldr     x10, =(MIX_GB_STATE_BYTES / 32)
.Lmix_gb_zero:
    stp     xzr, xzr, [x9, #0]
    stp     xzr, xzr, [x9, #16]
    add     x9, x9, #32
    subs    x10, x10, #1
    b.ne    .Lmix_gb_zero
    adrp    x9, mix_gb_state
    add     x9, x9, :lo12:mix_gb_state
    str     x20, [x9]
    mov     x0, x20
.Lmix_gb_have:
    mov     x1, x19
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
    .size mix_gb_ready, .-mix_gb_ready

    .type mix_copy32, %function
mix_copy32:
    cbz     x2, .Lmix_copy_done
    orr     x3, x0, x1
    tst     x3, #7
    b.ne    .Lmix_copy_word
.Lmix_copy_qword:
    ldp     x3, x4, [x0, #0]
    ldp     x5, x6, [x0, #16]
    stp     x3, x4, [x1, #0]
    stp     x5, x6, [x1, #16]
    add     x0, x0, #32
    add     x1, x1, #32
    subs    x2, x2, #32
    b.ne    .Lmix_copy_qword
    ret
.Lmix_copy_word:
    ldr     w3, [x0, #0]
    ldr     w4, [x0, #4]
    ldr     w5, [x0, #8]
    ldr     w6, [x0, #12]
    ldr     w7, [x0, #16]
    ldr     w8, [x0, #20]
    ldr     w9, [x0, #24]
    ldr     w10, [x0, #28]
    str     w3, [x1, #0]
    str     w4, [x1, #4]
    str     w5, [x1, #8]
    str     w6, [x1, #12]
    str     w7, [x1, #16]
    str     w8, [x1, #20]
    str     w9, [x1, #24]
    str     w10, [x1, #28]
    add     x0, x0, #32
    add     x1, x1, #32
    subs    x2, x2, #32
    b.ne    .Lmix_copy_word
.Lmix_copy_done:
    ret
    .size mix_copy32, .-mix_copy32

    .bss
    .align 4
/* Persistent state layout (single gb_alloc, zeroed once):
 *   +0x000000: 30 GDN states, 2 MiB each (0x3C00000 bytes)
 * GB_RESIDENT:
 *   +0x3C00000: 10 attention blocks, 0x800080 bytes each:
 *               K cache 0x400000, V cache 0x400000, state 0x80
 *   Rounded total: 0x8C01000 bytes.
 * Default GB10:
 *   +0x3C00000: 10 attention blocks, 0x40080 bytes each:
 *               K cache 0x20000, V cache 0x20000, state 0x80
 *   Rounded total: 0x3E81000 bytes. */
mix_gb_state:
    .space 8
mix_args:
    .space 128
