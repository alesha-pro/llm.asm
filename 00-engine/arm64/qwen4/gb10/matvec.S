/*
 * GB10 Qwen4 GEMV dispatcher (AArch64 GAS, AAPCS64).
 *
 *   uint32_t gb_gemv(const void *raw, const float *x, uint32_t K,
 *                    uint32_t type, float *dst, uint32_t M)
 *
 * Stages the raw rows via gb_weights, copies x into the shared GB10 scratch
 * mapping, launches the SM120 GEMV kernel for the GGML type, and copies M
 * logits back to dst.
 * Returns 0 on success, nonzero on invalid arguments or runtime failure.
 * Supported K values are 256, 512, 2048, 4096, 8192; M must be a nonzero
 * multiple of 4 and at most 248320.
 *
 * Scratch layout: x at +0x00000 (<=32 KiB), y at +0x10000 (<=993280 B),
 * interleaved IQ codebook at +0x180000.  gb_iq_scratch initializes the
 * codebook once per scratch pointer as signs (128 B) followed by grids
 * (33792 B).
 */

    .text
    .balign 4
    .global gb_gemv
    .type gb_gemv, %function
gb_gemv:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #128

    mov     w2, w2
    mov     w3, w3
    mov     w5, w5
    cbz     x0, .Lmv_err_args
    cbz     x1, .Lmv_err_args
    cbz     x4, .Lmv_err_args

    cmp     w2, #256
    b.eq    .Lmv_k_ok
    cmp     w2, #512
    b.eq    .Lmv_k_ok
    cmp     w2, #2048
    b.eq    .Lmv_k_ok
    cmp     w2, #4096
    b.eq    .Lmv_k_ok
    cmp     w2, #8192
    b.ne    .Lmv_err_args
.Lmv_k_ok:
    cbz     w5, .Lmv_err_args
    tst     w5, #3
    b.ne    .Lmv_err_args
    movz    w9, #0xCA00
    movk    w9, #0x3, lsl #16
    cmp     w5, w9
    b.hi    .Lmv_err_args

    mov     x19, x0
    mov     x20, x1
    mov     x21, x4
    mov     w22, w2
    mov     w23, w3
    mov     x24, x5

    cmp     w23, #30
    b.hi    .Lmv_err_args
    adrp    x9, gb_row_b
    add     x9, x9, :lo12:gb_row_b
    ldrh    w9, [x9, w23, uxtw #1]
    cbz     w9, .Lmv_err_args
    lsr     x25, x22, #8
    mul     x25, x25, x9
    mul     x26, x25, x24
    tst     x26, #31
    b.ne    .Lmv_err_args

    bl      gb_iq_scratch
    cbz     x0, .Lmv_err_scratch
    mov     x27, x0

    mov     x0, x19
    mov     x1, x26
    bl      gb_weights
    cbz     x0, .Lmv_err_weights
    mov     x28, x0

    mov     x0, x20
    mov     x1, x27
    lsl     x2, x22, #2
    bl      gb_copy16

    mov     x9, sp
    movi    v0.16b, #0
    stp     q0, q0, [x9]
    stp     q0, q0, [x9, #32]
    stp     q0, q0, [x9, #64]
    stp     q0, q0, [x9, #96]

    str     x28, [sp]
    str     x27, [sp, #8]
    add     x9, x27, #0x10000
    str     x9, [sp, #16]

    cmp     w23, #16
    b.hs    .Lmv_args_matvec
    str     w24, [sp, #24]
    str     w22, [sp, #28]
    str     w25, [sp, #32]
    b       .Lmv_launch

.Lmv_args_matvec:
    str     x22, [sp, #32]
    str     x25, [sp, #40]
    str     x24, [sp, #48]
    mov     x9, #1
    str     x9, [sp, #56]
    str     x9, [sp, #64]
    add     x9, x27, #0x180000
    str     x9, [sp, #88]

.Lmv_launch:
    mov     w0, w23
    mov     x1, sp
    mov     w2, w24
    cmp     w23, #0
    b.eq    .Lmv_grid_done
    cmp     w23, #23
    b.eq    .Lmv_grid_done
    cmp     w23, #30
    b.eq    .Lmv_grid_done
    lsr     w2, w24, #2
.Lmv_grid_done:
    mov     w3, #128
    cmp     w23, #23
    b.eq    .Lmv_thr32
    cmp     w23, #30
    b.ne    .Lmv_launch_call
.Lmv_thr32:
    mov     w3, #32
.Lmv_launch_call:
    bl      gb_launch
    cbnz    w0, .Lmv_done
    add     x0, x27, #0x10000
    mov     x1, x21
    lsl     x2, x24, #2
    bl      gb_copy16
    mov     w0, wzr
    b       .Lmv_done

.Lmv_err_args:
    mov     w0, #1
    b       .Lmv_done
.Lmv_err_scratch:
    mov     w0, #2
    b       .Lmv_done
.Lmv_err_weights:
    mov     w0, #3
.Lmv_done:
    add     sp, sp, #128
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
.size gb_gemv, .-gb_gemv

/* gb_iq_scratch: return scratch x0 with the IQ codebook initialized. */
    .global gb_iq_scratch
    .hidden gb_iq_scratch
    .type gb_iq_scratch, %function
gb_iq_scratch:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    bl      gb_scratch
    cbz     x0, .Liq_done
    mov     x19, x0
    adrp    x9, .Lmv_iq_packed
    ldr     x10, [x9, :lo12:.Lmv_iq_packed]
    cmp     x10, x19
    b.eq    .Liq_ready
    adrp    x0, gb_iq_signs
    add     x0, x0, :lo12:gb_iq_signs
    add     x1, x19, #0x180000
    mov     x2, #128
    bl      gb_copy16
    adrp    x0, gb_iq_grids
    add     x0, x0, :lo12:gb_iq_grids
    add     x1, x19, #0x180000
    add     x1, x1, #128
    mov     x2, #33792
    bl      gb_copy16
    adrp    x9, .Lmv_iq_packed
    str     x19, [x9, :lo12:.Lmv_iq_packed]
.Liq_ready:
    mov     x0, x19
.Liq_done:
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret
.size gb_iq_scratch, .-gb_iq_scratch

/* Copy x2 bytes; length is a multiple of 16. */
    .global gb_copy16
    .hidden gb_copy16
    .type gb_copy16, %function
gb_copy16:
    cmp     x2, #64
    b.lo    .Lmv_cp_tail16
.Lmv_cp_loop64:
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    stp     q0, q1, [x1], #32
    stp     q2, q3, [x1], #32
    sub     x2, x2, #64
    cmp     x2, #64
    b.hs    .Lmv_cp_loop64
.Lmv_cp_tail16:
    cbz     x2, .Lmv_cp_done
.Lmv_cp_loop16:
    ldr     q0, [x0], #16
    str     q0, [x1], #16
    subs    x2, x2, #16
    b.ne    .Lmv_cp_loop16
.Lmv_cp_done:
    ret
.size gb_copy16, .-gb_copy16

/* Bytes per 256 elements for each supported GGML type; 0 marks invalid. */
    .section .rodata
    .balign 2
    .global gb_row_b
    .hidden gb_row_b
gb_row_b:
    .hword  1024, 0, 0, 0, 0, 0, 0, 0
    .hword  272, 0, 0, 0
    .hword  144, 176, 210, 0
    .hword  66, 74, 98, 0, 0
    .hword  110, 82, 136, 0, 0, 0, 0, 0
    .hword  56, 512

    .section .bss
    .balign 8
.Lmv_iq_packed:
    .space  8

    .section .note.GNU-stack,"",@progbits
