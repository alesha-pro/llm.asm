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

/* Kernel c0 args +24/+28/+32: u32 M, u32 K, u32 row stride. */
    .macro GB_C0_ARGS m, k, row
    str     \m, [sp, #24]
    str     \k, [sp, #28]
    str     \row, [sp, #32]
    .endm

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
    GB_C0_ARGS w24, w22, w25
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

/*
 * GB10 Qwen4 hyper-connection Q8_0 projection (AArch64 GAS, AAPCS64).
 *
 *   uint32_t gb_hc_mm(uint32_t layer, uint32_t slot,
 *                     const float *in, float *out, uint32_t batch)
 *
 * layer 0..39, slot 1/4 (K=8192, M=260) or 2/5 (K=256, M=8192), batch 1..8.
 * Input and output are packed token-major FP32 with K and M float strides.
 * Checks the q4_tensor descriptor (type 8, shape, zero expert stride), stages
 * the immutable rows via gb_weights, copies in to scratch X (+0), launches
 * kernel 8 with grid.y=batch, and copies scratch Y (+0x40000) to out.
 * Returns 0 on success, nonzero on invalid arguments or runtime failure.
 * The IQ codebook at +0x180000 is never written here.
 */
    .text
    .balign 4
    .global gb_hc_mm
    .type gb_hc_mm, %function
gb_hc_mm:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #128

    cbz     x2, .Lhc_err_args
    cbz     x3, .Lhc_err_args
    cmp     w0, #40
    b.hs    .Lhc_err_args
    cmp     w4, #1
    b.lo    .Lhc_err_args
    cmp     w4, #8
    b.hi    .Lhc_err_args
    cmp     w1, #1
    b.eq    .Lhc_slot_ok
    cmp     w1, #2
    b.eq    .Lhc_slot_ok
    cmp     w1, #4
    b.eq    .Lhc_slot_ok
    cmp     w1, #5
    b.ne    .Lhc_err_args
.Lhc_slot_ok:
    mov     w19, w0
    mov     w20, w1
    mov     x21, x2
    mov     x22, x3
    mov     w23, w4

    /* Clear all 128 bytes of kernel arguments; unused slots stay zero. */
    movi    v0.16b, #0
    stp     q0, q0, [sp]
    stp     q0, q0, [sp, #32]
    stp     q0, q0, [sp, #64]
    stp     q0, q0, [sp, #96]

    mov     w0, w19
    mov     w1, w20
    bl      q4_tensor
    cbz     x0, .Lhc_err_args
    mov     x26, x0
    cmp     w1, #8
    b.ne    .Lhc_err_args
    cbnz    x4, .Lhc_err_args

    cmp     w20, #1
    b.eq    .Lhc_down
    cmp     w20, #4
    b.eq    .Lhc_down
    /* slots 2/5: up, K=256, M=8192 */
    cmp     w2, #256
    b.ne    .Lhc_err_args
    cmp     w3, #8192
    b.ne    .Lhc_err_args
    mov     w24, #256
    mov     w25, #8192
    mov     w28, #272                   /* 1 block * 272 B */
    b       .Lhc_shape_ok
.Lhc_down:
    /* slots 1/4: down, K=8192, M=260 */
    cmp     w2, #8192
    b.ne    .Lhc_err_args
    cmp     w3, #260
    b.ne    .Lhc_err_args
    mov     w24, #8192
    mov     w25, #260
    mov     w28, #8704                  /* 32 blocks * 272 B */
.Lhc_shape_ok:
    bl      gb_iq_scratch
    cbz     x0, .Lhc_err_scratch
    mov     x27, x0

    /* Copy packed FP32 input (batch * K floats) to scratch X. */
    mov     x0, x21
    mov     x1, x27
    mul     x2, x23, x24
    lsl     x2, x2, #2
    bl      gb_copy16

    mov     x0, x26
    mul     x1, x25, x28
    bl      gb_weights
    cbz     x0, .Lhc_err_weights
    mov     x26, x0

    str     x26, [sp]
    str     x27, [sp, #8]
    add     x9, x27, #0x40000
    str     x9, [sp, #16]
    GB_C0_ARGS w25, w24, w28

    mov     w0, #8
    mov     x1, sp
    lsr     w2, w25, #2                 /* 4 rows per CTA */
    mov     w3, #128
    mov     w4, w23
    bl      gb_launch_q8
    cbnz    w0, .Lhc_done

    add     x0, x27, #0x40000
    mov     x1, x22
    mul     x2, x23, x25
    lsl     x2, x2, #2
    bl      gb_copy16
    mov     w0, wzr
    b       .Lhc_done

.Lhc_err_args:
    mov     w0, #1
    b       .Lhc_done
.Lhc_err_scratch:
    mov     w0, #2
    b       .Lhc_done
.Lhc_err_weights:
    mov     w0, #3
.Lhc_done:
    add     sp, sp, #128
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
.size gb_hc_mm, .-gb_hc_mm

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
