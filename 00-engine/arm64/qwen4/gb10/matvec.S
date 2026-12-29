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

.ifdef GB_RESIDENT
    .include "batch.inc"
.endif

/* Kernel c0 args +24/+28/+32: u32 M, u32 K, u32 row stride. */
    .macro GB_C0_ARGS m, k, row
    str     \m, [sp, #24]
    str     \k, [sp, #28]
    str     \row, [sp, #32]
.ifdef GB_RESIDENT
    str     xzr, [sp, #40]              /* clear fusion Xn pointer for plain ID8 */
.endif
    .endm

    .text
    .balign 4
    .global gb_gemv
    .type gb_gemv, %function
gb_gemv:
.ifdef GB_RESIDENT
    mov     x6, xzr
    mov     x7, xzr
    mov     x8, #1
.endif
.Lmv_begin:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
.ifdef GB_RESIDENT
    sub     sp, sp, #160
    stp     x6, x7, [sp, #128]          /* extra BF16 W0 / W1 pointers */
    str     x8, [sp, #144]              /* token batch B (1..4) */
.else
    sub     sp, sp, #128
.endif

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

    .ifdef GB_RESIDENT
    /* Types 8 and 21 consume packed 16-byte DP4A Q8 records of X. */
    cmp     w23, #8
    ccmp    w23, #21, #4, ne
    b.ne    .Lmv_copy_x
    mov     x0, x20
    mov     x1, x27
    mov     w2, w22
    bl      gb_pack8
    b       .Lmv_x_done
    .endif
.Lmv_copy_x:
    .ifdef GB_RESIDENT
    cmp     w23, #23
    b.eq    .Lmv_mmvq
    .endif
    mov     x0, x20
    mov     x1, x27
    lsl     x2, x22, #2
.ifdef GB_RESIDENT
    ldr     x9, [sp, #144]
    mul     x2, x2, x9
.endif
    bl      gb_copy16
.Lmv_x_done:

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
.ifndef GB_RESIDENT
    cmp     w23, #23
    b.eq    .Lmv_grid_done
.endif
    cmp     w23, #30
    b.eq    .Lmv_grid_done
.ifdef GB_RESIDENT
    cmp     w23, #8
    b.ne    .Lmv_grid_4
    cmp     w22, #256
    b.ne    .Lmv_grid_4
    add     w2, w24, #15
    lsr     w2, w2, #4                  /* K=256 Q8: 16 rows per CTA */
    b       .Lmv_grid_done
.Lmv_grid_4:
.endif
    lsr     w2, w24, #2                 /* 4 rows per CTA */
.Lmv_grid_done:
    mov     w3, #128
.ifndef GB_RESIDENT
    cmp     w23, #23
    b.eq    .Lmv_thr32
.endif
    cmp     w23, #30
    b.ne    .Lmv_launch_call
.Lmv_thr32:
    mov     w3, #32
.Lmv_launch_call:
.ifdef GB_RESIDENT
    ldr     x9, [sp, #128]
    cbz     x9, .Lmv_launch_go
    ldr     x10, [sp, #136]
    str     x9, [sp, #72]
    str     x10, [sp, #80]
    mov     w11, #16
    mov     w12, #256
    cmp     x10, #0
    csel    w11, w12, w11, ne
    str     w11, [sp, #64]
    add     w2, w2, w11
    cmp     w23, #23
    add     x9, x27, #0x48000
    csel    x9, x9, x27, eq
    str     x9, [sp, #88]
    add     x9, x27, #0x10000
    add     x9, x9, x24, lsl #2
    str     x9, [sp, #96]
    add     x24, x24, x11, lsl #2
.Lmv_launch_go:
    ldr     x9, [sp, #144]
    cmp     x9, #1
    b.hi    .Lmv_batch
.endif
    bl      gb_launch
    cbnz    w0, .Lmv_done
    add     x0, x27, #0x10000
    mov     x1, x21
    lsl     x2, x24, #2
    bl      gb_copy16
    mov     w0, wzr
    b       .Lmv_done

.ifdef GB_RESIDENT
.Lmv_batch:
    /* Q4_K/Q5_K use X and Y at offsets 8 and 16. IQ4_XS uses packed X,
     * scales and Y at 8, 16 and 24. Both layouts use 88 and 96 for the
     * BF16 projection's FP32 input and output. */
    sub     sp, sp, #576
    sub     x28, x29, #160              /* original args base */
    mov     x25, x9                     /* B */
    mov     w22, w2                     /* grid X */
    mov     x19, sp                     /* current node */
    mov     x20, #0                     /* token index */
.Lmv_batch_node:
    mov     x0, x28
    mov     x1, x19
    mov     x2, #128
    bl      gb_copy16
    cmp     w23, #23
    lsl     x9, x20, #13                /* i * 8192 X/Xbf bytes */
    lsl     x11, x24, #2                /* rows * 4 bytes */
    mul     x12, x20, x11               /* i * rows * 4 */
    lsl     x13, x20, #11               /* IQ4_XS i * 2048 Xq */
    lsl     x14, x20, #9                /* IQ4_XS i * 512 Xsc */
    ldr     x10, [x28, #8]
    csel    x15, x13, x9, eq
    add     x10, x10, x15
    str     x10, [x19, #8]
    ldr     x10, [x28, #88]
    add     x10, x10, x9
    str     x10, [x19, #88]
    ldr     x10, [x28, #16]
    csel    x15, x14, x12, eq
    add     x10, x10, x15
    str     x10, [x19, #16]
    ldr     x10, [x28, #24]
    add     x15, x10, x12
    csel    x10, x15, x10, eq
    str     x10, [x19, #24]
    ldr     x10, [x28, #96]
    add     x10, x10, x12
    str     x10, [x19, #96]
    stp     w23, w22, [x19, #128]       /* ID, grid X */
    mov     w9, #128
    mov     w10, #1
    stp     w9, w10, [x19, #136]        /* threads, grid Y */
    add     x19, x19, #144
    add     x20, x20, #1
    cmp     x20, x25
    b.ne    .Lmv_batch_node
    mov     x0, sp
    mov     w1, w25
    bl      gb_launch_batch
    add     sp, sp, #576
    cbnz    w0, .Lmv_done
    add     x0, x27, #0x10000
    mov     x1, x21
    lsl     x2, x24, #2
    mul     x2, x2, x25
    bl      gb_copy16
    mov     w0, wzr
    b       .Lmv_done

.Lmv_mmvq:
    ldr     x9, [sp, #128]
    cbz     x9, .Lmv_mmvq_pack
    ldr     x10, [sp, #144]
    lsl     x2, x10, #13                /* B * 8192 bytes */
    mov     x0, x20
    add     x1, x27, #0x48000           /* disjoint from Xq/Xsc/Y */
    bl      gb_copy16
.Lmv_mmvq_pack:
    /* The packed temporary at +0x40000 expires before dispatch. A four-
     * position GDN output at +0x10000 ends at +0x40400 (exclusive). */
    ldr     x9, [sp, #144]
    mov     x0, x20
    add     x1, x27, #0x40000
    mul     w2, w22, w9                 /* B * K floats */
    bl      gb_pack8

    ldr     x9, [sp, #144]
    mul     w12, w22, w9
    lsr     w12, w12, #5                /* (B * K) / 32 */
    add     x9, x27, #0x40000
    mov     x10, x27
    add     x11, x27, #0x8000
.Lmv_mmvq_cp:
    ldp     q0, q1, [x9], #32
    ldp     q2, q3, [x9], #32
    uzp1    v4.2d, v0.2d, v1.2d
    uzp1    v5.2d, v2.2d, v3.2d
    stp     q4, q5, [x10], #32
    umov    w13, v0.s[2]
    str     w13, [x11]
    str     wzr, [x11, #4]
    add     x11, x11, #8
    subs    w12, w12, #1
    b.ne    .Lmv_mmvq_cp

    mov     x9, sp
    movi    v0.16b, #0
    stp     q0, q0, [x9]
    stp     q0, q0, [x9, #32]
    stp     q0, q0, [x9, #64]
    stp     q0, q0, [x9, #96]

    str     x28, [sp]
    str     x27, [sp, #8]
    add     x9, x27, #0x8000
    str     x9, [sp, #16]
    add     x9, x27, #0x10000
    str     x9, [sp, #24]
    add     x9, x27, #0x180000
    str     x9, [sp, #32]
    str     w24, [sp, #40]
    str     w22, [sp, #44]
    str     w25, [sp, #48]
    mov     w0, w23
    mov     x1, sp
    lsr     w2, w24, #2
    mov     w3, #128
    b       .Lmv_launch_call
.endif

.Lmv_err_args:
    mov     w0, #1
    b       .Lmv_done
.Lmv_err_scratch:
    mov     w0, #2
    b       .Lmv_done
.Lmv_err_weights:
    mov     w0, #3
.Lmv_done:
    .ifdef GB_RESIDENT
    add     sp, sp, #160
    .else
    add     sp, sp, #128
    .endif
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
.size gb_gemv, .-gb_gemv

.ifdef GB_RESIDENT
/*
 * gb_project: resident co-launch for slot14 (GDN qkvz+ba, 12288+64 rows)
 * or slot21 (attention qg+k+v, 8192+512+512 rows).  Validates the main
 * quantized tensor and trailing BF16 slot(s), maps the immutable BF16 rows
 * with gb_weights, and calls the common gb_gemv body with x6/x7 holding
 * the extra mapped pointers. Returns gb_gemv status, 0 on success.
 * gb_project_many takes the same layer, slot, input and output plus a
 * position count in w4 (1..4). Inputs and outputs are position-major
 * with 2048 input floats and 12352 or 9216 output floats per position.
 */
    .text
    .balign 4
    .global gb_project
    .hidden gb_project
    .type gb_project, %function
    .global gb_project_many
    .hidden gb_project_many
    .type gb_project_many, %function
    .macro PR_BF16 slot, rows, bytes, dst
    mov     w0, w19
    mov     w1, #\slot
    bl      q4_tensor
    cbz     x0, .Lpr_bad
    cmp     w1, #30
    b.ne    .Lpr_bad
    cmp     w2, #2048
    b.ne    .Lpr_bad
    cmp     w3, #\rows
    b.ne    .Lpr_bad
    cbnz    x4, .Lpr_bad
    mov     x1, #\bytes
    bl      gb_weights
    cbz     x0, .Lpr_weights
    mov     \dst, x0
    .endm
gb_project:
    mov     w4, #1
gb_project_many:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     w28, w4
    cbz     w28, .Lpr_bad
    cmp     w28, #4
    b.hi    .Lpr_bad

    cmp     w0, #40
    b.hs    .Lpr_bad
    cbz     x2, .Lpr_bad
    cbz     x3, .Lpr_bad
    cmp     w1, #14
    b.eq    .Lpr_main
    cmp     w1, #21
    b.ne    .Lpr_bad
.Lpr_main:
    mov     w19, w0
    mov     w20, w1
    mov     x21, x2
    mov     x22, x3
    mov     w0, w19
    mov     w1, w20
    bl      q4_tensor
    cbz     x0, .Lpr_bad
    mov     x23, x0
    mov     w24, w1
    cmp     w24, #12
    b.eq    .Lpr_type_ok
    cmp     w24, #13
    b.eq    .Lpr_type_ok
    cmp     w24, #23
    b.ne    .Lpr_bad
.Lpr_type_ok:
    cmp     w2, #2048
    b.ne    .Lpr_bad
    cbnz    x4, .Lpr_bad
    cmp     w20, #14
    b.eq    .Lpr_slot14
    cmp     w3, #8192
    b.ne    .Lpr_bad
    mov     x25, #8192
    bl      gb_scratch
    cbz     x0, .Lpr_scratch
    PR_BF16 22, 512, 0x200000, x26
    PR_BF16 23, 512, 0x200000, x27
    b       .Lpr_ready
.Lpr_slot14:
    cmp     w3, #12288
    b.ne    .Lpr_bad
    mov     x25, #12288
    bl      gb_scratch
    cbz     x0, .Lpr_scratch
    PR_BF16 15, 64, 0x40000, x26
    mov     x27, xzr
.Lpr_ready:
    mov     x0, x23
    mov     x1, x21
    mov     w2, #2048
    mov     w3, w24
    mov     x4, x22
    mov     w5, w25
    mov     x6, x26
    mov     x7, x27
    mov     x8, x28
    bl      .Lmv_begin
    b       .Lpr_done
.Lpr_bad:
    mov     w0, #1
    b       .Lpr_done
.Lpr_scratch:
    mov     w0, #2
    b       .Lpr_done
.Lpr_weights:
    mov     w0, #3
.Lpr_done:
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
.size gb_project, .-gb_project
.endif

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

    /* Copy or pack FP32 input (batch * K floats) to scratch X. */
    mov     x0, x21
    mov     x1, x27
    mul     x2, x23, x24
    .ifdef GB_RESIDENT
    bl      gb_pack8
    .else
    lsl     x2, x2, #2
    bl      gb_copy16
    .endif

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
.ifdef GB_RESIDENT
    cmp     w24, #256
    b.ne    .Lhc_grid_down
    add     w2, w25, #15
    lsr     w2, w2, #4                  /* K=256 Q8: 16 rows per CTA */
    b       .Lhc_grid_go
.Lhc_grid_down:
.endif
    lsr     w2, w25, #2                 /* 4 rows per CTA */
.Lhc_grid_go:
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

/*
 * gb_hc_pair / gb_hc_tile / gb_hc_ffn: fused resident hyper-connection
 * pair for a decode token (batch 1) or a prefill tile (batch 1..8).
 *   uint32_t gb_hc_pair(uint32_t layer, uint32_t slot,
 *                       const float *xn, float *x, float *inj)
 *   uint32_t gb_hc_tile(uint32_t layer, uint32_t slot,
 *                       const float *xn, float *x, float *inj,
 *                       uint32_t batch)
 * gb_hc_ffn is the decode FFN entry: w0=layer, x2=xn, x3=x (mixed
 * output), x4=inj, x6=two validated 144-byte shared+router batch nodes;
 * w1=4 and w5=1 are fixed.  x6 is required nonzero (NULL fails with 1
 * before the frame); the nodes are copied into the trailing batch slots
 * and launched as five ordered nodes in one submit (three HC nodes, then
 * shared gate/up+router and shared down).  gb_hc_pair and gb_hc_tile
 * pass x6=0 and launch the normal three-node batch.
 * layer 0..39; slot 1 or 4 selects down (slot, K=8192, M=260) and up
 * (slot+1, K=256, M=8192) Q8_0 tensors.  xn is raw f32[batch*HC*D],
 * packed to scratch+0 and kept at +0x50000 for the fused weighted mean.
 * x receives batch*2048 f32 from scratch+0x20000; inj receives batch
 * quadruples from the trailing down rows at scratch+0x40000+1024+j*1040
 * scaled by 0.25.  Scratch layout: packed X in [0,0x20000), mixed rows
 * in [0x20000,0x30000), raw down rows at +0x40000, raw Xn in
 * [0x50000,0x90000).  The GPU-only packed SiLU X up input lives at
 * gb_intermediate+0, 512 B per row (replaces scratch+0x30000).
 * Mode: GB_RESIDENT injection path; launches ordered batch nodes
 * (down, scale/SiLU/pack, up with weighted mean).  Returns 0 on success,
 * nonzero on error.
 */
.ifdef GB_RESIDENT
    .text
    .balign 4
    .global gb_hc_pair
    .type gb_hc_pair, %function
    .global gb_hc_tile
    .hidden gb_hc_tile
    .type gb_hc_tile, %function
    .global gb_hc_ffn
    .hidden gb_hc_ffn
    .type gb_hc_ffn, %function
    .macro HP_NODE index, wreg, xreg, yreg, m, k, st, id, gx, gy
    add     x11, sp, #(\index * 144)
    str     \wreg, [x11]
    str     \xreg, [x11, #8]
    str     \yreg, [x11, #16]
    mov     w9, #\m
    str     w9, [x11, #24]
    mov     w9, #\k
    str     w9, [x11, #28]
    mov     w9, #\st
    str     w9, [x11, #32]
    GB_NODE \index, #\id, \gx
    mov     w9, \gy
    str     w9, [x11, #140]
    .endm
    .macro HP_CHK k, m
    cbz     x0, .Lhp_err_args
    cmp     w1, #8
    ccmp    x4, #0, #0, eq
    b.ne    .Lhp_err_args
    mov     w9, #\k
    cmp     w2, w9
    b.ne    .Lhp_err_args
    mov     w9, #\m
    cmp     w3, w9
    b.ne    .Lhp_err_args
    .endm
gb_hc_pair:
    mov     w5, #1
    mov     x6, xzr
    b       .Lhp_entry
    .size gb_hc_pair, .-gb_hc_pair
gb_hc_ffn:
    cbz     x6, .Lhp_ffn_err
    mov     w1, #4
    mov     w5, #1
    b       .Lhp_entry
.Lhp_ffn_err:
    mov     w0, #1
    ret
    .size gb_hc_ffn, .-gb_hc_ffn
gb_hc_tile:
    mov     x6, xzr
.Lhp_entry:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #736
    str     x6, [sp, #720]
    mov     w27, w5
    cbz     x2, .Lhp_err_args
    cbz     x3, .Lhp_err_args
    cbz     x4, .Lhp_err_args
    cmp     w0, #40
    b.hs    .Lhp_err_args
    cmp     w1, #4
    ccmp    w1, #1, #4, ne
    b.ne    .Lhp_err_args
    cmp     w27, #1
    b.lo    .Lhp_err_args
    cmp     w27, #8
    b.hi    .Lhp_err_args
    mov     w19, w0
    mov     w20, w1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     w0, w19
    mov     w1, w20
    bl      q4_tensor
    HP_CHK  8192, 260
    mov     x24, x0
    mov     w0, w19
    add     w1, w20, #1
    bl      q4_tensor
    HP_CHK  256, 8192
    mov     x26, x0
    bl      gb_iq_scratch
    cbz     x0, .Lhp_err_scratch
    mov     x25, x0
    mov     x0, x21
    add     x1, x25, #0x50000
    lsl     x2, x27, #15                /* B * HC*D f32 bytes */
    bl      gb_copy16
    mov     x0, x21
    mov     x1, x25
    lsl     x2, x27, #13                /* B * HC*D floats packed for DP4A */
    bl      gb_pack8
    mov     x0, x24
    movz    x1, #((260 * 8704) & 0xffff) /* down rows * block bytes */
    movk    x1, #(((260 * 8704) >> 16) & 0xffff), lsl #16
    bl      gb_weights
    cbz     x0, .Lhp_err_weights
    mov     x24, x0
    mov     x0, x26
    movz    x1, #((8192 * 272) & 0xffff) /* up rows * block bytes */
    movk    x1, #(((8192 * 272) >> 16) & 0xffff), lsl #16
    bl      gb_weights
    cbz     x0, .Lhp_err_weights
    mov     x26, x0
    GB_ZERO_NODES 3
    adrp    x13, gb_intermediate
    ldr     x13, [x13, :lo12:gb_intermediate]
    lsl     w28, w27, #1                /* node 1 grid X = 2*B */
    add     x9, x25, #0x40000
    HP_NODE 0, x24, x25, x9, 260, 8192, 8704, 8, #65, w27
    add     x9, x25, #0x40000
    HP_NODE 1, x9, x9, x13, 8, 0, 0, 3, w28, #1
    add     x10, x25, #0x20000
    HP_NODE 2, x26, x13, x10, 8192, 256, 272, 8, #512, w27
    add     x9, x25, #0x50000
    str     x9, [sp, #(2 * 144 + 40)]   /* raw Xn for fused weighted mean */
    ldr     x0, [sp, #720]
    cbz     x0, .Lhp_launch3
    add     x1, sp, #432
    mov     x2, #288
    bl      gb_copy16
    mov     w1, #5
    b       .Lhp_launch
.Lhp_launch3:
    mov     w1, #3
.Lhp_launch:
    mov     x0, sp
    bl      gb_launch_batch
    cbnz    w0, .Lhp_done
    add     x0, x25, #0x20000
    mov     x1, x22
    lsl     x2, x27, #13                /* B * D f32 bytes */
    bl      gb_copy16
    add     x9, x25, #0x40000
    add     x9, x9, #1024
    mov     x10, x23
    mov     w11, w27
    fmov    v1.4s, #0.25
.Lhp_inj:
    ldr     q0, [x9]
    fmul    v0.4s, v0.4s, v1.4s
    str     q0, [x10], #16
    add     x9, x9, #1040
    subs    w11, w11, #1
    b.ne    .Lhp_inj
    mov     w0, wzr
    b       .Lhp_done
.Lhp_err_args:
    mov     w0, #1
    b       .Lhp_done
.Lhp_err_scratch:
    mov     w0, #2
    b       .Lhp_done
.Lhp_err_weights:
    mov     w0, #3
.Lhp_done:
    add     sp, sp, #736
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
.size gb_hc_tile, .-gb_hc_tile
.endif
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
    .ifdef GB_RESIDENT
    adrp    x2, .Lmv_iq4nl
    add     x2, x2, :lo12:.Lmv_iq4nl
    add     x1, x19, #0x180000
    add     x1, x1, #0x8000
    add     x1, x1, #0x480
    mov     w4, #0
.Lmv_iq4_lut_hi:
    ldrb    w5, [x2, x4]
    mov     w6, #0
.Lmv_iq4_lut_lo:
    ldrb    w7, [x2, x6]
    strb    w7, [x1], #1
    strb    w5, [x1], #1
    add     w6, w6, #1
    cmp     w6, #16
    b.ne    .Lmv_iq4_lut_lo
    add     w4, w4, #1
    cmp     w4, #16
    b.ne    .Lmv_iq4_lut_hi
    .endif
.ifdef GB_RESIDENT
    /* 2048-byte IQ3_S sign-mask table at iq+34432: mask bit i -> FF/00. */
    movz    x12, #0x18, lsl #16
    add     x12, x12, x19
    movz    x13, #34432
    add     x12, x12, x13
    mov     w14, #0
.Lmask_m:
    mov     w15, #0
.Lmask_b:
    lsr     w16, w14, w15
    and     w16, w16, #1
    neg     w16, w16
    and     w16, w16, #0xff
    strb    w16, [x12], #1
    add     w15, w15, #1
    cmp     w15, #8
    b.ne    .Lmask_b
    add     w14, w14, #1
    cmp     w14, #256
    b.ne    .Lmask_m
.endif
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

/*
 * Pack FP32 inputs into DP4A Q8 records (AArch64 NEON, AAPCS64).
 *
 *   void gb_pack8(const float *src, void *dst, uint64_t n)
 *
 * n is a positive multiple of 32; n == 0 or a nonmultiple of 32 returns
 * without writing. Each 32 floats become four 16-byte records
 * [8 signed q bytes, f32 d, 4 zero bytes] sharing d = maxabs(32) / 127 in
 * FP32; q = round-nearest-ties-away(x / d), clamped to [-127,127]. A zero
 * block stores d = 0 and all q = 0. Uses only caller-saved NEON registers
 * (v0-v7, v16-v31); v8-v15 are untouched.
 */
.ifdef GB_RESIDENT
    .text
    .balign 4
    .global gb_pack8
    .type gb_pack8, %function
gb_pack8:
    tst     x2, #31
    b.ne    .Lpk_done
    cbz     x2, .Lpk_done
    movi    v18.16b, #0x81              /* -127 clamp */
    movz    w9, #0x42fe, lsl #16        /* 127.0f */
    fmov    s25, w9
    fmov    s24, #1.0
.Lpk_loop:
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x0], #32

    fabs    v26.4s, v0.4s
    fabs    v27.4s, v1.4s
    fabs    v28.4s, v2.4s
    fabs    v29.4s, v3.4s
    fabs    v30.4s, v4.4s
    fabs    v31.4s, v5.4s
    fabs    v19.4s, v6.4s
    fabs    v16.4s, v7.4s
    fmaxnm  v26.4s, v26.4s, v27.4s
    fmaxnm  v28.4s, v28.4s, v29.4s
    fmaxnm  v30.4s, v30.4s, v31.4s
    fmaxnm  v19.4s, v19.4s, v16.4s
    fmaxnm  v26.4s, v26.4s, v28.4s
    fmaxnm  v30.4s, v30.4s, v19.4s
    fmaxnm  v26.4s, v26.4s, v30.4s
    fmaxnmv s16, v26.4s
    fcmp    s16, #0.0
    b.eq    .Lpk_zero

    fdiv    s16, s16, s25               /* d = maxabs / 127 */
    fdiv    s17, s24, s16               /* precise reciprocal 1 / d */
    dup     v17.4s, v17.s[0]

    fmul    v0.4s, v0.4s, v17.4s
    fmul    v1.4s, v1.4s, v17.4s
    fmul    v2.4s, v2.4s, v17.4s
    fmul    v3.4s, v3.4s, v17.4s
    fmul    v4.4s, v4.4s, v17.4s
    fmul    v5.4s, v5.4s, v17.4s
    fmul    v6.4s, v6.4s, v17.4s
    fmul    v7.4s, v7.4s, v17.4s
    fcvtas  v0.4s, v0.4s
    fcvtas  v1.4s, v1.4s
    fcvtas  v2.4s, v2.4s
    fcvtas  v3.4s, v3.4s
    fcvtas  v4.4s, v4.4s
    fcvtas  v5.4s, v5.4s
    fcvtas  v6.4s, v6.4s
    fcvtas  v7.4s, v7.4s

    sqxtn   v20.4h, v0.4s
    sqxtn   v21.4h, v2.4s
    sqxtn   v22.4h, v4.4s
    sqxtn   v23.4h, v6.4s
    sqxtn2  v20.8h, v1.4s
    sqxtn2  v21.8h, v3.4s
    sqxtn2  v22.8h, v5.4s
    sqxtn2  v23.8h, v7.4s
    sqxtn   v20.8b, v20.8h
    sqxtn   v21.8b, v21.8h
    sqxtn   v22.8b, v22.8h
    sqxtn   v23.8b, v23.8h
    smax    v20.8b, v20.8b, v18.8b
    smax    v21.8b, v21.8b, v18.8b
    smax    v22.8b, v22.8b, v18.8b
    smax    v23.8b, v23.8b, v18.8b
    ins     v20.s[2], v16.s[0]
    ins     v21.s[2], v16.s[0]
    ins     v22.s[2], v16.s[0]
    ins     v23.s[2], v16.s[0]
    stp     q20, q21, [x1], #32
    stp     q22, q23, [x1], #32
    subs    x2, x2, #32
    b.ne    .Lpk_loop
.Lpk_done:
    ret

.Lpk_zero:
    movi    v20.16b, #0
    stp     q20, q20, [x1], #32
    stp     q20, q20, [x1], #32
    subs    x2, x2, #32
    b.ne    .Lpk_loop
    ret
.size gb_pack8, .-gb_pack8
.endif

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
    .ifdef GB_RESIDENT
.Lmv_iq4nl:
    .byte   -127, -104, -83, -65, -49, -35, -22, -10
    .byte   1, 13, 25, 38, 53, 69, 89, 113
    .endif

    .section .bss
    .balign 8
.Lmv_iq_packed:
    .space  8

    .section .note.GNU-stack,"",@progbits
