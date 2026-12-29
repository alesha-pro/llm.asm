/*
 * GB10 Qwen4 grouped expert dispatcher (AArch64 GAS, AAPCS64).
 * Repository license: MITNC-1.0 (see LICENSE).
 *
 *   uint32_t gb_experts(uint32_t layer, uint32_t slot,
 *                       const float *x, float *dst,
 *                       const uint32_t selected[8])
 *
 * layer is 0..39; slot 7/8 is gate/up (K=2048, M=512, shared input),
 * slot 9 is down (K=512, M=2048, rank-major input).  Stages the selected
 * expert matrices into gb_weights, copies x into the shared GB10 scratch
 * mapping, performs one grouped gb_launch for all 8 ranks, and copies the
 * rank-major output back to dst.  Returns 0 on success, nonzero on invalid
 * arguments or runtime failure.
 *
 * Scratch layout: x at +0x00000, y at +0x10000, 8-entry GPU weight pointer
 * table at +0x120000, interleaved IQ codebook at +0x180000 (initialized by
 * gb_iq_scratch).
 *
 * Kernel args (128 bytes, 8-byte slots):
 *   0 0 (unused; single-matrix W)
 *   1 X, 2 Y, 3 grouped GPU W pointer table
 *   4 K, 5 row_bytes, 6 M, 7 log2(M), 8 input stride in elements
 *   9,10 0, 11 IQ table, 12..15 0
 */

    .text
    .balign 4
    .global gb_experts
    .type gb_experts, %function
gb_experts:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #128

    /* Zero all 128 bytes of kernel args. */
    movi    v0.16b, #0
    stp     q0, q0, [sp]
    stp     q0, q0, [sp, #32]
    stp     q0, q0, [sp, #64]
    stp     q0, q0, [sp, #96]

    mov     x19, x4                     /* selected[8] */
    cbz     x2, .Lex_err_args
    cbz     x3, .Lex_err_args
    cbz     x4, .Lex_err_args
    cmp     w0, #40
    b.hs    .Lex_err_args
    mov     w22, w0                     /* layer */
    mov     w23, w1                     /* slot */
    cmp     w1, #7
    b.eq    .Lex_slot_ok
    cmp     w1, #8
    b.eq    .Lex_slot_ok
    cmp     w1, #9
    b.ne    .Lex_err_args
.Lex_slot_ok:
    mov     x20, x2                     /* CPU input */
    mov     x21, x3                     /* CPU output */

    /* Every selected expert ID must be below 256. */
    mov     x9, x19
    mov     w10, #8
.Lex_ids:
    ldr     w11, [x9], #4
    cmp     w11, #256
    b.hs    .Lex_err_args
    subs    w10, w10, #1
    b.ne    .Lex_ids

    /* Descriptor for the whole 3D expert tensor. */
    mov     w0, w22
    mov     w1, w23
    bl      q4_tensor
    mov     x22, x0                     /* raw tensor base */
    mov     w25, w1                     /* GGML type / kernel ID */
    mov     x26, x4                     /* per-expert byte stride */

    cmp     w23, #9
    b.eq    .Lex_down
    mov     x28, #2048                  /* K */
    mov     x27, #512                   /* M */
    mov     w9, #9
    str     x9, [sp, #56]               /* slot 7: shift for M */
    str     xzr, [sp, #64]              /* slot 8: shared input */
    b       .Lex_geom
.Lex_down:
    mov     x28, #512                   /* K */
    mov     x27, #2048                  /* M */
    mov     w9, #11
    str     x9, [sp, #56]
    mov     w9, #512
    str     x9, [sp, #64]               /* slot 8: rank input stride */
.Lex_geom:
    cbz     x22, .Lex_err_args
    cmp     w2, w28
    b.ne    .Lex_err_args
    cmp     w3, w27
    b.ne    .Lex_err_args

    /* Allowed IQ types 16,17,18,21,22,29; shared row-byte table. */
    cmp     w25, #29
    b.hi    .Lex_err_args
    movz    w9, #0x2067, lsl #16
    lsr     w10, w9, w25
    tbz     w10, #0, .Lex_err_args
    adrp    x9, gb_row_b
    add     x9, x9, :lo12:gb_row_b
    ldrh    w9, [x9, w25, uxtw #1]
    cbz     w9, .Lex_err_args
    lsr     w10, w28, #8                /* K / 256 */
    mul     w9, w9, w10                 /* expected row bytes */
    ldr     x10, [sp, #56]
    lsr     x11, x26, x10               /* rowBytes = stride >> shift */
    mov     w12, w9
    cmp     x11, x12
    b.ne    .Lex_err_args
    lsl     x12, x11, x10
    cmp     x26, x12                    /* stride == rowBytes << shift */
    b.ne    .Lex_err_args

    str     x28, [sp, #32]              /* slot 4: K */
    str     x11, [sp, #40]              /* slot 5: row_bytes */
    str     x27, [sp, #48]              /* slot 6: M */

    bl      gb_iq_scratch
    cbz     x0, .Lex_err_scratch
    mov     x24, x0
    str     x24, [sp, #8]               /* slot 1: X */
    add     x9, x24, #0x10000
    str     x9, [sp, #16]               /* slot 2: Y */
    add     x9, x24, #0x120000
    str     x9, [sp, #24]               /* slot 3: GPU W table */
    add     x9, x24, #0x180000
    str     x9, [sp, #88]               /* slot 11: IQ table */

    /* Copy input: shared K floats, or rank-major 8*K floats for down. */
    ldr     x10, [sp, #64]
    cbnz    x10, .Lex_in_multi
    lsl     x2, x28, #2
    b       .Lex_in_copy
.Lex_in_multi:
    lsl     x2, x28, #5
.Lex_in_copy:
    mov     x0, x20
    mov     x1, x24
    bl      gb_copy16

    /* Resolve the 8 selected experts through gb_weights. */
    add     x23, x24, #0x120000
    mov     x28, #8
.Lex_stage:
    ldr     w12, [x19], #4
    mul     x13, x12, x26
    add     x0, x22, x13
    mov     x1, x26
    bl      gb_weights
    cbz     x0, .Lex_err_weights
    str     x0, [x23], #8
    subs    x28, x28, #1
    b.ne    .Lex_stage

    mov     w0, w25
    mov     x1, sp
    lsl     w2, w27, #1                 /* 8*M/4 = 2*M CTAs */
    mov     w3, #128
    bl      gb_launch
    cbnz    w0, .Lex_done

    add     x0, x24, #0x10000
    mov     x1, x21
    lsl     x2, x27, #5                 /* 8*M floats */
    bl      gb_copy16
    mov     w0, wzr
    b       .Lex_done

.Lex_err_args:
    mov     w0, #1
    b       .Lex_done
.Lex_err_scratch:
    mov     w0, #2
    b       .Lex_done
.Lex_err_weights:
    mov     w0, #3
.Lex_done:
    add     sp, sp, #128
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
.size gb_experts, .-gb_experts

    .section .note.GNU-stack,"",@progbits
