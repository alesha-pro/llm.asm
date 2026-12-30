/*
 * AArch64 mixed-quant row dot products for Qwen4 GGUF weights.
 *
 * ABI (AAPCS64):
 *   float q4_dot(const void *row, const float *x, uint32_t n, uint32_t type)
 *       x0=row, x1=activations, w2=n (positive multiple of 256), w3=ggml type.
 *       Returns the FP32 dot product in s0. Unsupported types or invalid n
 *       return a quiet NaN without touching memory.
 *   void q4_gemv(const void *rows, const float *x, uint32_t n, uint32_t type,
 *                float *dst, uint32_t rows)
 *       x0=row base, x1=activations, w2=n, w3=type, x4=dst, w5=rows.
 *       Calls q4_dot for each contiguous row using the exact ggml row byte
 *       size. Unsupported types or invalid n write quiet NaN to every dst.
 *
 * Dequantization layouts are adapted from ggml-quants.c and the lookup tables
 * in quant.inc are adapted from ggml-common.h in llama.cpp tag b13171
 * (https://github.com/ggml-org/llama.cpp).
 * Adapted source license notice:
 *
 * MIT License
 *
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

.text
.include "quant.inc"

/* GB10 kernel IQ codebook: packed signs (128 B) then grids (33792 B). */
.ifdef GB10
.global gb_iq_signs
.type gb_iq_signs, @object
.set gb_iq_signs, .Lksigns_iq2xs
.size gb_iq_signs, 128
.global gb_iq_grids
.type gb_iq_grids, @object
.set gb_iq_grids, .Liq2xxs_grid
.size gb_iq_grids, 33792
.endif

.text

/* GET_SCALE_MIN base, idx, outc, outm: get_scale_min_k4() from ggml. */
.macro GET_SCALE_MIN base, idx, outc, outm
    cmp \idx, #4
    b.hs .Lgsm_hi\@
    ldrb \outc, [\base, \idx]
    add x8, \idx, #4
    ldrb \outm, [\base, x8]
    and \outc, \outc, #63
    and \outm, \outm, #63
    b .Lgsm_done\@
.Lgsm_hi\@:
    add x8, \idx, #4
    ldrb \outc, [\base, x8]
    and \outc, \outc, #15
    sub x8, \idx, #4
    ldrb w8, [\base, x8]
    lsr w8, w8, #6
    orr \outc, \outc, w8, lsl #4
    add x8, \idx, #4
    ldrb \outm, [\base, x8]
    lsr \outm, \outm, #4
    ldrb w8, [\base, \idx]
    lsr w8, w8, #6
    orr \outm, \outm, w8, lsl #4
.Lgsm_done\@:
.endm

/* IQ1M_GROUP qs_shift, hmask, hshift, hbit, hreg, dlreg */
.macro IQ1M_GROUP qs_shift, hmask, hshift, hbit, hreg, dlreg
    ubfx w16, w12, #\qs_shift, #8
    and w17, \hreg, #\hmask
    orr w16, w16, w17, lsl #\hshift
    lsl x16, x16, #3
    add x16, x5, x16
    tst \hreg, #\hbit
    fcsel s7, s6, s5, ne
    mov w17, #8
.Liq1m_j\@:
    ldrsb w0, [x16], #1
    scvtf s3, w0
    fadd s3, s3, s7
    fmul s3, s3, \dlreg
    str s3, [x1], #4
    subs w17, w17, #1
    b.ne .Liq1m_j\@
.endm

/* DOT_BLOCK_FUNCTION name, dequant, elems, block_bytes, buf_bytes */
.macro DOT_BLOCK_FUNCTION name, dequant, elems, block_bytes, buf_bytes
\name:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    stp x19, x20, [sp, #-16]!
    stp x21, x22, [sp, #-16]!
    stp d8, d9, [sp, #-16]!
    sub sp, sp, #\buf_bytes
    mov x19, x0
    mov x20, x1
    mov x21, x2
    fmov d8, xzr
.Lblk_loop_\@:
    mov x0, x19
    mov x1, sp
    bl \dequant
    mov x0, sp
    mov x1, x20
    mov x2, #\elems
    bl .Ldot_buf
    fcvt d0, s0
    fadd d8, d8, d0
    add x19, x19, #\block_bytes
    add x20, x20, #(\elems * 4)
    subs x21, x21, #\elems
    b.ne .Lblk_loop_\@
    fcvt s0, d8
    add sp, sp, #\buf_bytes
    ldp d8, d9, [sp], #16
    ldp x21, x22, [sp], #16
    ldp x19, x20, [sp], #16
    ldp x29, x30, [sp], #16
    ret
.endm

.global q4_dot
.type q4_dot, %function
q4_dot:
.Lq4_dot_local:
    mov w2, w2
    mov w3, w3
    cbz x2, .Ldot_nan
    tst w2, #255
    b.ne .Ldot_nan
    cmp x3, #0
    b.eq .Ldot_f32
    cmp x3, #8
    b.eq .Ldot_q8_0
    cmp x3, #12
    b.eq .Ldot_q4_k
    cmp x3, #13
    b.eq .Ldot_q5_k
    cmp x3, #14
    b.eq .Ldot_q6_k
    cmp x3, #16
    b.eq .Ldot_iq2_xxs
    cmp x3, #17
    b.eq .Ldot_iq2_xs
    cmp x3, #18
    b.eq .Ldot_iq3_xxs
    cmp x3, #21
    b.eq .Ldot_iq3_s
    cmp x3, #22
    b.eq .Ldot_iq2_s
    cmp x3, #23
    b.eq .Ldot_iq4_xs
    cmp x3, #29
    b.eq .Ldot_iq1_m
    cmp x3, #30
    b.eq .Ldot_bf16
.Ldot_nan:
    movz w0, #0x7fc0, lsl #16
    fmov s0, w0
    ret
.size q4_dot, .-q4_dot

.global q4_gemv
.type q4_gemv, %function
q4_gemv:
    mov w2, w2
    mov w3, w3
    mov w5, w5
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    stp x19, x20, [sp, #-16]!
    stp x21, x22, [sp, #-16]!
    stp x23, x24, [sp, #-16]!
    stp x25, x26, [sp, #-16]!
    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    mov x24, x5
    cbz x24, .Lgemv_done
    cbz x21, .Lgemv_nan
    tst w2, #255
    b.ne .Lgemv_nan
    cmp x22, #0
    b.eq .Lgemv_rb_f32
    cmp x22, #8
    b.eq .Lgemv_rb_q8
    cmp x22, #12
    b.eq .Lgemv_rb_q4k
    cmp x22, #13
    b.eq .Lgemv_rb_q5k
    cmp x22, #14
    b.eq .Lgemv_rb_q6k
    cmp x22, #16
    b.eq .Lgemv_rb_iq2xxs
    cmp x22, #17
    b.eq .Lgemv_rb_iq2xs
    cmp x22, #18
    b.eq .Lgemv_rb_iq3xxs
    cmp x22, #21
    b.eq .Lgemv_rb_iq3s
    cmp x22, #22
    b.eq .Lgemv_rb_iq2s
    cmp x22, #23
    b.eq .Lgemv_rb_iq4xs
    cmp x22, #29
    b.eq .Lgemv_rb_iq1m
    cmp x22, #30
    b.eq .Lgemv_rb_bf16
    b .Lgemv_nan
.Lgemv_rb_f32:
    lsl x25, x21, #2
    b .Lgemv_loop
.Lgemv_rb_bf16:
    lsl x25, x21, #1
    b .Lgemv_loop
.Lgemv_rb_q8:
    lsr x25, x21, #5
    mov x26, #34
    mul x25, x25, x26
    b .Lgemv_loop
.Lgemv_rb_q4k:
    lsr x25, x21, #8
    mov x26, #144
    mul x25, x25, x26
    b .Lgemv_loop
.Lgemv_rb_q5k:
    lsr x25, x21, #8
    mov x26, #176
    mul x25, x25, x26
    b .Lgemv_loop
.Lgemv_rb_q6k:
    lsr x25, x21, #8
    mov x26, #210
    mul x25, x25, x26
    b .Lgemv_loop
.Lgemv_rb_iq2xxs:
    lsr x25, x21, #8
    mov x26, #66
    mul x25, x25, x26
    b .Lgemv_loop
.Lgemv_rb_iq2xs:
    lsr x25, x21, #8
    mov x26, #74
    mul x25, x25, x26
    b .Lgemv_loop
.Lgemv_rb_iq3xxs:
    lsr x25, x21, #8
    mov x26, #98
    mul x25, x25, x26
    b .Lgemv_loop
.Lgemv_rb_iq3s:
    lsr x25, x21, #8
    mov x26, #110
    mul x25, x25, x26
    b .Lgemv_loop
.Lgemv_rb_iq2s:
    lsr x25, x21, #8
    mov x26, #82
    mul x25, x25, x26
    b .Lgemv_loop
.Lgemv_rb_iq4xs:
    lsr x25, x21, #8
    mov x26, #136
    mul x25, x25, x26
    b .Lgemv_loop
.Lgemv_rb_iq1m:
    lsr x25, x21, #8
    mov x26, #56
    mul x25, x25, x26
    b .Lgemv_loop
.Lgemv_loop:
    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    bl .Lq4_dot_local
    str s0, [x23], #4
    add x19, x19, x25
    subs x24, x24, #1
    b.ne .Lgemv_loop
    b .Lgemv_done
.Lgemv_nan:
    movz w0, #0x7fc0, lsl #16
.Lgemv_nan_loop:
    str w0, [x23], #4
    subs x24, x24, #1
    b.ne .Lgemv_nan_loop
.Lgemv_done:
    ldp x25, x26, [sp], #16
    ldp x23, x24, [sp], #16
    ldp x21, x22, [sp], #16
    ldp x19, x20, [sp], #16
    ldp x29, x30, [sp], #16
    ret
.size q4_gemv, .-q4_gemv

/* Accumulate dot(buffer, activation, count) with count a multiple of 8. */
.Ldot_buf:
    movi v0.4s, #0
    movi v1.4s, #0
    mov x3, x2
.Ldot_buf_loop:
    ld1 {v2.4s}, [x0], #16
    ld1 {v3.4s}, [x1], #16
    fmla v0.4s, v2.4s, v3.4s
    ld1 {v4.4s}, [x0], #16
    ld1 {v5.4s}, [x1], #16
    fmla v1.4s, v4.4s, v5.4s
    subs x3, x3, #8
    b.ne .Ldot_buf_loop
    fadd v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp v0.4s, v0.4s, v0.4s
    ret

.Ldot_f32:
    movi v0.4s, #0
    movi v1.4s, #0
    mov x3, x2
.Ldot_f32_loop:
    ld1 {v2.4s}, [x0], #16
    ld1 {v3.4s}, [x1], #16
    fmla v0.4s, v2.4s, v3.4s
    ld1 {v4.4s}, [x0], #16
    ld1 {v5.4s}, [x1], #16
    fmla v1.4s, v4.4s, v5.4s
    subs x3, x3, #8
    b.ne .Ldot_f32_loop
    fadd v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp v0.4s, v0.4s, v0.4s
    ret

.Ldot_bf16:
    movi v0.4s, #0
    movi v1.4s, #0
    mov x3, x2
.Ldot_bf16_loop:
    ld1 {v2.8h}, [x0], #16
    ushll v3.4s, v2.4h, #15
    shl v3.4s, v3.4s, #1
    ushll2 v4.4s, v2.8h, #15
    shl v4.4s, v4.4s, #1
    ld1 {v5.4s}, [x1], #16
    ld1 {v6.4s}, [x1], #16
    fmla v0.4s, v3.4s, v5.4s
    fmla v1.4s, v4.4s, v6.4s
    subs x3, x3, #8
    b.ne .Ldot_bf16_loop
    fadd v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp v0.4s, v0.4s, v0.4s
    ret

DOT_BLOCK_FUNCTION .Ldot_q8_0, .Ldequant_q8_0, 32, 34, 128
DOT_BLOCK_FUNCTION .Ldot_q4_k, .Ldequant_q4_k, 256, 144, 1024
DOT_BLOCK_FUNCTION .Ldot_q5_k, .Ldequant_q5_k, 256, 176, 1024
DOT_BLOCK_FUNCTION .Ldot_q6_k, .Ldequant_q6_k, 256, 210, 1024
DOT_BLOCK_FUNCTION .Ldot_iq2_xxs, .Ldequant_iq2_xxs, 256, 66, 1024
DOT_BLOCK_FUNCTION .Ldot_iq2_xs, .Ldequant_iq2_xs, 256, 74, 1024
DOT_BLOCK_FUNCTION .Ldot_iq3_xxs, .Ldequant_iq3_xxs, 256, 98, 1024
DOT_BLOCK_FUNCTION .Ldot_iq3_s, .Ldequant_iq3_s, 256, 110, 1024
DOT_BLOCK_FUNCTION .Ldot_iq2_s, .Ldequant_iq2_s, 256, 82, 1024
DOT_BLOCK_FUNCTION .Ldot_iq4_xs, .Ldequant_iq4_xs, 256, 136, 1024
DOT_BLOCK_FUNCTION .Ldot_iq1_m, .Ldequant_iq1_m, 256, 56, 1024

.Ldequant_q8_0:
    ldr h1, [x0]
    fcvt s0, h1
    add x0, x0, #2
    mov x2, #32
.Ldq8_l:
    ldrsb w3, [x0], #1
    scvtf s1, w3
    fmul s1, s1, s0
    str s1, [x1], #4
    subs x2, x2, #1
    b.ne .Ldq8_l
    ret

.Ldequant_q4_k:
    ldr h1, [x0]
    fcvt s0, h1
    ldr h2, [x0, #2]
    fcvt s1, h2
    add x2, x0, #4
    add x3, x0, #16
    mov x4, #4
    mov x5, #0
.Ldq4k_chunk:
    GET_SCALE_MIN x2, x5, w6, w7
    ucvtf s2, w6
    fmul s2, s0, s2
    ucvtf s3, w7
    fmul s3, s1, s3
    add x9, x5, #1
    GET_SCALE_MIN x2, x9, w6, w7
    ucvtf s4, w6
    fmul s4, s0, s4
    ucvtf s5, w7
    fmul s5, s1, s5
    mov x10, #32
.Ldq4k_l:
    ldrb w11, [x3], #1
    and w12, w11, #0xf
    ucvtf s6, w12
    fmul s6, s6, s2
    fsub s6, s6, s3
    str s6, [x1]
    lsr w13, w11, #4
    ucvtf s7, w13
    fmul s7, s7, s4
    fsub s7, s7, s5
    str s7, [x1, #128]
    add x1, x1, #4
    subs x10, x10, #1
    b.ne .Ldq4k_l
    add x1, x1, #128
    add x5, x5, #2
    subs x4, x4, #1
    b.ne .Ldq4k_chunk
    ret

.Ldequant_q5_k:
    ldr h1, [x0]
    fcvt s0, h1
    ldr h2, [x0, #2]
    fcvt s1, h2
    add x2, x0, #4
    add x3, x0, #48
    add x13, x0, #16
    mov x4, #4
    mov x5, #0
    mov x14, #1
    mov x15, #2
.Ldq5k_chunk:
    GET_SCALE_MIN x2, x5, w6, w7
    ucvtf s2, w6
    fmul s2, s0, s2
    ucvtf s3, w7
    fmul s3, s1, s3
    add x9, x5, #1
    GET_SCALE_MIN x2, x9, w6, w7
    ucvtf s4, w6
    fmul s4, s0, s4
    ucvtf s5, w7
    fmul s5, s1, s5
    mov x9, x13
    mov x10, #32
.Ldq5k_l:
    ldrb w11, [x3], #1
    ldrb w12, [x9], #1
    and w8, w11, #0xf
    and w6, w12, w14
    cmp w6, #0
    cset w6, ne
    add w8, w8, w6, lsl #4
    ucvtf s6, w8
    fmul s6, s6, s2
    fsub s6, s6, s3
    str s6, [x1]
    lsr w8, w11, #4
    and w6, w12, w15
    cmp w6, #0
    cset w6, ne
    add w8, w8, w6, lsl #4
    ucvtf s7, w8
    fmul s7, s7, s4
    fsub s7, s7, s5
    str s7, [x1, #128]
    add x1, x1, #4
    subs x10, x10, #1
    b.ne .Ldq5k_l
    add x1, x1, #128
    lsl x14, x14, #2
    lsl x15, x15, #2
    add x5, x5, #2
    subs x4, x4, #1
    b.ne .Ldq5k_chunk
    ret

.Ldequant_q6_k:
    ldr h1, [x0, #208]
    fcvt s0, h1
    mov x2, x0
    add x3, x0, #128
    add x4, x0, #192
    mov x5, x1
    mov x6, #2
.Ldq6k_half:
    mov x9, x2
    mov x10, x3
    mov x12, x4
    mov x7, #2
.Ldq6k_part:
    mov x11, #16
.Ldq6k_l:
    ldrb w13, [x9]
    ldrb w14, [x9, #32]
    ldrb w15, [x10]
    add x9, x9, #1
    add x10, x10, #1
    and w16, w13, #0xf
    and w17, w15, #3
    orr w16, w16, w17, lsl #4
    sub w16, w16, #32
    scvtf s1, w16
    ldrsb w17, [x12, #0]
    scvtf s2, w17
    fmul s2, s0, s2
    fmul s1, s2, s1
    str s1, [x5]
    and w16, w14, #0xf
    lsr w17, w15, #2
    and w17, w17, #3
    orr w16, w16, w17, lsl #4
    sub w16, w16, #32
    scvtf s1, w16
    ldrsb w17, [x12, #2]
    scvtf s2, w17
    fmul s2, s0, s2
    fmul s1, s2, s1
    str s1, [x5, #128]
    lsr w16, w13, #4
    lsr w17, w15, #4
    and w17, w17, #3
    orr w16, w16, w17, lsl #4
    sub w16, w16, #32
    scvtf s1, w16
    ldrsb w17, [x12, #4]
    scvtf s2, w17
    fmul s2, s0, s2
    fmul s1, s2, s1
    str s1, [x5, #256]
    lsr w16, w14, #4
    lsr w17, w15, #6
    and w17, w17, #3
    orr w16, w16, w17, lsl #4
    sub w16, w16, #32
    scvtf s1, w16
    ldrsb w17, [x12, #6]
    scvtf s2, w17
    fmul s2, s0, s2
    fmul s1, s2, s1
    str s1, [x5, #384]
    add x5, x5, #4
    subs x11, x11, #1
    b.ne .Ldq6k_l
    add x12, x12, #1
    subs x7, x7, #1
    b.ne .Ldq6k_part
    add x2, x2, #64
    add x3, x3, #32
    add x4, x4, #8
    add x5, x5, #384
    subs x6, x6, #1
    b.ne .Ldq6k_half
    ret

.Ldequant_iq2_xxs:
    ldr h1, [x0]
    fcvt s0, h1
    adrp x2, .Liq2xxs_grid
    add x2, x2, :lo12:.Liq2xxs_grid
    adrp x3, .Lksigns_iq2xs
    add x3, x3, :lo12:.Lksigns_iq2xs
    add x4, x0, #2
    mov x5, #8
.Ldiq2xxs_ib:
    ldr x6, [x4], #8
    mov w7, w6
    lsr x8, x6, #32
    lsr w9, w8, #28
    ucvtf s1, w9
    fmov s2, #0.5
    fadd s1, s1, s2
    fmul s1, s0, s1
    fmov s2, #0.25
    fmul s1, s1, s2
    mov w10, w8
    mov w14, #4
.Ldiq2xxs_l:
    and w12, w7, #255
    lsr w7, w7, #8
    ldr x13, [x2, x12, lsl #3]
    and w11, w10, #127
    lsr w10, w10, #7
    ldrb w11, [x3, x11]
    mov w15, #8
.Ldiq2xxs_j:
    and w16, w13, #255
    tst w11, #1
    cneg w16, w16, ne
    scvtf s2, w16
    fmul s2, s2, s1
    str s2, [x1], #4
    lsr x13, x13, #8
    lsr w11, w11, #1
    subs w15, w15, #1
    b.ne .Ldiq2xxs_j
    subs w14, w14, #1
    b.ne .Ldiq2xxs_l
    subs x5, x5, #1
    b.ne .Ldiq2xxs_ib
    ret

.Ldequant_iq2_xs:
    ldr h1, [x0]
    fcvt s0, h1
    adrp x2, .Liq2xs_grid
    add x2, x2, :lo12:.Liq2xs_grid
    adrp x3, .Lksigns_iq2xs
    add x3, x3, :lo12:.Lksigns_iq2xs
    add x4, x0, #2
    add x5, x0, #66
    mov x6, #8
.Ldiq2xs_ib:
    ldrb w7, [x5], #1
    and w8, w7, #15
    ucvtf s3, w8
    fmov s4, #0.5
    fadd s3, s3, s4
    fmul s3, s0, s3
    fmov s4, #0.25
    fmul s3, s3, s4
    fmov s1, s3
    lsr w8, w7, #4
    ucvtf s3, w8
    fmov s4, #0.5
    fadd s3, s3, s4
    fmul s3, s0, s3
    fmov s4, #0.25
    fmul s3, s3, s4
    fmov s2, s3
    mov w8, #4
.Ldiq2xs_l:
    ldrh w9, [x4], #2
    cmp w8, #2
    fcsel s3, s1, s2, gt
    and w11, w9, #511
    lsr w12, w9, #9
    ldr x13, [x2, x11, lsl #3]
    ldrb w14, [x3, x12]
    mov w15, #8
.Ldiq2xs_j:
    and w16, w13, #255
    tst w14, #1
    cneg w16, w16, ne
    scvtf s4, w16
    fmul s4, s4, s3
    str s4, [x1], #4
    lsr x13, x13, #8
    lsr w14, w14, #1
    subs w15, w15, #1
    b.ne .Ldiq2xs_j
    subs w8, w8, #1
    b.ne .Ldiq2xs_l
    subs x6, x6, #1
    b.ne .Ldiq2xs_ib
    ret

.Ldequant_iq2_s:
    ldr h1, [x0]
    fcvt s0, h1
    adrp x2, .Liq2s_grid
    add x2, x2, :lo12:.Liq2s_grid
    adrp x3, .Lksigns_iq2xs
    add x3, x3, :lo12:.Lksigns_iq2xs
    add x4, x0, #2
    add x5, x0, #66
    add x6, x0, #34
    add x7, x0, #74
    mov x8, #8
.Ldiq2s_ib:
    ldrb w9, [x7], #1
    ldrb w10, [x5], #1
    and w11, w9, #15
    ucvtf s3, w11
    fmov s4, #0.5
    fadd s3, s3, s4
    fmul s3, s0, s3
    fmov s4, #0.25
    fmul s3, s3, s4
    fmov s1, s3
    lsr w11, w9, #4
    ucvtf s3, w11
    fmov s4, #0.5
    fadd s3, s3, s4
    fmul s3, s0, s3
    fmov s4, #0.25
    fmul s3, s3, s4
    fmov s2, s3
    mov w12, #4
.Ldiq2s_l:
    ldrb w13, [x4], #1
    and w11, w10, #3
    lsl w11, w11, #8
    orr w13, w13, w11
    lsr w10, w10, #2
    ldr x16, [x2, x13, lsl #3]
    ldrb w14, [x6], #1
    cmp w12, #2
    fcsel s3, s1, s2, gt
    mov w15, #8
.Ldiq2s_j:
    and w17, w16, #255
    tst w14, #1
    cneg w17, w17, ne
    scvtf s4, w17
    fmul s4, s4, s3
    str s4, [x1], #4
    lsr x16, x16, #8
    lsr w14, w14, #1
    subs w15, w15, #1
    b.ne .Ldiq2s_j
    subs w12, w12, #1
    b.ne .Ldiq2s_l
    subs x8, x8, #1
    b.ne .Ldiq2s_ib
    ret

.Ldequant_iq3_xxs:
    ldr h1, [x0]
    fcvt s0, h1
    adrp x2, .Liq3xxs_grid
    add x2, x2, :lo12:.Liq3xxs_grid
    adrp x3, .Lksigns_iq2xs
    add x3, x3, :lo12:.Lksigns_iq2xs
    add x4, x0, #2
    add x5, x0, #66
    mov x6, #8
.Ldiq3xxs_ib:
    ldr w7, [x5], #4
    lsr w8, w7, #28
    ucvtf s2, w8
    fmov s3, #0.5
    fadd s2, s2, s3
    fmul s2, s0, s2
    fmov s3, #0.5
    fmul s1, s2, s3
    mov w8, w7
    mov w9, #4
.Ldiq3xxs_l:
    and w10, w8, #127
    lsr w8, w8, #7
    ldrb w11, [x3, x10]
    ldrb w12, [x4], #1
    ldrb w13, [x4], #1
    ldr w14, [x2, x12, lsl #2]
    ldr w15, [x2, x13, lsl #2]
    mov w16, #4
.Ldiq3xxs_g1:
    and w17, w14, #255
    tst w11, #1
    cneg w17, w17, ne
    scvtf s2, w17
    fmul s2, s2, s1
    str s2, [x1], #4
    lsr w14, w14, #8
    lsr w11, w11, #1
    subs w16, w16, #1
    b.ne .Ldiq3xxs_g1
    mov w16, #4
.Ldiq3xxs_g2:
    and w17, w15, #255
    tst w11, #1
    cneg w17, w17, ne
    scvtf s2, w17
    fmul s2, s2, s1
    str s2, [x1], #4
    lsr w15, w15, #8
    lsr w11, w11, #1
    subs w16, w16, #1
    b.ne .Ldiq3xxs_g2
    subs w9, w9, #1
    b.ne .Ldiq3xxs_l
    subs x6, x6, #1
    b.ne .Ldiq3xxs_ib
    ret

.Ldequant_iq3_s:
    ldr h1, [x0]
    fcvt s0, h1
    adrp x2, .Liq3s_grid
    add x2, x2, :lo12:.Liq3s_grid
    add x4, x0, #2
    add x5, x0, #66
    add x6, x0, #74
    add x7, x0, #106
    mov x8, #4
.Ldiq3s_pair:
    ldrb w9, [x7], #1
    and w0, w9, #15
    lsl w0, w0, #1
    add w0, w0, #1
    ucvtf s4, w0
    fmul s1, s0, s4
    lsr w0, w9, #4
    lsl w0, w0, #1
    add w0, w0, #1
    ucvtf s4, w0
    fmul s2, s0, s4
    mov w10, #2
.Ldiq3s_half:
    ldrb w11, [x5], #1
    mov w12, #4
.Ldiq3s_l:
    ldrb w13, [x4], #1
    ldrb w14, [x4], #1
    and w15, w11, #1
    lsl w15, w15, #8
    orr w13, w13, w15
    and w16, w11, #2
    lsl w16, w16, #7
    orr w14, w14, w16
    lsr w11, w11, #2
    ldr w15, [x2, x13, lsl #2]
    ldr w16, [x2, x14, lsl #2]
    ldrb w17, [x6], #1
    cmp w10, #2
    fcsel s3, s1, s2, eq
    mov w9, #4
.Ldiq3s_g1:
    and w0, w15, #255
    tst w17, #1
    cneg w0, w0, ne
    scvtf s4, w0
    fmul s4, s4, s3
    str s4, [x1], #4
    lsr w15, w15, #8
    lsr w17, w17, #1
    subs w9, w9, #1
    b.ne .Ldiq3s_g1
    mov w9, #4
.Ldiq3s_g2:
    and w0, w16, #255
    tst w17, #1
    cneg w0, w0, ne
    scvtf s4, w0
    fmul s4, s4, s3
    str s4, [x1], #4
    lsr w16, w16, #8
    lsr w17, w17, #1
    subs w9, w9, #1
    b.ne .Ldiq3s_g2
    subs w12, w12, #1
    b.ne .Ldiq3s_l
    subs w10, w10, #1
    b.ne .Ldiq3s_half
    subs x8, x8, #1
    b.ne .Ldiq3s_pair
    ret

.Ldequant_iq4_xs:
    ldr h1, [x0]
    fcvt s0, h1
    ldrh w4, [x0, #2]
    adrp x2, .Lkvalues_iq4nl
    add x2, x2, :lo12:.Lkvalues_iq4nl
    add x3, x0, #4
    add x5, x0, #8
    mov x6, #8
    mov x7, #0
.Ldiq4xs_ib:
    lsr w8, w7, #1
    ldrb w8, [x3, x8]
    and w9, w7, #1
    lsl w9, w9, #2
    lsr w8, w8, w9
    and w8, w8, #0xf
    lsl w10, w7, #1
    lsr w11, w4, w10
    and w11, w11, #3
    orr w8, w8, w11, lsl #4
    sub w8, w8, #32
    scvtf s1, w8
    fmul s1, s0, s1
    mov x15, #16
.Ldiq4xs_j:
    ldrb w12, [x5], #1
    and w13, w12, #0xf
    ldrsb w14, [x2, x13]
    scvtf s2, w14
    fmul s2, s2, s1
    str s2, [x1]
    lsr w13, w12, #4
    ldrsb w14, [x2, x13]
    scvtf s2, w14
    fmul s2, s2, s1
    str s2, [x1, #64]
    add x1, x1, #4
    subs x15, x15, #1
    b.ne .Ldiq4xs_j
    add x1, x1, #64
    add x7, x7, #1
    subs x6, x6, #1
    b.ne .Ldiq4xs_ib
    ret

.Ldequant_iq1_m:
    ldrh w2, [x0, #48]
    ldrh w3, [x0, #50]
    ldrh w4, [x0, #52]
    ldrh w5, [x0, #54]
    lsr w6, w2, #12
    lsr w7, w3, #8
    and w7, w7, #0x00f0
    orr w6, w6, w7
    lsr w7, w4, #4
    and w7, w7, #0x0f00
    orr w6, w6, w7
    and w7, w5, #0xf000
    orr w6, w6, w7
    sub sp, sp, #16
    str w6, [sp]
    ldr h1, [sp]
    add sp, sp, #16
    fcvt s0, h1
    fmov s5, #0.125
    fneg s6, s5
    mov x2, x0
    add x3, x0, #32
    add x4, x0, #48
    adrp x5, .Liq1s_grid
    add x5, x5, :lo12:.Liq1s_grid
    mov x6, #8
    mov x7, #0
.Ldiq1m_ib:
    lsr w8, w7, #1
    lsl w8, w8, #1
    ldrh w9, [x4, x8]
    and w10, w7, #1
    lsl w11, w10, #2
    lsl w10, w10, #1
    add w10, w10, w11
    lsr w11, w9, w10
    and w11, w11, #7
    lsl w11, w11, #1
    add w11, w11, #1
    ucvtf s1, w11
    fmul s1, s0, s1
    add w16, w10, #3
    lsr w11, w9, w16
    and w11, w11, #7
    lsl w11, w11, #1
    add w11, w11, #1
    ucvtf s2, w11
    fmul s2, s0, s2
    ldr w12, [x2], #4
    ldrh w13, [x3], #2
    and w14, w13, #0xff
    lsr w15, w13, #8
    IQ1M_GROUP 0, 7, 8, 0x08, w14, s1
    IQ1M_GROUP 8, 0x70, 4, 0x80, w14, s1
    IQ1M_GROUP 16, 7, 8, 0x08, w15, s2
    IQ1M_GROUP 24, 0x70, 4, 0x80, w15, s2
    add x7, x7, #1
    subs x6, x6, #1
    b.ne .Ldiq1m_ib
    ret

.section .note.GNU-stack,"",@progbits
