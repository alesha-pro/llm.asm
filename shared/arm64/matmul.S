/*
 * matmul.S — arm64 port of shared/matmul.asm, FAST_Q8=1 path, ARMv8.0
 * baseline NEON only (Cortex-A72 / RPi4). All ISA variants (v80/v82/v86/v88)
 * use the same sshll+smlal int8 dot path.
 *   int8 dot per 32B block: sshll(2) -> smlal(2) accumulate -> addv -> s32
 *   v1 fp32 / v2 fp16 weight scales (integer half-expander, no FEAT_FP16)
 * ABI: x0..x5 args (rdi..r9), s0 float args, x0/s0 returns.
 */
    .include "constants.inc"

    .text
    .globl matmul_set_fp16
    .globl quantize_x_q8_0
    .globl dequant_row_q8_0
    .globl matmul_q8_0_range
    .globl dot_f32_avx2
    .globl saxpy_f32_avx2

/* void matmul_set_fp16(uint64 is_fp16) */
matmul_set_fp16:
    adrp    x1, g_fp16_scales
    add     x1, x1, :lo12:g_fp16_scales
    cmp     x0, #0
    cset    w0, ne
    str     w0, [x1]
    ret

/* --------------------------------------------------------------------
 * h2f — IEEE half (w0) -> float (s0). Clobbers ONLY x1, x2, s0, s1.
 * -------------------------------------------------------------------- */
    .globl h2f
h2f:
    lsr     x15, x0, #15
    lsl     x15, x15, #31                 /* sign<<31 */
    and     x14, x0, #0x7FFF              /* magnitude */
    and     x0, x0, #0x7C00               /* exp field */
    bic     x14, x14, x0                  /* x14 = mantissa, x0 = exp */
    cbz     x0, .Lh2f_e0
    mov     x1, #0x7C00
    cmp     x0, x1
    b.eq    .Lh2f_inf
    lsl     x0, x0, #13
    lsl     x14, x14, #13
    orr     x0, x0, x14
    mov     x1, #(112 << 23)
    add     x0, x0, x1
    orr     x0, x0, x15
    fmov    s0, w0
    ret
.Lh2f_inf:
    orr     x0, x14, x0                   /* mant | 0x7C00 */
    lsl     x0, x0, #13
    orr     x0, x0, x15
    fmov    s0, w0
    ret
.Lh2f_e0:
    cbnz    x14, .Lh2f_sub
    fmov    s0, w15                       /* +-0 */
    ret
.Lh2f_sub:
    ucvtf   s0, w14
    adrp    x0, mm_c
    add     x0, x0, :lo12:mm_c
    ldr     s1, [x0, #C_2PN24]
    fmul    s0, s0, s1
    cbnz    x15, .Lh2f_negsub
    ret
.Lh2f_negsub:
    fneg    s0, s0
    ret

/* --------------------------------------------------------------------
 * void quantize_x_q8_0(const float *x x0, uint64 K x1)
 * Writes q8_xq[K] int8 + q8_xs[K/32] f32. Exact RNE + [-127,127] clamp.
 * -------------------------------------------------------------------- */
quantize_x_q8_0:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    mov     x19, x0                       /* x ptr */
    lsr     x20, x1, #5                   /* nb */
    adrp    x21, q8_xq
    add     x21, x21, :lo12:q8_xq
    adrp    x22, q8_xs
    add     x22, x22, :lo12:q8_xs
    adrp    x6, mm_c
    add     x6, x6, :lo12:mm_c
    mov     x2, xzr                       /* b */
.Lq_blk:
    cmp     x2, x20
    b.hs    .Lq_done
    movi    v16.2d, #0
    mov     x4, xzr
    mov     x5, x19
.Lq_mx:
    ldr     q0, [x5], #16
    fabs    v0.4s, v0.4s
    fmax    v16.4s, v16.4s, v0.4s
    add     x4, x4, #1
    cmp     x4, #8
    b.lt    .Lq_mx
    fmaxv   s4, v16.4s                    /* max_abs */
    ldr     s1, [x6, #C_1PN127]
    fmul    s5, s4, s1
    str     s5, [x22, x2, lsl #2]         /* scale = max/127 */
    ldr     s2, [x6, #C_127]
    fmov    s3, wzr
    fcmp    s4, s3
    b.ls    .Lq_inv0
    fdiv    s2, s2, s4                    /* inv = 127/max */
    b       .Lq_invok
.Lq_inv0:
    fmov    s2, s3
.Lq_invok:
    mov     x4, xzr
.Lq_st:
    ldr     s0, [x19, x4, lsl #2]
    fmul    s0, s0, s2
    frintn  s0, s0
    fcvtzs  w0, s0
    cmp     w0, #127
    b.gt    .Lq_cpos
    cmp     w0, #-127
    b.ge    .Lq_cok
    mov     w0, #-127
    b       .Lq_cok
.Lq_cpos:
    mov     w0, #127
.Lq_cok:
    strb    w0, [x21, x4]
    add     x4, x4, #1
    cmp     x4, #32
    b.lt    .Lq_st
    add     x21, x21, #32
    add     x19, x19, #128
    add     x2, x2, #1
    b       .Lq_blk
.Lq_done:
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret


/* --------------------------------------------------------------------
 * void quantize_row_q8_0(const float *x x0, ActQ8_0 *y x1, int cols w2)
 * - m4z.  ActQ8_0 producer for the forward-pass GEMV (x86 zapp_llm.asm
 * L897).  Per 32-elem block: amax=max|x|, scale=amax/127 at y[32],
 * q=clamp(round(x*127/amax),-127,127) int8 at y[0..32]; block stride 64B
 * (dot_q8_0_q8_0 reads q@[0], scale@[32]).  Lifts quantize_x_q8_0 logic
 * (mm_c constants); output = ActQ8_0 64B blocks, not the globals. */
    .globl quantize_row_q8_0
quantize_row_q8_0:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    lsr     x21, x2, #5
    adrp    x6, mm_c
    add     x6, x6, :lo12:mm_c
    mov     x22, xzr
.Lqr_blk:
    cmp     x22, x21
    b.hs    .Lqr_done
    movi    v16.2d, #0
    mov     x4, xzr
    mov     x5, x19
.Lqr_mx:
    ldr     q0, [x5], #16
    fabs    v0.4s, v0.4s
    fmax    v16.4s, v16.4s, v0.4s
    add     x4, x4, #1
    cmp     x4, #8
    b.lt    .Lqr_mx
    fmaxv   s4, v16.4s
    ldr     s1, [x6, #C_1PN127]
    fmul    s5, s4, s1
    str     s5, [x20, #32]
    ldr     s2, [x6, #C_127]
    fmov    s3, wzr
    fcmp    s4, s3
    b.ls    .Lqr_inv0
    fdiv    s2, s2, s4
    b       .Lqr_invok
.Lqr_inv0:
    fmov    s2, s3
.Lqr_invok:
    mov     x4, xzr
.Lqr_st:
    ldr     s0, [x19, x4, lsl #2]
    fmul    s0, s0, s2
    frintn  s0, s0
    fcvtzs  w0, s0
    cmp     w0, #127
    b.gt    .Lqr_cpos
    cmp     w0, #-127
    b.ge    .Lqr_cok
    mov     w0, #-127
    b       .Lqr_cok
.Lqr_cpos:
    mov     w0, #127
.Lqr_cok:
    strb    w0, [x20, x4]
    add     x4, x4, #1
    cmp     x4, #32
    b.lt    .Lqr_st
    add     x19, x19, #128
    add     x20, x20, #64
    add     x22, x22, #1
    b       .Lqr_blk
.Lqr_done:
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* --------------------------------------------------------------------
 * void dequant_row_q8_0(row x0, out x1, K x2)
 * -------------------------------------------------------------------- */
dequant_row_q8_0:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    add     x21, x0, x2                   /* scales ptr */
    lsr     x22, x2, #5                   /* nb */
    adrp    x9, g_fp16_scales
    add     x9, x9, :lo12:g_fp16_scales
    ldr     w9, [x9]
    mov     x2, xzr                       /* b */
.Ldr_blk:
    cmp     x2, x22
    b.hs    .Ldr_done
    cbz     w9, .Ldr_s32
    ldrh    w0, [x21, x2, lsl #1]
    bl      h2f
    b       .Ldr_sok
.Ldr_s32:
    ldr     s0, [x21, x2, lsl #2]
.Ldr_sok:
    dup     v0.4s, v0.s[0]
    mov     x3, x2, lsl #7                /* out byte offset = b*128 */
    add     x4, x19, x2, lsl #5           /* row + b*32 */
    add     x5, x20, x3
    ldr     q1, [x4]
    ldr     q2, [x4, #16]
    sshll   v3.8h, v1.8b, #0
    sshll2  v4.8h, v1.16b, #0
    sshll   v5.8h, v2.8b, #0
    sshll2  v6.8h, v2.16b, #0
    sxtl    v7.4s, v3.4h
    sxtl2   v8.4s, v3.8h
    sxtl    v9.4s, v4.4h
    sxtl2   v10.4s, v4.8h
    sxtl    v11.4s, v5.4h
    sxtl2   v12.4s, v5.8h
    sxtl    v13.4s, v6.4h
    sxtl2   v14.4s, v6.8h
    scvtf   v7.4s, v7.4s
    scvtf   v8.4s, v8.4s
    scvtf   v9.4s, v9.4s
    scvtf   v10.4s, v10.4s
    scvtf   v11.4s, v11.4s
    scvtf   v12.4s, v12.4s
    scvtf   v13.4s, v13.4s
    scvtf   v14.4s, v14.4s
    fmul    v7.4s, v7.4s, v0.4s
    fmul    v8.4s, v8.4s, v0.4s
    fmul    v9.4s, v9.4s, v0.4s
    fmul    v10.4s, v10.4s, v0.4s
    fmul    v11.4s, v11.4s, v0.4s
    fmul    v12.4s, v12.4s, v0.4s
    fmul    v13.4s, v13.4s, v0.4s
    fmul    v14.4s, v14.4s, v0.4s
    stp     q7, q8, [x5]
    stp     q9, q10, [x5, #32]
    stp     q11, q12, [x5, #64]
    stp     q13, q14, [x5, #96]
    add     x2, x2, #1
    b       .Ldr_blk
.Ldr_done:
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* --------------------------------------------------------------------
 * void matmul_q8_0_range(W x0, x x1, out x2, K x3, r0 x4, r1 x5)
 *   x-scales always f32; w-scales v1 f32 / v2 f16 per flag.
 *   accum per row: f32 scalar in s8; blocks in ascending order.
 * -------------------------------------------------------------------- */
matmul_q8_0_range:
    stp     x19, x20, [sp, #-128]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    stp     q8, q9, [sp, #96]             /* q8 = f32 accumulator */

    mov     x19, x0                       /* W */
    mov     x21, x2                       /* out */
    mov     x22, x3                       /* K */
    subs    x20, x5, x4                   /* rows */
    ble     .Lmm_exit
    lsl     x7, x4, #2
    add     x21, x21, x7
    adrp    x9, g_fp16_scales
    add     x9, x9, :lo12:g_fp16_scales
    ldr     w9, [x9]
    mov     x28, x9                       /* keep = scales-flag addr unused after */
    cmp     w9, #0
    cset    w10, ne
    str     w10, [sp, #120]               /* is_fp16 */
    mov     x11, #4                       /* K>>4 = fp16 scale bytes */
    mov     x12, #2                       /* scale elem bytes (fallback) */
    cbnz    w10, .Lmm_st
    mov     x11, #3                       /* K>>3 = fp32 scale bytes */
    mov     x12, #4
.Lmm_st:
    lsr     x10, x22, x11
    add     x23, x22, x10                 /* row_stride */
    mov     x27, x12                      /* scale stride per block */
    mul     x7, x4, x23
    add     x24, x19, x7                  /* wcur */
    adrp    x9, q8_xq
    add     x25, x9, :lo12:q8_xq
    adrp    x9, q8_xs
    add     x26, x9, :lo12:q8_xs
    lsr     x29, x22, #5                  /* nb (frame: careful x29 saved below; it's inside stp #80 — reuse) */
    mov     x4, x29                       /* (x29 now nb; saved copy harmless) */

.Lmm_row:
    add     x13, x24, x22                 /* s_cur */
    movi    v8.2d, #0
    mov     x2, xzr                       /* b */
    mov     x3, xzr                       /* byte off */
.Lmm_blk:
    cmp     x2, x4
    b.ge    .Lmm_red
    /* ---- int8 dot of block ---- */
    add     x10, x25, x3
    add     x11, x24, x3
    prfm    pldl1strm, [x10, #32]         /* xq rows are only K bytes: 1 block ahead */
    prfm    pldl1strm, [x11, #128]        /* w streams across rows: 4 blocks ahead.
                                             Measured on Pi4 (A72): prefill +4%, decode
                                             neutral; scale-hoisting variant REGRESSED
                                             decode -32% (kills h2f-under-load-latency
                                             overlap) — see 05-perf-tuning §5. */
    ld1     {v0.16b, v1.16b}, [x10]       /* xq 32B */
    ld1     {v2.16b, v3.16b}, [x11]       /* w  32B */
.if ISA_DOTPROD
    /* FEAT_DotProd (wave 3f): two SDOTs replace the eight SSHLL + eight
       SMLAL of the portable path for the 32-byte int8 block dot — one
       instruction per 4x4 int8 product-sum on A76+ silicon.  Verified
       against the sshll path under qemu-user -cpu cortex-a76 (test_math
       matmul_q8_0 golden, wave 3f); the earlier "qemu sdot bug" note was
       a cortex-a72-profile SIGILL misattribution.  The v80 baseline build
       keeps the portable SSHLL+SMLAL path so one codebase stays safe on
       Cortex-A72 / RPi4. */
    movi    v14.2d, #0
    sdot    v14.4s, v0.16b, v2.16b
    sdot    v14.4s, v1.16b, v3.16b
    addv    s15, v14.4s
    fmov    w0, s15                       /* exact int32 block dot */
.else
    sshll   v4.8h, v0.8b, #0
    sshll2  v5.8h, v0.16b, #0
    sshll   v6.8h, v2.8b, #0
    sshll2  v7.8h, v2.16b, #0
    sshll   v10.8h, v1.8b, #0
    sshll2  v11.8h, v1.16b, #0
    sshll   v12.8h, v3.8b, #0
    sshll2  v13.8h, v3.16b, #0
    movi    v14.2d, #0
    smlal   v14.4s, v4.4h, v6.4h
    smlal2  v14.4s, v4.8h, v6.8h
    smlal   v14.4s, v5.4h, v7.4h
    smlal2  v14.4s, v5.8h, v7.8h
    smlal   v14.4s, v10.4h, v12.4h
    smlal2  v14.4s, v10.8h, v12.8h
    smlal   v14.4s, v11.4h, v13.4h
    smlal2  v14.4s, v11.8h, v13.8h
    addv    s15, v14.4s
    fmov    w0, s15                       /* exact int32 block dot */
.endif
    /* ---- combined scale f = s_w[b] * s_x[b] ---- */
    ldr     w1, [sp, #120]
    cbnz    w1, .Lmm_sc16
    ldr     s1, [x13, x2, lsl #2]         /* fp32 w scale */
    b       .Lmm_scok
.Lmm_sc16:
    mov     x6, x0                        /* park int dot */
    ldrh    w0, [x13, x2, lsl #1]
    bl      h2f
    fmov    s1, s0                        /* w-scale (fp16) -> s1 */
    mov     x0, x6
    b       .Lmm_scok
.Lmm_scok:
    ldr     s2, [x26, x2, lsl #2]         /* x scale f32 */
    fmul    s1, s1, s2
    scvtf   s2, w0                        /* dot -> float */
    fmla    v8.4s, v2.4s, v1.4s           /* lane0 += dot*f ; others 0*0 */
    add     x3, x3, #32
    add     x2, x2, #1
    b       .Lmm_blk
.Lmm_red:
    mov     s0, v8.s[0]
    str     s0, [x21], #4
    add     x24, x24, x23
    subs    x20, x20, #1
    b.ne    .Lmm_row
.Lmm_exit:
    ldp     q8, q9, [sp, #96]
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #128
    ret

/* float dot_f32_avx2(a x0, b x1, n x2) -> s0 */
dot_f32_avx2:
    lsl     x2, x2, #2
    add     x4, x0, x2                      /* end pointer */
    movi    v0.2d, #0
    movi    v1.2d, #0
.Ldt_lp:
    cmp     x0, x4
    b.hs    .Ldt_red
    prfm    pldl1strm, [x0, #64]
    prfm    pldl1strm, [x1, #64]
    ld1     {v2.4s, v3.4s}, [x0], #32
    ld1     {v4.4s, v5.4s}, [x1], #32
    fmla    v0.4s, v2.4s, v4.4s
    fmla    v1.4s, v3.4s, v5.4s
    b       .Ldt_lp
.Ldt_red:
    fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    mov     s1, v0.s[1]                   /* NOT s1==v1.lane0! fold halves */
    fadd    s0, s0, s1
    ret

/* void saxpy_f32_avx2(dst x0, src x1, n x2, alpha s0) */
saxpy_f32_avx2:
    lsl     x2, x2, #2
    dup     v0.4s, v0.s[0]
    add     x4, x0, x2
.Lsx_lp:
    cmp     x0, x4
    b.hs    .Lsx_done
    ld1     {v1.4s, v2.4s}, [x0], #32
    ld1     {v3.4s, v4.4s}, [x1], #32
    fmla    v1.4s, v0.4s, v3.4s
    fmla    v2.4s, v0.4s, v4.4s
    stp     q1, q2, [x0, #-32]
    b       .Lsx_lp
.Lsx_done:
    ret

    .section .rodata
    .align 4
    .set C_127,    0
    .set C_1PN127, 4
    .set C_2PN24,  8
mm_c:
    .float 127.0
    .float 0.007874015748031496
    .float 5.9604644775390625e-8

    .section .bss
    .align 6
g_fp16_scales: .space 8
    .align 6
.globl q8_xq                     /* quantize_x_q8_0 output int8[K] — exported for m4h test / zapp_llm */
q8_xq:  .space 16384
    .align 6
.globl q8_xs                     /* q8_0 x-scales f32[K/32] — exported for m4h test / zapp_llm */
q8_xs:  .space 2048
