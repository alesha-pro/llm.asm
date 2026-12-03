    .text

/* void zero_f32_avx2(float *dst x0, uint64 n x1) — cursor in BYTES for the
   NEON path (q-register addressing takes no register shift). */
    .globl zero_f32_avx2
zero_f32_avx2:
    mov     x2, xzr
    mov     x1, x1, lsl #2              /* n bytes */
    movi    v0.2d, #0
1:  add     x3, x2, #32
    cmp     x3, x1
    b.gt    2f
    str     q0, [x0, x2]
    str     q0, [x3, #-16]
    mov     x2, x3
    b       1b
2:  add     x3, x2, #16
    cmp     x3, x1
    b.gt    4f
    str     q0, [x0, x2]
    mov     x2, x3
    b       1b
4:  lsr     x1, x1, #2                  /* float tail */
    mov     x2, x2, lsr #2
5:  cmp     x2, x1
    b.ge    9f
    str     wzr, [x0, x2, lsl #2]
    add     x2, x2, #1
    b       5b
9:  ret

/* void vec_add_f32_avx2(dst x0, src x1, n x2) */
    .globl vec_add_f32_avx2
vec_add_f32_avx2:
    mov     x3, xzr
    mov     x4, x2, lsl #2
1:  add     x5, x3, #16
    cmp     x5, x4
    b.gt    2f
    ldr     q0, [x0, x3]
    ldr     q1, [x1, x3]
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0, x3]
    mov     x3, x5
    b       1b
2:  lsr     x4, x4, #2
    mov     x3, x3, lsr #2
3:  cmp     x3, x4
    b.ge    9f
    ldr     s0, [x0, x3, lsl #2]
    ldr     s1, [x1, x3, lsl #2]
    fadd    s0, s0, s1
    str     s0, [x0, x3, lsl #2]
    add     x3, x3, #1
    b       3b
9:  ret

/* void vec_add3_f32_avx2(dst x0, a x1, b x2, n x3) */
    .globl vec_add3_f32_avx2
vec_add3_f32_avx2:
    mov     x4, xzr
    mov     x5, x3, lsl #2
1:  add     x6, x4, #16
    cmp     x6, x5
    b.gt    2f
    ldr     q0, [x1, x4]
    ldr     q1, [x2, x4]
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0, x4]
    mov     x4, x6
    b       1b
2:  lsr     x5, x5, #2
    mov     x4, x4, lsr #2
3:  cmp     x4, x5
    b.ge    9f
    ldr     s0, [x1, x4, lsl #2]
    ldr     s1, [x2, x4, lsl #2]
    fadd    s0, s0, s1
    str     s0, [x0, x4, lsl #2]
    add     x4, x4, #1
    b       3b
9:  ret

/* =====================================================================
 * void tp_rmsnorm_fwd(out x0, inv_rms x1, x x2, w x3, N x4, D x5, s0=eps)
 *   inv_rms[n] = 1/sqrt(sum_d x^2 / D + eps);  out = x * inv_rms * w
 * ===================================================================== */
    .set RJ_OUT, 0
    .set RJ_IR,  8
    .set RJ_X,   16
    .set RJ_W,   24
    .set RJ_N,   32
    .set RJ_D,   40
    .set RJ_EPS, 48
    .set RJ_SZ,  64

    .globl tp_rmsnorm_fwd
tp_rmsnorm_fwd:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    sub     sp, sp, #RJ_SZ
    str     x0, [sp, #RJ_OUT]
    str     x1, [sp, #RJ_IR]
    str     x2, [sp, #RJ_X]
    str     x3, [sp, #RJ_W]
    str     x4, [sp, #RJ_N]
    str     x5, [sp, #RJ_D]
    str     s0, [sp, #RJ_EPS]
    adrp    x8, rf_worker
    add     x8, x8, :lo12:rf_worker
    mov     x0, x8
    mov     x1, sp
    bl      tp_run
    mov     sp, x29
    ldp     x29, x30, [sp], #96
    ret

rf_worker:                              /* x0=tid x1=n x2=job */
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    mov     x19, x2
    ldr     x20, [x19, #RJ_N]
    ldr     x21, [x19, #RJ_D]           /* n range = [N*tid/n, N*(tid+1)/n) */
    mul     x9, x20, x0
    udiv    x9, x9, x1
    mov     x22, x9                     /* n */
    add     x10, x0, #1
    mul     x10, x20, x10
    udiv    x10, x10, x1
    mov     x23, x10                    /* n1 */
    ldr     x24, [x19, #RJ_OUT]
    ldr     x25, [x19, #RJ_IR]
    ldr     x26, [x19, #RJ_X]
    ldr     x27, [x19, #RJ_W]
    ldr     s8, [x19, #RJ_EPS]
    scvtf   s9, x21
    fmov    s7, #1.0
    fdiv    s9, s7, s9                  /* inv_D */
    lsl     x28, x21, #2                /* D_bytes */
1:  cmp     x22, x23
    b.ge    9f
    mul     x2, x22, x28                /* row byte offset */
    add     x3, x26, x2                 /* x_row */
    add     x4, x24, x2                 /* out_row */
    movi    v0.2d, #0
    mov     x5, xzr
2:  cmp     x5, x28
    b.ge    3f
    ldr     q1, [x3, x5]
    fmla    v0.4s, v1.4s, v1.4s
    add     x5, x5, #16
    b       2b
3:  faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    fmul    s0, s0, s9                  /* mean */
    fadd    s0, s0, s8                  /* + eps */
    fsqrt   s0, s0
    fdiv    s1, s7, s0                  /* 1.0f / rms */
    str     s1, [x25, x22, lsl #2]
    dup     v1.4s, v1.s[0]
    mov     x5, xzr
4:  cmp     x5, x28
    b.ge    8f
    ldr     q2, [x3, x5]
    ldr     q3, [x27, x5]
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v2.4s, v2.4s, v3.4s
    str     q2, [x4, x5]
    add     x5, x5, #16
    b       4b
8:  add     x22, x22, #1
    b       1b
9:  ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

/* =====================================================================
 * void tp_rmsnorm_bwd(dx x0, dw x1, dy x2, x x3, inv_rms x4, w x5,
 *                     N x6, D x7)
 *   dx = r*(dy*w - c*x), c = dot*r^2/D, dot = Σ dy*w*x   (parallel over n)
 *   dw += Σ_n r[n]*(dy*x)                                 (parallel over d)
 * ===================================================================== */
    .set BJ_DX,  0
    .set BJ_DW,  8
    .set BJ_DY,  16
    .set BJ_X,   24
    .set BJ_IR,  32
    .set BJ_W,   40
    .set BJ_N,   48
    .set BJ_D,   56
    .set BJ_SZ,  72

    .globl tp_rmsnorm_bwd
tp_rmsnorm_bwd:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    sub     sp, sp, #BJ_SZ
    str     x0, [sp, #BJ_DX]
    str     x1, [sp, #BJ_DW]
    str     x2, [sp, #BJ_DY]
    str     x3, [sp, #BJ_X]
    str     x4, [sp, #BJ_IR]
    str     x5, [sp, #BJ_W]
    str     x6, [sp, #BJ_N]
    str     x7, [sp, #BJ_D]
    adrp    x8, bd_worker
    add     x8, x8, :lo12:bd_worker
    mov     x0, x8
    mov     x1, sp
    bl      tp_run
    adrp    x8, bw_worker
    add     x8, x8, :lo12:bw_worker
    mov     x0, x8
    mov     x1, sp
    bl      tp_run
    mov     sp, x29
    ldp     x29, x30, [sp], #96
    ret

bd_worker:                              /* dx: parallel over n */
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    mov     x19, x2
    ldr     x20, [x19, #BJ_N]
    ldr     x21, [x19, #BJ_D]
    mul     x9, x20, x0
    udiv    x9, x9, x1
    mov     x22, x9
    add     x10, x0, #1
    mul     x10, x20, x10
    udiv    x10, x10, x1
    mov     x23, x10
    ldr     x24, [x19, #BJ_DX]
    ldr     x25, [x19, #BJ_DY]
    ldr     x26, [x19, #BJ_X]
    ldr     x27, [x19, #BJ_IR]
    ldr     x28, [x19, #BJ_W]
    scvtf   s9, x21
    fmov    s7, #1.0
    fdiv    s9, s7, s9                  /* inv_D */
    lsl     x4, x21, #2                 /* D_bytes */
1:  cmp     x22, x23
    b.ge    9f
    mul     x2, x22, x4
    add     x3, x25, x2                 /* dy_row */
    add     x5, x26, x2                 /* x_row */
    movi    v0.2d, #0
    mov     x6, xzr
2:  cmp     x6, x4
    b.ge    3f
    ldr     q1, [x3, x6]
    ldr     q2, [x28, x6]
    fmul    v1.4s, v1.4s, v2.4s         /* dy*w */
    ldr     q2, [x5, x6]
    fmla    v0.4s, v1.4s, v2.4s
    add     x6, x6, #16
    b       2b
3:  faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    ldr     s2, [x27, x22, lsl #2]      /* r */
    fmul    s3, s2, s2                  /* r^2 */
    fmul    s0, s0, s3
    fmul    s0, s0, s9                  /* c */
    dup     v2.4s, v2.s[0]              /* r */
    dup     v3.4s, v0.s[0]              /* c — it lives in s0, not s3 (s3 = r^2) */
    add     x7, x24, x2                 /* dx_row */
    mov     x6, xzr
4:  cmp     x6, x4
    b.ge    8f
    ldr     q1, [x3, x6]                /* dy */
    ldr     q4, [x28, x6]               /* w */
    fmul    v1.4s, v1.4s, v4.4s         /* dy*w */
    ldr     q5, [x5, x6]                /* x */
    fmls    v1.4s, v3.4s, v5.4s         /* v1 -= c*x */
    fmul    v1.4s, v1.4s, v2.4s         /* r*(...) */
    str     q1, [x7, x6]
    add     x6, x6, #16
    b       4b
8:  add     x22, x22, #1
    b       1b
9:  ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

bw_worker:                              /* dw: parallel over 4-float blocks */
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    mov     x19, x2
    ldr     x20, [x19, #BJ_N]
    ldr     x21, [x19, #BJ_D]
    lsr     x12, x21, #2                /* nblk = D/4 */
    mul     x9, x12, x0
    udiv    x9, x9, x1
    mov     x22, x9                     /* b0 */
    add     x10, x0, #1
    mul     x10, x12, x10
    udiv    x10, x10, x1
    mov     x23, x10                    /* b1 */
    ldr     x24, [x19, #BJ_DW]
    ldr     x25, [x19, #BJ_DY]
    ldr     x26, [x19, #BJ_X]
    ldr     x27, [x19, #BJ_IR]
    lsl     x28, x21, #2                /* D_bytes */
1:  cmp     x22, x23
    b.ge    9f
    lsl     x2, x22, #4                 /* byte off = blk*16 */
    add     x3, x24, x2
    add     x5, x25, x2                 /* dy walk */
    add     x6, x26, x2                 /* x walk */
    ldr     q4, [x3]                    /* accumulate onto existing dw */
    mov     x7, xzr                     /* n */
2:  cmp     x7, x20
    b.ge    3f
    ldr     s0, [x27, x7, lsl #2]
    dup     v0.4s, v0.s[0]              /* r[n] */
    ldr     q1, [x5]
    ldr     q2, [x6]
    fmul    v1.4s, v1.4s, v2.4s         /* dy*x */
    fmla    v4.4s, v1.4s, v0.4s
    add     x5, x5, x28
    add     x6, x6, x28
    add     x7, x7, #1
    b       2b
3:  str     q4, [x3]
    add     x22, x22, #1
    b       1b
9:  ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret
