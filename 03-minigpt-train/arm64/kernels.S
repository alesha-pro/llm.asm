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
    add     x9, x2, #16
    str     q0, [x0, x9]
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
    .set BJ_SZ,  80   /* 16-aligned: SP alignment check */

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

/* =====================================================================
 * void tp_rope_batch(x x0, cos x1, sin x2, B x3, T x4, H x5, hd x6,
 *                    is_bwd x7)  — parallel over BT tokens (x86 parity).
 *   fwd:  x1' = x1*c - x2*s ; x2' = x2*c + x1*s
 *   bwd:  x1' = x1*c + x2*s ; x2' = x2*c - x1*s
 * ===================================================================== */
    .set OJ_X,    0
    .set OJ_COS,  8
    .set OJ_SIN,  16
    .set OJ_BT,   24
    .set OJ_T,    32
    .set OJ_HD,   40
    .set OJ_H,    56
    .set OJ_BWD,  48
    .set OJ_SZ,   80              /* keep the sp 16-aligned through tp_run (AAPCS64) */

    .globl tp_rope_batch
tp_rope_batch:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    sub     sp, sp, #OJ_SZ
    str     x0, [sp, #OJ_X]
    str     x1, [sp, #OJ_COS]
    str     x2, [sp, #OJ_SIN]
    mul     x9, x3, x4
    str     x9, [sp, #OJ_BT]
    str     x4, [sp, #OJ_T]
    str     x6, [sp, #OJ_HD]
    str     x7, [sp, #OJ_BWD]
    lsl     x10, x5, #2                 /* head_bytes = H*4 floats? no: keep H raw */
    mov     x10, x5
    str     x10, [sp, #OJ_H]
    adrp    x8, ob_worker
    add     x8, x8, :lo12:ob_worker
    mov     x0, x8
    mov     x1, sp
    bl      tp_run
    mov     sp, x29
    ldp     x29, x30, [sp], #96
    ret

ob_worker:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    mov     x19, x2                     /* job */
    ldr     x20, [x19, #OJ_BT]
    mul     x9, x20, x0
    udiv    x9, x9, x1
    mov     x21, x9                     /* n */
    add     x10, x0, #1
    mul     x10, x20, x10
    udiv    x10, x10, x1
    mov     x22, x10                    /* n1 */
    ldr     x23, [x19, #OJ_BWD]
    ldr     x6, [x19, #OJ_HD]
    lsr     x24, x6, #1
    lsl     x24, x24, #2                /* half_bytes */
    lsl     x25, x6, #2                 /* head_bytes */
    ldr     x26, [x19, #OJ_H]           /* H */
    ldr     x4, [x19, #OJ_T]
    mul     x27, x26, x25               /* tok_bytes */
    ldr     x28, [x19, #OJ_X]
1:  cmp     x21, x22
    b.ge    9f
    udiv    x9, x21, x4
    msub    x9, x9, x4, x21             /* t = n % T */
    mul     x9, x9, x24
    ldr     x10, [x19, #OJ_COS]
    add     x10, x10, x9
    ldr     x11, [x19, #OJ_SIN]
    add     x11, x11, x9
    stp     x10, x11, [sp, #96]
    mul     x9, x21, x27
    add     x12, x28, x9                /* x_tok walk */
    mov     x13, x26
2:  ldr     x10, [sp, #96]              /* cos_t — reload (inner walk clobbers none of x10/x11? it uses x14/x15/v-regs; hoist-safe, reload anyway) */
    ldr     x11, [sp, #104]
    add     x14, x12, x24
    mov     x15, xzr
3:  cmp     x15, x24
    b.ge    5f
    ldr     q0, [x12, x15]
    ldr     q1, [x14, x15]
    ldr     q2, [x10, x15]
    ldr     q3, [x11, x15]
    fmul    v4.4s, v0.4s, v2.4s
    fmul    v5.4s, v1.4s, v2.4s
    cbnz    x23, 4f
    fmls    v4.4s, v1.4s, v3.4s
    fmla    v5.4s, v0.4s, v3.4s
    b       6f
4:  fmla    v4.4s, v1.4s, v3.4s
    fmls    v5.4s, v0.4s, v3.4s
6:  str     q4, [x12, x15]
    str     q5, [x14, x15]
    add     x15, x15, #16
    b       3b
5:  add     x12, x12, x25
    subs    x13, x13, #1
    b.ne    2b
    add     x21, x21, #1
    b       1b
9:  ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

/* =====================================================================
 * tp_swiglu_fwd(act x0, gate x1, up x2, n x3): act = silu(gate)*up
 * tp_swiglu_bwd(dg x0, du x1, da x2, gate x3, up x4, n x5)
 *   x86 formulas with e=exp(-|g|), inv=1/(1+e), sig=(g<0?e:1)*inv,
 *   oms=(g<0?1:e)*inv:  d_up = da*g*sig ; d_gate = da*u*sig*(1+g*oms)
 * Parallel over 4-float blocks. fast_expf_avx2: v0 in/out, clobbers
 * v1..v5, v15, x9 — live values live in v6..v12 and callee regs.
 * ===================================================================== */
    .set WJ_A,   0
    .set WJ_G,   8
    .set WJ_U,   16
    .set WJ_DA,  24
    .set WJ_UP,  32
    .set WJ_N,   40
    .set WJ_SZ,  48

    .globl tp_swiglu_fwd
tp_swiglu_fwd:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    sub     sp, sp, #WJ_SZ
    str     x0, [sp, #WJ_A]
    str     x1, [sp, #WJ_G]
    str     x2, [sp, #WJ_U]
    str     xzr, [sp, #WJ_DA]
    str     xzr, [sp, #WJ_UP]
    str     x3, [sp, #WJ_N]
    adrp    x8, swf_worker
    add     x8, x8, :lo12:swf_worker
    mov     x0, x8
    mov     x1, sp
    bl      tp_run
    mov     sp, x29
    ldp     x29, x30, [sp], #80
    ret

    .globl tp_swiglu_bwd
tp_swiglu_bwd:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    sub     sp, sp, #WJ_SZ
    str     x0, [sp, #WJ_A]
    str     x1, [sp, #WJ_G]
    str     x2, [sp, #WJ_U]
    str     x3, [sp, #WJ_DA]
    str     x4, [sp, #WJ_UP]
    str     x5, [sp, #WJ_N]
    adrp    x8, swb_worker
    add     x8, x8, :lo12:swb_worker
    mov     x0, x8
    mov     x1, sp
    bl      tp_run
    mov     sp, x29
    ldp     x29, x30, [sp], #80
    ret

/* live-value discipline: fast_expf_avx2 clobbers v0..v5, v8..v11, v15 and
   x9 (silu_mul_avx2's own q8..q11 frame saves prove it). Both workers park
   the live vectors on the frame across the call and reload every iteration;
   constants come from this file's rodata (mc_f is math.o-internal).
   Blend idiom (from silu_mul_avx2, battle-tested): mask = fcmgt zero, g —
   i.e. lanes where g < 0; bsl mask, A, B picks A on g<0 lanes, B elsewhere. */
    .set WK_G,    112
    .set WK_DA,   128
    .set WK_U,    144

swf_worker:                             /* act = g * sig * u, sig = num/(1+e) */
    stp     x19, x20, [sp, #-176]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    mov     x19, x2
    ldr     x20, [x19, #WJ_N]
    lsr     x9, x20, #2
    mul     x10, x9, x0
    udiv    x21, x10, x1                /* b0 */
    add     x10, x0, #1
    mul     x10, x9, x10
    udiv    x22, x10, x1                /* b1 */
    ldr     x23, [x19, #WJ_A]
    ldr     x24, [x19, #WJ_G]
    ldr     x25, [x19, #WJ_U]
1:  cmp     x21, x22
    b.ge    9f
    lsl     x26, x21, #4              /* CALLEE reg: bl fast_expf eats x0-x8 */
    ldr     q6, [x24, x26]
    stur    q6, [sp, #WK_G]
    ldr     q7, [x25, x26]
    stur    q7, [sp, #WK_U]
    /* e = expf(-|g|) */
    adrp    x9, kw_abs                 /* page-local pairing is a layout */
    add     x9, x9, :lo12:kw_abs       /* trap — address every constant */
    ldr     q8, [x9]
    adrp    x9, kw_sign
    add     x9, x9, :lo12:kw_sign
    ldr     q9, [x9]
    and     v0.16b, v6.16b, v8.16b
    eor     v0.16b, v0.16b, v9.16b
    bl      fast_expf_avx2              /* v0 = e */
    ldur    q6, [sp, #WK_G]
    ldur    q7, [sp, #WK_U]
    adrp    x9, kw_one
    add     x9, x9, :lo12:kw_one
    ldr     q10, [x9]
    movi    v11.2d, #0
    fcmgt   v11.4s, v11.4s, v6.4s       /* lanes g < 0 */
    bsl     v11.16b, v0.16b, v10.16b    /* num = g<0 ? e : 1  (BSL: Dd=mask, 1-lanes keep Vn) */
    fadd    v0.4s, v0.4s, v10.4s        /* den = 1 + e */
    fdiv    v1.4s, v10.4s, v0.4s        /* inv */
    fmul    v11.4s, v11.4s, v1.4s       /* sig */
    fmul    v6.4s, v6.4s, v11.4s        /* silu */
    fmul    v6.4s, v6.4s, v7.4s         /* * u */
    str     q6, [x23, x26]
    add     x21, x21, #1
    b       1b
9:  ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #176
    ret

swb_worker:
    stp     x19, x20, [sp, #-176]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    mov     x19, x2
    ldr     x20, [x19, #WJ_N]
    lsr     x9, x20, #2
    mul     x10, x9, x0
    udiv    x21, x10, x1
    add     x10, x0, #1
    mul     x10, x9, x10
    udiv    x22, x10, x1
    ldr     x23, [x19, #WJ_A]           /* d_gate out */
    ldr     x24, [x19, #WJ_G]           /* d_up out */
    ldr     x25, [x19, #WJ_U]           /* d_act in */
    ldr     x26, [x19, #WJ_DA]          /* gate in */
    ldr     x27, [x19, #WJ_UP]          /* up in */
1:  cmp     x21, x22
    b.ge    9f
    lsl     x28, x21, #4              /* callee-safe across the expf call */
    ldr     q6, [x26, x28]
    stur    q6, [sp, #WK_G]
    ldr     q7, [x25, x28]
    stur    q7, [sp, #WK_DA]
    ldr     q9, [x27, x28]
    stur    q9, [sp, #WK_U]
    adrp    x9, kw_abs                 /* page-local pairing is a layout */
    add     x9, x9, :lo12:kw_abs       /* trap — address every constant */
    ldr     q8, [x9]
    adrp    x9, kw_sign
    add     x9, x9, :lo12:kw_sign
    ldr     q9, [x9]
    and     v0.16b, v6.16b, v8.16b
    eor     v0.16b, v0.16b, v9.16b
    bl      fast_expf_avx2
    ldur    q6, [sp, #WK_G]
    ldur    q7, [sp, #WK_DA]
    ldur    q9, [sp, #WK_U]
    adrp    x9, kw_one
    add     x9, x9, :lo12:kw_one
    ldr     q10, [x9]
    movi    v11.2d, #0
    fcmgt   v11.4s, v11.4s, v6.4s       /* m = g<0 */
    mov     v12.16b, v0.16b             /* e */
    fadd    v0.4s, v0.4s, v10.4s
    fdiv    v13.4s, v10.4s, v0.4s       /* inv */
    mov     v1.16b, v11.16b
    bsl     v1.16b, v10.16b, v12.16b    /* num = m ? e : 1  (BSL: Dd=mask, 1-lanes take Vm) */
    fmul    v1.4s, v1.4s, v13.4s        /* sig */
    mov     v2.16b, v12.16b
    bit     v2.16b, v11.16b, v10.16b    /* m ? 1 : e */
    fmul    v2.4s, v2.4s, v13.4s        /* oms = 1 - sig */
    fmul    v3.4s, v6.4s, v1.4s         /* silu */
    fmul    v3.4s, v3.4s, v7.4s         /* d_up = d_act * silu */
    str     q3, [x24, x28]
    mov     v4.16b, v10.16b
    fmla    v4.4s, v6.4s, v2.4s         /* 1 + g*oms */
    fmul    v4.4s, v4.4s, v1.4s         /* * sig */
    fmul    v4.4s, v4.4s, v9.4s         /* * u */
    fmul    v4.4s, v4.4s, v7.4s         /* * d_act */
    str     q4, [x23, x28]
    add     x21, x21, #1
    b       1b
9:  ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #176
    ret

    .section .rodata
    .align 4
kw_abs:  .word 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff
kw_sign: .word 0x80000000, 0x80000000, 0x80000000, 0x80000000
kw_one:  .word 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
    .text

/* =====================================================================
 * wave 2b — tp_vec_scale / tp_adamw_range / tp_mha_fwd.
 * arm64 ABI note (x86 used stack slots + xmm for the same overflow; the
 * ported entries take the tail args in x8 / s-registers, documented here):
 *   tp_vec_scale   (x x0, n x1, s0=scale)
 *   tp_adamw_range (p x0, g x1, m x2, v x3, n x4, s0=lr, s1=wd,
 *                   s2=inv_bc1, s3=inv_bc2)
 *   tp_mha_fwd     (Q x0, K x1, V x2, P x3, out x4, B x5, T x6, H x7,
 *                   x8=hd, s0=scale)
 * ===================================================================== */
    .set VJ_X,  16
    .set VJ_N,  24
    .set VJ_SC, 32
    .set VJ_SZ, 40

    .globl tp_vec_scale
tp_vec_scale:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    str     x0, [sp, #VJ_X]
    str     x1, [sp, #VJ_N]
    str     s0, [sp, #VJ_SC]
    adrp    x8, vs_worker
    add     x8, x8, :lo12:vs_worker
    mov     x0, x8
    mov     x1, sp
    bl      tp_run
    ldp     x29, x30, [sp], #48
    ret

vs_worker:                              /* x0=tid x1=n x2=job — bare frame */
    ldr     x3, [x2, #VJ_X]
    ldr     x4, [x2, #VJ_N]
    ldr     s0, [x2, #VJ_SC]
    dup     v1.4s, v0.s[0]
    lsr     x7, x4, #2                  /* nblk: 16B-aligned block split —
                                           float-index splits land mid-16B
                                           and overlap the neighbouring tid */
    mul     x5, x7, x0
    udiv    x5, x5, x1
    add     x6, x0, #1
    mul     x6, x7, x6
    udiv    x6, x6, x1
    lsl     x5, x5, #4                  /* byte lo */
    lsl     x6, x6, #4                  /* byte hi */
1:  cmp     x5, x6
    b.ge    2f
    ldr     q0, [x3, x5]
    fmul    v0.4s, v0.4s, v1.4s
    str     q0, [x3, x5]
    add     x5, x5, #16
    b       1b
2:  sub     x6, x4, x7, lsl #2          /* tail floats N - nblk*4 */
    cbz     x6, 9f
    sub     x8, x1, #1
    cmp     x0, x8
    b.ne    9f                          /* only the last thread takes it */
    lsl     x7, x7, #4
    sub     x6, x6, #1
3:  ldr     s2, [x3, x7]
    fmul    s2, s2, s0
    str     s2, [x3, x7]
    add     x7, x7, #4
    subs    x6, x6, #1
    b.ge    3b
9:  ret

    .set AJ_P,   0
    .set AJ_G,   8
    .set AJ_M,   16
    .set AJ_V,   24
    .set AJ_N,   32
    .set AJ_DEC, 40
    .set AJ_STP, 44
    .set AJ_IB2, 48
    .set AJ_SZ,  64

    .globl tp_adamw_range
tp_adamw_range:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    sub     sp, sp, #AJ_SZ
    str     x0, [sp, #AJ_P]
    str     x1, [sp, #AJ_G]
    str     x2, [sp, #AJ_M]
    str     x3, [sp, #AJ_V]
    str     x4, [sp, #AJ_N]
    fmul    s4, s0, s1
    fmov    s5, #1.0
    fsub    s5, s5, s4                  /* decay_mult = 1 - lr*wd */
    fmul    s6, s0, s2                  /* step_size  = lr*inv_bc1 */
    str     s5, [sp, #AJ_DEC]
    str     s6, [sp, #AJ_STP]
    str     s3, [sp, #AJ_IB2]
    adrp    x8, ad_worker
    add     x8, x8, :lo12:ad_worker
    mov     x0, x8
    mov     x1, sp
    bl      tp_run
    mov     sp, x29
    ldp     x29, x30, [sp], #64
    ret

ad_worker:
    stp     x21, x22, [sp, #-48]!       /* uses callee regs — save the set */
    stp     x23, x24, [sp, #16]
    stp     x25, x26, [sp, #32]
    ldr     x22, [x2, #AJ_P]
    ldr     x23, [x2, #AJ_G]
    ldr     x24, [x2, #AJ_M]
    ldr     x25, [x2, #AJ_V]
    ldr     x7,  [x2, #AJ_N]
    ldr     s0, [x2, #AJ_DEC]
    ldr     s1, [x2, #AJ_STP]
    ldr     s2, [x2, #AJ_IB2]
    dup     v0.4s, v0.s[0]              /* decay */
    dup     v1.4s, v1.s[0]              /* step  */
    dup     v2.4s, v2.s[0]              /* inv_bc2 */
    adrp    x9, ka_c                       /* one page-relative base for a */
    add     x9, x9, :lo12:ka_c             /* CONTIGUOUS const block — the */
    ldr     q3, [x9]                       /* +16/+32... stay inside ka_c's */
    ldr     q4, [x9, #16]                  /* own span, unlike the kw_* */
    ldr     q5, [x9, #32]                  /* single-symbol adrp cases     */
    ldr     q6, [x9, #48]
    ldr     q7, [x9, #64]
    lsr     x10, x7, #2                 /* nblk: aligned block split */
    mul     x5, x10, x0
    udiv    x5, x5, x1
    add     x6, x0, #1
    mul     x6, x10, x6
    udiv    x6, x6, x1
    lsl     x5, x5, #4
    lsl     x6, x6, #4
1:  cmp     x5, x6
    b.ge    2f
    ldr     q8,  [x23, x5]              /* g */
    ldr     q9,  [x24, x5]              /* m */
    ldr     q10, [x25, x5]              /* v */
    ldr     q11, [x22, x5]              /* p */
    fmul    v12.4s, v3.4s, v9.4s                 /* b1*m */
    fmla    v12.4s, v4.4s, v8.4s                 /* m' = b1*m + (1-b1)*g */
    fmul    v14.4s, v8.4s, v8.4s                 /* g^2 */
    fmul    v13.4s, v5.4s, v10.4s                /* b2*v */
    fmla    v13.4s, v6.4s, v14.4s                /* v' = b2*v + (1-b2)*g^2 */
    str     q12, [x24, x5]
    str     q13, [x25, x5]
    fmul    v14.4s, v13.4s, v2.4s                /* v_hat */
    fsqrt   v14.4s, v14.4s
    fadd    v14.4s, v14.4s, v7.4s       /* sqrt(v_hat) + eps */
    fdiv    v15.4s, v12.4s, v14.4s      /* m_hat / den */
    fmul    v15.4s, v15.4s, v1.4s       /* * step */
    fmul    v11.4s, v11.4s, v0.4s       /* p * decay */
    fsub    v11.4s, v11.4s, v15.4s
    str     q11, [x22, x5]
    add     x5, x5, #16
    b       1b
2:  sub     x11, x7, x10, lsl #2        /* tail floats */
    cbz     x11, 9f
    sub     x12, x1, #1
    cmp     x0, x12
    b.ne    9f                          /* last thread only */
    lsl     x10, x10, #4
    sub     x11, x11, #1
    /* s0..s7 alias the broadcast/const vectors already live:
       s0=decay s1=step s2=inv_bc2 s3=b1 s4=1-b1 s5=b2 s6=1-b2 s7=eps */
3:  ldr     s11, [x22, x10]             /* p */
    ldr     s12, [x23, x10]             /* g */
    ldr     s13, [x24, x10]             /* m */
    ldr     s14, [x25, x10]             /* v */
    fmul    s15, s3, s13                /* b1*m */
    fmul    s16, s4, s12                /* (1-b1)*g */
    fadd    s15, s15, s16               /* m' */
    fmul    s16, s12, s12               /* g^2 */
    fmul    s17, s5, s14                /* b2*v */
    fmul    s18, s6, s16                /* (1-b2)*g^2 */
    fadd    s17, s17, s18               /* v' */
    str     s15, [x24, x10]
    str     s17, [x25, x10]
    fmul    s16, s17, s2                /* v_hat */
    fsqrt   s16, s16
    fadd    s16, s16, s7                /* +eps */
    fdiv    s15, s15, s16
    fmul    s15, s15, s1                /* *step */
    fmul    s11, s11, s0                /* p*decay */
    fsub    s11, s11, s15
    str     s11, [x22, x10]
    add     x10, x10, #4
    subs    x11, x11, #1
    b.ge    3b
9:  ldp     x25, x26, [sp, #32]
    ldp     x23, x24, [sp, #16]
    ldp     x21, x22, [sp], #48
    ret

/* =====================================================================
 * tp_mha_fwd — parallel over (b,h); per query row i:
 *   scores[j<=i] = dot(q_i,k_j)*scale ; softmax ; out_i = sum_j p_j v_j
 *   (future positions are NOT touched: P is a [T,T] causal row buffer)
 * ===================================================================== */
    .set MJ_Q,    0
    .set MJ_K,    8
    .set MJ_V,    16
    .set MJ_P,    24
    .set MJ_OUT,  32
    .set MJ_B,    40
    .set MJ_T,    48
    .set MJ_H,    56
    .set MJ_HD,   64
    .set MJ_SC,   72
    .set MJ_SZ,   80

    .globl tp_mha_fwd
tp_mha_fwd:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    sub     sp, sp, #MJ_SZ
    str     x0, [sp, #MJ_Q]
    str     x1, [sp, #MJ_K]
    str     x2, [sp, #MJ_V]
    str     x3, [sp, #MJ_P]
    str     x4, [sp, #MJ_OUT]
    str     x5, [sp, #MJ_B]
    str     x6, [sp, #MJ_T]
    str     x7, [sp, #MJ_H]
    str     x8, [sp, #MJ_HD]
    str     s0, [sp, #MJ_SC]
    adrp    x8, mh_worker
    add     x8, x8, :lo12:mh_worker
    mov     x0, x8
    mov     x1, sp
    bl      tp_run
    mov     sp, x29
    ldp     x29, x30, [sp], #96
    ret

mh_worker:
    stp     x19, x20, [sp, #-192]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    /* locals: 96 i | 104 bh1 | 112 D_b | 120 T_b | 128 q_bh | 136 k_bh
               144 v_bh | 152 out_bh | 160 p_bh */
    mov     x19, x2
    ldr     x23, [x19, #MJ_H]
    ldr     x24, [x19, #MJ_T]
    ldr     x25, [x19, #MJ_HD]
    ldr     x9,  [x19, #MJ_B]
    mul     x26, x9, x23                    /* total_bh */
    mul     x9, x26, x0
    udiv    x20, x9, x1                     /* bh */
    add     x9, x0, #1
    mul     x9, x26, x9
    udiv    x9, x9, x1
    str     x9, [sp, #104]                  /* bh1 */
    mul     x22, x23, x25
    lsl     x22, x22, #2                    /* D_bytes */
    str     x22, [sp, #112]
    lsl     x9, x24, #2
    str     x9, [sp, #120]                  /* T_bytes */
.bh_lp:
    ldr     x9, [sp, #104]
    cmp     x20, x9
    b.ge    .Lmh_done
    udiv    x9, x20, x23                    /* b */
    msub    x10, x9, x23, x20               /* h */
    ldr     x11, [sp, #112]
    mul     x12, x9, x24
    mul     x12, x12, x11                   /* b*T*D_b */
    lsl     x13, x25, #2
    mul     x13, x10, x13                   /* h*hd*4 */
    add     x12, x12, x13                   /* head_off */
    ldr     x14, [x19, #MJ_Q]
    add     x14, x14, x12
    str     x14, [sp, #128]
    ldr     x14, [x19, #MJ_K]
    add     x14, x14, x12
    str     x14, [sp, #136]
    ldr     x14, [x19, #MJ_V]
    add     x14, x14, x12
    str     x14, [sp, #144]
    ldr     x14, [x19, #MJ_OUT]
    add     x14, x14, x12
    str     x14, [sp, #152]
    mul     x14, x24, x24                   /* T*T */
    lsl     x14, x14, #2                    /* *4 */
    mul     x14, x14, x20                   /* *bh */
    ldr     x15, [x19, #MJ_P]
    add     x14, x14, x15
    str     x14, [sp, #160]                 /* p_bh */
    mov     x9, xzr
    str     x9, [sp, #96]                   /* i = 0 */
.Lmh_i:
    ldr     x27, [sp, #96]
    cmp     x27, x24
    b.ge    .Lmh_bh_next
    mul     x28, x27, x22                   /* i*D_b */
    ldr     x17, [sp, #120]
    mul     x17, x27, x17
    ldr     x18, [sp, #160]
    add     x18, x18, x17                   /* p_row */
    /* scores */
    mov     x16, xzr
    ldr     x14, [sp, #136]
.Lmh_jsc:
    cmp     x16, x27
    b.gt    .Lmh_sm
    ldr     x1, [sp, #128]
    add     x1, x1, x28
    mov     x2, x14
    lsl     x4, x25, #2                     /* hd bytes */
    movi    v0.2d, #0
    mov     x5, xzr
1:  cmp     x5, x4
    b.ge    2f
    ldr     q1, [x1, x5]
    ldr     q2, [x2, x5]
    fmla    v0.4s, v1.4s, v2.4s
    add     x5, x5, #16
    b       1b
2:  faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    ldr     w9, [x19, #MJ_SC]
    fmov    s1, w9
    fmul    s0, s0, s1
    str     s0, [x18, x16, lsl #2]
    add     x14, x14, x22
    add     x16, x16, #1
    b       .Lmh_jsc
.Lmh_sm:
    str     x18, [sp, #168]                 /* p_row is in a scratch reg — the
                                               softmax call eats x9..x18 */
    mov     x0, x18
    add     x1, x27, #1                     /* len = i+1 */
    bl      softmax_avx2
    ldur    x18, [sp, #168]
    /* zero out_i (hd floats); x27 = i, x28 = i*D_b */
    ldr     x1, [sp, #152]
    add     x1, x1, x28
    lsr     x3, x25, #2                     /* hd/4 blocks */
    movi    v0.2d, #0
    mov     x5, xzr
3:  cmp     x5, x3
    b.ge    4f
    str     q0, [x1, x5, lsl #4]
    add     x5, x5, #1
    b       3b
4:  /* PV accumulate */
    mov     x16, xzr
    ldr     x14, [sp, #144]
.Lmh_jv:
    cmp     x16, x27
    b.gt    .Lmh_i_next
    ldr     s2, [x18, x16, lsl #2]
    dup     v2.4s, v2.s[0]                  /* p_j */
    ldr     x6, [sp, #152]
    add     x6, x6, x28
    lsl     x4, x25, #2
    mov     x5, xzr
5:  cmp     x5, x4
    b.ge    6f
    ldr     q0, [x6, x5]
    ldr     q1, [x14, x5]
    fmla    v0.4s, v1.4s, v2.4s
    str     q0, [x6, x5]
    add     x5, x5, #16
    b       5b
6:  add     x14, x14, x22
    add     x16, x16, #1
    b       .Lmh_jv
.Lmh_i_next:
    add     x27, x27, #1
    str     x27, [sp, #96]
    b       .Lmh_i
.Lmh_bh_next:
    add     x20, x20, #1
    b       .bh_lp
.Lmh_done:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #192
    ret

    .section .rodata
    .align 4
ka_c:                                     /* b1, 1-b1, b2, 1-b2, eps */
    .word 0x3f666666, 0x3f666666, 0x3f666666, 0x3f666666
    .word 0x3dcccccd, 0x3dcccccd, 0x3dcccccd, 0x3dcccccd
    .word 0x3f7fbe77, 0x3f7fbe77, 0x3f7fbe77, 0x3f7fbe77
    .word 0x3a83126f, 0x3a83126f, 0x3a83126f, 0x3a83126f
    .word 0x322bcc77, 0x322bcc77, 0x322bcc77, 0x322bcc77
    .text

/* =====================================================================
 * wave 2c — tp_mha_bwd, tp_grad_norm, rng_next_u64, init_normal_f32,
 * init_ones_f32, compute_lr.
 * ABI (x86 used stack slots for the same overflow):
 *   tp_mha_bwd(do x0, Q x1, K x2, V x3, P x4, dQ x5, dK x6, dV x7,
 *              x8=B, x9=T, x10=H, x11=hd, s0=scale)
 *   tp_grad_norm(grads x0, n x1) -> s0
 *   rng_next_u64(state x0) -> x0
 *   init_normal_f32(dst x0, n x1, s0=std, x2=rng)
 *   init_ones_f32(dst x0, n x1)
 *   compute_lr(step x0, total x1, warmup x2, s0=max_lr) -> s0
 * The dP scratch row lives in .bss (single-threaded v1 pool; the parallel
 * pool must move it to a per-worker stack allocation like x86 does).
 * ===================================================================== */
    .set NJ_DO,   0
    .set NJ_Q,    8
    .set NJ_K,    16
    .set NJ_V,    24
    .set NJ_P,    32
    .set NJ_DQ,   40
    .set NJ_DK,   48
    .set NJ_DV,   56
    .set NJ_B,    64
    .set NJ_T,    72
    .set NJ_H,    80
    .set NJ_HD,   88
    .set NJ_SC,   96
    .set NJ_SZ,   104

    .globl tp_mha_bwd
tp_mha_bwd:
    stp     x29, x30, [sp, #-128]!
    mov     x29, sp
    str     x0, [sp, #16 + NJ_DO]
    str     x1, [sp, #16 + NJ_Q]
    str     x2, [sp, #16 + NJ_K]
    str     x3, [sp, #16 + NJ_V]
    str     x4, [sp, #16 + NJ_P]
    str     x5, [sp, #16 + NJ_DQ]
    str     x6, [sp, #16 + NJ_DK]
    str     x7, [sp, #16 + NJ_DV]
    str     x8, [sp, #16 + NJ_B]
    str     x9, [sp, #16 + NJ_T]
    str     x10, [sp, #16 + NJ_H]
    str     x11, [sp, #16 + NJ_HD]
    str     s0, [sp, #16 + NJ_SC]
    adrp    x8, mb_worker
    add     x8, x8, :lo12:mb_worker
    mov     x0, x8
    add     x1, sp, #16
    bl      tp_run
    ldp     x29, x30, [sp], #128
    ret

mb_worker:                              /* x0 tid x1 nt x2 job */
    stp     x19, x20, [sp, #-224]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    /* locals: 96 job | 112 bh1 | 120 D_b | 128 T_b | 136 i | 144 do_bh
       152 q_bh | 160 k_bh | 168 v_bh | 176 p_bh | 184 dq_bh | 192 dk_bh
       200 dv_bh  — dP scratch: .bss dp_scratch (v1, one T-row) */
    mov     x19, x2
    str     x2, [sp, #96]
    str     x0, [sp, #104]              /* tid — dp_scratch is per-tid now */
    ldr     x23, [x19, #NJ_H]
    ldr     x24, [x19, #NJ_T]
    ldr     x25, [x19, #NJ_HD]
    ldr     x9, [x19, #NJ_B]
    mul     x26, x9, x23
    mul     x9, x26, x0
    udiv    x20, x9, x1                 /* bh */
    add     x9, x0, #1
    mul     x9, x26, x9
    udiv    x9, x9, x1
    str     x9, [sp, #112]
    mul     x22, x23, x25
    lsl     x22, x22, #2                /* D_bytes */
    str     x22, [sp, #120]
    lsl     x9, x24, #2
    str     x9, [sp, #128]              /* T_bytes */
.Lmb_bh:
    ldr     x9, [sp, #112]
    cmp     x20, x9
    b.ge    .Lmb_done
    udiv    x9, x20, x23                /* b */
    msub    x10, x9, x23, x20           /* h */
    ldr     x11, [sp, #120]
    mul     x12, x9, x24
    mul     x12, x12, x11
    lsl     x13, x25, #2
    mul     x13, x10, x13
    add     x12, x12, x13               /* head_off */
    ldr     x14, [x19, #NJ_DO]
    add     x14, x14, x12
    str     x14, [sp, #144]
    ldr     x14, [x19, #NJ_Q]
    add     x14, x14, x12
    str     x14, [sp, #152]
    ldr     x14, [x19, #NJ_K]
    add     x14, x14, x12
    str     x14, [sp, #160]
    ldr     x14, [x19, #NJ_V]
    add     x14, x14, x12
    str     x14, [sp, #168]
    ldr     x14, [x19, #NJ_DQ]
    add     x14, x14, x12
    str     x14, [sp, #184]
    ldr     x14, [x19, #NJ_DK]
    add     x14, x14, x12
    str     x14, [sp, #192]
    ldr     x14, [x19, #NJ_DV]
    add     x14, x14, x12
    str     x14, [sp, #200]
    /* p_bh = P + bh * T*T*4 */
    ldr     x14, [x19, #NJ_P]
    mul     x9, x24, x24
    lsl     x9, x9, #2
    mul     x9, x9, x20
    add     x9, x14, x9
    str     x9, [sp, #176]
    /* zero dk_bh/dv_bh rows */
    ldr     x0, [sp, #120]              /* row stride */
    mov     x1, xzr                     /* j row */
.Lmb_z:
    cmp     x1, x24
    b.ge    .Lmb_i0
    mul     x2, x1, x0
    ldr     x4, [sp, #192]
    ldr     x5, [sp, #200]
    add     x4, x4, x2
    add     x5, x5, x2
    mov     x3, xzr
    lsl     x6, x25, #2
    movi    v0.2d, #0
1:  cmp     x3, x6
    b.ge    2f
    str     q0, [x4, x3]
    str     q0, [x5, x3]
    add     x3, x3, #16
    b       1b
2:  add     x1, x1, #1
    b       .Lmb_z
.Lmb_i0:
    mov     x9, xzr
    str     x9, [sp, #136]
.Lmb_i:
    ldr     x27, [sp, #136]             /* i */
    cmp     x27, x24
    b.ge    .Lmb_bh_next
    ldr     x22, [sp, #120]             /* D_b (x22 clobbered above) */
    mul     x28, x27, x22               /* i*D_b */
    ldr     x17, [sp, #128]
    mul     x17, x27, x17               /* i*T_b */
    ldr     x16, [sp, #176]
    add     x16, x16, x17               /* p_row */
    adrp    x15, dp_scratch
    add     x15, x15, :lo12:dp_scratch
    ldr     x9, [sp, #104]
    add     x15, x15, x9, lsl #14       /* per-tid dP row (v2 pool) */
    /* pass 1: for j<=i: dP[j]=dot(do_i,v_j); dv_j += p_row[j]*do_i */
    mov     x1, xzr                     /* j */
    ldr     x2, [sp, #168]              /* v_j */
    mul     x4, x1, x22
    add     x2, x2, x4
    ldr     x5, [sp, #200]              /* dv_j */
    mul     x4, x1, x22
    add     x5, x5, x4
    ldr     x7, [sp, #144]
    add     x7, x7, x28                 /* do_i */
    lsl     x12, x25, #2                /* hd bytes */
.Lmb_p1:
    cmp     x1, x27
    b.gt    .Lmb_p2
    mov     x3, xzr
    movi    v0.2d, #0
1:  cmp     x3, x12
    b.ge    2f
    ldr     q1, [x7, x3]
    ldr     q2, [x2, x3]
    fmla    v0.4s, v1.4s, v2.4s
    add     x3, x3, #16
    b       1b
2:  faddp   v0.4s, v0.4s, v0.4s
    faddp   v0.4s, v0.4s, v0.4s
    str     s0, [x15, x1, lsl #2]       /* dP[j] */
    ldr     s3, [x16, x1, lsl #2]       /* p_row[j] */
    dup     v3.4s, v3.s[0]
    mov     x3, xzr
3:  cmp     x3, x12
    b.ge    4f
    ldr     q1, [x7, x3]                /* do_i */
    ldr     q4, [x5, x3]                /* dv_j */
    fmla    v4.4s, v1.4s, v3.4s
    str     q4, [x5, x3]
    add     x3, x3, #16
    b       3b
4:  add     x2, x2, x22
    add     x5, x5, x22
    add     x1, x1, #1
    b       .Lmb_p1
    /* pass 2: dot_p_dp = sum p*dP; dS[j] = p*(dP - dot)*scale -> dP[j] */
.Lmb_p2:
    mov     x3, xzr
    fmov    s3, wzr                     /* SCALAR accumulator — a vector fmla
                                           would ingest stale lanes after an
                                           ldr s (upper lanes are not zeroed) */
1:  cmp     x3, x27
    b.gt    2f
    ldr     s1, [x16, x3, lsl #2]
    ldr     s2, [x15, x3, lsl #2]
    fmul    s1, s1, s2
    fadd    s3, s3, s1
    add     x3, x3, #1
    b       1b
2:  fmov    s4, s3                 /* dot_p_dp */
    ldr     w9, [x19, #NJ_SC]
    fmov    s5, w9                      /* scale */
    mov     x3, xzr
3:  cmp     x3, x27
    b.gt    .Lmb_p3
    ldr     s1, [x15, x3, lsl #2]       /* dP[j] */
    ldr     s2, [x16, x3, lsl #2]       /* p[j] */
    fsub    s1, s1, s4
    fmul    s1, s2, s1
    fmul    s1, s1, s5
    str     s1, [x15, x3, lsl #2]       /* dS[j] */
    add     x3, x3, #1
    b       3b
    /* pass 3: dq_i = 0; for j<=i: dq_i += dS[j]*k_j ; dk_j += dS[j]*q_i */
.Lmb_p3:
    ldr     x6, [sp, #184]
    add     x6, x6, x28                 /* dq_i */
    mov     x3, xzr
    movi    v0.2d, #0
1:  cmp     x3, x12
    b.ge    2f
    str     q0, [x6, x3]
    add     x3, x3, #16
    b       1b
2:  mov     x1, xzr                     /* j — was left clobbered by pass 2 */
    ldr     x2, [sp, #160]
    mul     x4, x1, x22
    add     x2, x2, x4                  /* k_j */
    ldr     x5, [sp, #192]
    mul     x4, x1, x22
    add     x5, x5, x4                  /* dk_j */
    ldr     x7, [sp, #152]
    add     x7, x7, x28                 /* q_i */
.Lmb_p3j:
    cmp     x1, x27
    b.gt    .Lmb_i_next
    ldr     s3, [x15, x1, lsl #2]
    dup     v3.4s, v3.s[0]              /* dS[j] */
    mov     x3, xzr
1:  cmp     x3, x12
    b.ge    2f
    ldr     q1, [x2, x3]                /* k_j */
    ldr     q4, [x6, x3]                /* dq_i */
    fmla    v4.4s, v1.4s, v3.4s
    str     q4, [x6, x3]
    ldr     q1, [x7, x3]                /* q_i */
    ldr     q4, [x5, x3]                /* dk_j */
    fmla    v4.4s, v1.4s, v3.4s
    str     q4, [x5, x3]
    add     x3, x3, #16
    b       1b
2:  add     x2, x2, x22
    add     x5, x5, x22
    add     x1, x1, #1
    b       .Lmb_p3j
.Lmb_i_next:
    add     x27, x27, #1
    str     x27, [sp, #136]
    b       .Lmb_i
.Lmb_bh_next:
    add     x20, x20, #1
    b       .Lmb_bh
.Lmb_done:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #224
    ret

    .globl rng_next_u64
rng_next_u64:
    ldr     x1, [x0]
    mov     x2, x1
    lsr     x2, x2, #12
    eor     x1, x1, x2
    mov     x2, x1
    lsl     x2, x2, #25
    eor     x1, x1, x2
    mov     x2, x1
    lsr     x2, x2, #27
    eor     x1, x1, x2
    str     x1, [x0]
    ldr     x3, =0x2545F4914F6CDD1D
    mul     x1, x1, x3
    mov     x0, x1
    ret

    .globl init_ones_f32
init_ones_f32:
    fmov    s0, #1.0
    dup     v0.4s, v0.s[0]
    mov     x2, xzr
    lsl     x1, x1, #2
1:  cmp     x2, x1
    b.ge    9f
    str     q0, [x0, x2]
    add     x2, x2, #16
    b       1b
9:  ret

    .globl init_normal_f32
init_normal_f32:                        /* dst x0, n x1, s0=std, x2=rng */
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #48]
    mov     x19, x0                     /* dst */
    mov     x20, x1                     /* n */
    mov     x21, x2                     /* rng state */
    fcvt    d16, s0                     /* std (f64) */
    mov     x22, xzr                    /* i */
.Lin_lp:
    cmp     x22, x20
    b.ge    .Lin_done
    adrp    x23, kd_tab
    add     x23, x23, :lo12:kd_tab      /* constant block base */
    mov     x0, x21
    bl      rng_next_u64
    lsr     x0, x0, #11
    add     x0, x0, #1
    ucvtf   d0, x0
    ldr     d9, [x23]                   /* 2^-53 */
    fmul    d0, d0, d9
    bl      log_f64                     /* ln u1 in d0 */
    ldr     d9, [x23, #8]               /* -2.0 */
    fmul    d0, d0, d9
    fsqrt   d17, d0                     /* r */
    fmul    d17, d17, d16               /* r * std (d17 survives sincos) */
    mov     x0, x21
    bl      rng_next_u64
    lsr     x0, x0, #11
    ucvtf   d0, x0
    ldr     d9, [x23]
    fmul    d0, d0, d9
    ldr     d9, [x23, #16]              /* 2*pi */
    fmul    d0, d0, d9                  /* angle */
    bl      fast_sincos_f64             /* d0 = sin, d1 = cos */
    fmul    d1, d1, d17                 /* z0 = r*std*cos */
    fcvt    s1, d1
    str     s1, [x19, x22, lsl #2]
    add     x22, x22, #1
    cmp     x22, x20
    b.ge    .Lin_done
    fmul    d0, d0, d17                 /* z1 = r*std*sin */
    fcvt    s0, d0
    str     s0, [x19, x22, lsl #2]
    add     x22, x22, #1
    b       .Lin_lp
.Lin_done:
    ldp     x29, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

    .set GJ_G, 0
    .set GJ_N, 8
    .globl tp_grad_norm
tp_grad_norm:                           /* grads x0, n x1 -> s0 */
    stp     x29, x30, [sp, #-48]!
    str     x0, [sp, #16 + GJ_G]        /* job starts past the saved pair */
    str     x1, [sp, #16 + GJ_N]
    adrp    x8, gn_worker
    add     x8, x8, :lo12:gn_worker
    mov     x0, x8
    add     x1, sp, #16                 /* job at sp+16 — past the saved pair */
    bl      tp_run
    bl      tp_get_threads              /* live thread count (v1 stub: 1) */
    mov     x12, x0
    fmov    d0, xzr
    adrp    x9, gn_part
    add     x9, x9, :lo12:gn_part
    mov     x11, xzr
3:  ldr     d1, [x9, x11, lsl #3]
    fadd    d0, d0, d1
    add     x11, x11, #1
    cmp     x11, x12
    b.lt    3b
    fsqrt   d0, d0
    fcvt    s0, d0
    ldp     x29, x30, [sp], #48
    ret

gn_worker:                              /* f64 pair-accum; partial to gn_part */
    ldr     x3, [x2, #GJ_G]
    ldr     x4, [x2, #GJ_N]
    lsr     x7, x4, #2                  /* nblk: aligned block split */
    mul     x5, x7, x0
    udiv    x5, x5, x1
    add     x6, x0, #1
    mul     x6, x7, x6
    udiv    x6, x6, x1
    lsl     x5, x5, #4
    lsl     x6, x6, #4
    movi    v0.2d, #0
1:  cmp     x5, x6
    b.ge    2f
    ldr     q1, [x3, x5]
    fcvtl   v2.2d, v1.2s                /* low 2 floats -> f64 */
    mov     v1.d[0], v1.d[1]            /* high half down */
    fcvtl   v3.2d, v1.2s
    fmla    v0.2d, v2.2d, v2.2d
    fmla    v0.2d, v3.2d, v3.2d
    add     x5, x5, #16
    b       1b
2:  sub     x8, x4, x7, lsl #2          /* tail floats */
    cbz     x8, 3f
    sub     x9, x1, #1
    cmp     x0, x9
    b.ne    3f                          /* last thread only */
    lsl     x7, x7, #4
    sub     x8, x8, #1
4:  ldr     s1, [x3, x7]
    fcvt    d1, s1
    fmul    d1, d1, d1
    fadd    d0, d0, d1
    add     x7, x7, #4
    subs    x8, x8, #1
    b.ge    4b
3:  faddp   v0.2d, v0.2d, v0.2d
    adrp    x9, gn_part
    add     x9, x9, :lo12:gn_part
    add     x9, x9, x0, lsl #3          /* per-thread slot */
    str     d0, [x9]
    ret

    .set CJ_SP, 16
    .set CJ_TT, 24
    .set CJ_WU, 32
    .set CJ_ML, 40
    .globl compute_lr
compute_lr:                             /* step x0, total x1, warmup x2, s0=max -> s0 */
    stp     x29, x30, [sp, #-64]!
    str     x0, [sp, #CJ_SP]
    str     x1, [sp, #CJ_TT]
    str     x2, [sp, #CJ_WU]
    fcvt    d8, s0
    str     d8, [sp, #CJ_ML]
    cbz     x2, .Lcl_cos
    cmp     x0, x2
    b.ge    .Lcl_cos
    ucvtf   d0, x0
    ucvtf   d1, x2
    fdiv    d0, d0, d1
    ldr     d8, [sp, #CJ_ML]
    fmul    d0, d0, d8
    b       .Lcl_out
.Lcl_cos:
    ldr     x9, [sp, #CJ_TT]
    ldr     x10, [sp, #CJ_WU]
    cmp     x9, x10
    b.le    .Lcl_max
    cmp     x9, #1
    b.le    .Lcl_max
    sub     x9, x9, x10                 /* decay steps */
    ldr     x11, [sp, #CJ_SP]
    sub     x11, x11, x10
    ucvtf   d0, x11
    ucvtf   d1, x9
    fdiv    d0, d0, d1
    adrp    x9, kd_tab
    add     x9, x9, :lo12:kd_tab
    ldr     d2, [x9]                    /* unused 2^-53 */
    ldr     d3, [x9, #24]               /* 1.0 */
    fmin    d0, d0, d3
    ldr     d4, [x9, #32]               /* pi */
    fmul    d0, d0, d4
    bl      fast_sincos_f64             /* d1 = cos */
    adrp    x9, kd_tab
    add     x9, x9, :lo12:kd_tab
    ldr     d3, [x9, #24]
    fadd    d1, d1, d3
    ldr     d4, [x9, #40]               /* 0.5 */
    fmul    d1, d1, d4
    ldr     d5, [x9, #48]               /* 0.9 */
    fmul    d1, d1, d5
    ldr     d6, [x9, #56]               /* 0.1 */
    fadd    d1, d1, d6
    ldr     d8, [sp, #CJ_ML]
    fmul    d0, d1, d8
.Lcl_out:
    fcvt    s0, d0
    ldp     x29, x30, [sp], #64
    ret
.Lcl_max:
    ldr     d0, [sp, #CJ_ML]
    b       .Lcl_out

    .bss
    .align 6
    .globl dp_scratch
dp_scratch: .space 131072               /* 8 x 16 KiB per-tid dP rows (pool v2) */
gn_part:    .space 64                   /* 8 per-tid f64 partials (pool v2) */
    .section .rodata
    .balign 8
kd_tab:
kd_inv53: .double 1.0842021724855044e-16
kd_neg2:  .double -2.0
kd_2pi:   .double 6.283185307179586
kd_one:   .double 1.0
kd_pi:    .double 3.141592653589793
kd_half:  .double 0.5
kd_0p9:   .double 0.9
kd_0p1:   .double 0.1
    .text

/* =====================================================================
 * wave 2d — tp_cross_entropy_fwd_bwd.
 *   tp_cross_entropy_fwd_bwd(logits x0, losses x1, targets x2, N x3,
 *                            V x4, x5=write_dlogits) -> s0 = mean loss
 * Per row n: t=targets[n], tlog=row[t] (read BEFORE overwrite);
 * max scan; in-place e=expf(x-max) (vector 4 + scalar tail, same
 * fast_expf call sites as x86); loss = max + log_f64(sum) - tlog;
 * if write_dlogits: row = e*(inv_N/sum) then row[t] -= inv_N.
 * Entry then takes the deterministic sequential f64 mean over losses.
 * Live values ride worker locals — fast_expf eats v0-v5/v8-v11/x9.
 * ===================================================================== */
    .set XJ_L,    0
    .set XJ_LO,   8
    .set XJ_TG,   16
    .set XJ_N,    24
    .set XJ_V,    32
    .set XJ_WD,   40
    .set XJ_SZ,   48

    .globl tp_cross_entropy_fwd_bwd
tp_cross_entropy_fwd_bwd:
    stp     x29, x30, [sp, #-64]!
    str     x0, [sp, #16 + XJ_L]
    str     x1, [sp, #16 + XJ_LO]
    str     x2, [sp, #16 + XJ_TG]
    str     x3, [sp, #16 + XJ_N]
    str     x4, [sp, #16 + XJ_V]
    str     x5, [sp, #16 + XJ_WD]
    adrp    x8, ce_worker
    add     x8, x8, :lo12:ce_worker
    mov     x0, x8
    add     x1, sp, #16
    bl      tp_run
    /* f64 mean over losses[0..N) — x8/x9 scratch ONLY: the entry must not
       touch callee regs it has not saved (x19 is main's pool base) */
    ldr     x8, [sp, #16 + XJ_LO]
    ldr     x9, [sp, #16 + XJ_N]
    mov     x2, xzr
    fmov    d0, xzr
1:  cmp     x2, x9
    b.ge    2f
    ldr     s1, [x8, x2, lsl #2]
    fcvt    d1, s1
    fadd    d0, d0, d1
    add     x2, x2, #1
    b       1b
2:  ucvtf   d2, x9
    fdiv    d0, d0, d2
    fcvt    s0, d0
    ldp     x29, x30, [sp], #64
    ret

ce_worker:                              /* x0 tid x1 nt x2 job */
    stp     x19, x20, [sp, #-208]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    /* locals: 96 job | 104 n1 | 112 V_bytes | 120 inv_N |
       128 sum spill (q) | 144 maxb spill (q) | 160 row | 168 t | 176 tlog */
    mov     x19, x2
    str     x2, [sp, #96]
    ldr     x20, [x19, #XJ_N]
    ldr     x21, [x19, #XJ_V]
    mul     x9, x20, x0
    udiv    x23, x9, x1                 /* n0 */
    add     x9, x0, #1
    mul     x9, x20, x9
    udiv    x9, x9, x1
    str     x9, [sp, #104]
    lsl     x24, x21, #2
    str     x24, [sp, #112]
    ucvtf   s1, x20
    fmov    s0, #1.0
    fdiv    s0, s0, s1
    str     s0, [sp, #120]
.Lce_tok:
    ldr     x9, [sp, #104]
    cmp     x23, x9
    b.ge    .Lce_done
    ldr     x10, [x19, #XJ_L]
    mul     x11, x23, x24
    add     x10, x10, x11
    str     x10, [sp, #160]
    ldr     x12, [x19, #XJ_TG]
    ldr     w13, [x12, x23, lsl #2]
    str     x13, [sp, #168]
    ldr     s14, [x10, x13, lsl #2]
    /* max over the row */
    ldr     q3, [x10]
    mov     x2, #16
1:  cmp     x2, x24
    b.ge    2f
    ldr     q4, [x10, x2]
    fmax    v3.4s, v3.4s, v4.4s
    add     x2, x2, #16
    b       1b
2:  fmaxp   v3.4s, v3.4s, v3.4s
    fmaxp   v3.4s, v3.4s, v3.4s
    dup     v3.4s, v3.s[0]
    stur    q3, [sp, #144]
    mov     x2, xzr
    movi    v6.2d, #0
    stur    q6, [sp, #128]
3:  add     x4, x2, #16
    cmp     x4, x24
    b.gt    5f
    ldr     q0, [x10, x2]
    ldur    q7, [sp, #144]
    fsub    v0.4s, v0.4s, v7.4s
    bl      fast_expf_avx2              /* v0 out; everything else rides the
                                           spill slots */
    ldur    q6, [sp, #128]
    fadd    v6.4s, v6.4s, v0.4s
    stur    q6, [sp, #128]
    ldur    x10, [sp, #160]             /* x9-x12 scratch died in the call */
    str     q0, [x10, x2]
    mov     x2, x4
    b       3b
5:  ldur    q6, [sp, #128]
    ldur    q3, [sp, #144]
    faddp   v6.4s, v6.4s, v6.4s
    faddp   v6.2s, v6.2s, v6.2s         /* sum_exp scalar in s6 */
    mov     s7, v3.s[0]                 /* max scalar */
    str     s6, [sp, #176]
    str     s7, [sp, #180]
    str     s14, [sp, #184]
    lsr     x26, x2, #2                 /* byte -> float index; x26 survives
                                           the call (expf_scalar eats x0-x4) */
6:  cmp     x26, x21
    b.ge    7f
    ldr     x10, [sp, #160]
    ldr     s7, [sp, #180]
    ldr     s0, [x10, x26, lsl #2]
    fsub    s0, s0, s7
    bl      fast_expf_scalar            /* it tail-calls the vector expf —
                                           same x0-x8/v-reg clobbers */
    ldr     s6, [sp, #176]              /* the REDUCED sum lives at 176 */
    fadd    s6, s6, s0
    str     s6, [sp, #176]
    ldur    x10, [sp, #160]
    str     s0, [x10, x26, lsl #2]
    add     x26, x26, #1
    b       6b
7:  ldr     s6, [sp, #176]
    fcvt    d0, s6
    bl      log_f64                     /* ln(sum); the call eats d1-d5/x0/x9
                                           — everything live is callee-held */
    ldr     s7, [sp, #180]
    fcvt    d1, s7
    fadd    d0, d0, d1
    ldr     s14, [sp, #184]
    fcvt    d2, s14
    fsub    d0, d0, d2
    fcvt    s0, d0
    ldr     x1, [x19, #XJ_LO]
    str     s0, [x1, x23, lsl #2]
    /* d_logits = e * (inv_N/sum) ; [t] -= inv_N */
    ldr     x5, [x19, #XJ_WD]
    cbnz    x5, .Lce_wd
    b       .Lce_tnext
.Lce_wd:
    ldr     s1, [sp, #120]
    ldr     s6, [sp, #176]              /* sum scalar */
    fdiv    s2, s1, s6                  /* scale = inv_N / sum */
    dup     v2.4s, v2.s[0]
    mov     x2, xzr
8:  add     x4, x2, #16
    cmp     x4, x24
    b.gt    91f
    ldr     q0, [x10, x2]
    fmul    v0.4s, v0.4s, v2.4s
    str     q0, [x10, x2]
    mov     x2, x4
    b       8b
91: lsr     x2, x2, #2                  /* byte -> float index — from EVERY
                                           8: exit, so the scalar loop can
                                           never start on a byte cursor */
9:  cmp     x2, x21
    b.ge    .Lce_sub
    ldr     s0, [x10, x2, lsl #2]
    fmul    s0, s0, s2
    str     s0, [x10, x2, lsl #2]
    add     x2, x2, #1
    b       9b
.Lce_sub:
    ldr     x13, [sp, #168]
    ldr     s0, [x10, x13, lsl #2]
    ldr     s1, [sp, #120]
    fsub    s0, s0, s1
    str     s0, [x10, x13, lsl #2]
.Lce_tnext:
    add     x23, x23, #1
    b       .Lce_tok
.Lce_done:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #208
    ret
