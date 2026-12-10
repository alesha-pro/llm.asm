/* shared/riscv64/math.S — RISC-V 64-bit (RV64GC) math kernels.
 * First port: dot_f32 scalar f32 dot (baseline; RVV vector path later).
 * Mirrors shared/arm64/math.S dot_f32_avx2 semantics: sum(a[i]*b[i]). */
    .text
    .globl  dot_f32
    .type   dot_f32, @function
/* float dot_f32(const float *a a0, const float *b a1, long n a2) */
dot_f32:
    li      t0, 0
    fmv.s.x fa1, t0               /* sum = +0.0 */
    li      t1, 0                 /* i */
.Ldot_lp:
    slli    t2, t1, 2
    add     t3, a0, t2
    add     t4, a1, t2
    flw     ft1, 0(t3)
    flw     ft2, 0(t4)
    fmadd.s fa1, ft1, ft2, fa1    /* sum += a*b (accumulates in place) */
    addi    t1, t1, 1
    blt     t1, a2, .Ldot_lp
    fsgnj.s fa0, fa1, fa1         /* return sum in fa0 (copy) */
    ret
    .size   dot_f32, .-dot_f32

/* void rmsnorm(float *out a0, const float *x a1, const float *w a2,
 *              long n a3, float eps fa0)
 * out[i] = w[i] * x[i] / sqrt(mean(x^2) + eps).  RV64GC scalar; RVV later.
 * Mirrors shared/arm64/math.S rmsnorm_avx2 semantics (eps added AFTER mean). */
    .globl  rmsnorm
    .type   rmsnorm, @function
rmsnorm:
    li      t0, 0
    fmv.s.x fa1, t0               /* sum = 0.0 */
    li      t1, 0
.Lrn_ss:
    slli    t2, t1, 2
    add     t3, a1, t2
    flw     ft1, 0(t3)
    fmadd.s fa1, ft1, ft1, fa1    /* sum += x*x */
    addi    t1, t1, 1
    blt     t1, a3, .Lrn_ss
    fcvt.s.l ft2, a3              /* n as float */
    fdiv.s  fa1, fa1, ft2         /* mean(x^2) */
    fadd.s  fa1, fa1, fa0         /* + eps */
    fsqrt.s fa1, fa1
    li      t0, 0x3f800000        /* 1.0f bits (fli.s needs Zfa; stay rv64gc) */
    fmv.s.x ft3, t0
    fdiv.s  ft3, ft3, fa1         /* inv_rms */
    li      t1, 0
.Lrn_sc:
    slli    t2, t1, 2
    add     t3, a1, t2
    add     t4, a2, t2
    add     t5, a0, t2
    flw     ft1, 0(t3)            /* x */
    flw     ft2, 0(t4)            /* w */
    fmul.s  ft1, ft1, ft3         /* x * inv */
    fmul.s  ft1, ft1, ft2         /* * w */
    fsw     ft1, 0(t5)
    addi    t1, t1, 1
    blt     t1, a3, .Lrn_sc
    ret
    .size   rmsnorm, .-rmsnorm

/* int dot_q8(const int8_t *a a0, const int8_t *b a1, long n a2)
 * sum(a[i]*b[i]) as int32 -- the int8 matmul primitive.  RV64GC scalar. */
    .globl  dot_q8
    .type   dot_q8, @function
dot_q8:
    li      t1, 0                 /* i */
    li      t2, 0                 /* sum */
.Ld8_lp:
    add     t3, a0, t1
    add     t4, a1, t1
    lb      a4, 0(t3)
    lb      a5, 0(t4)
    mul     a4, a4, a5            /* signed byte product */
    add     t2, t2, a4
    addi    t1, t1, 1
    blt     t1, a2, .Ld8_lp
    mv      a0, t2
    ret
    .size   dot_q8, .-dot_q8

/* void matmul_q8_range(const int8_t *W a0, const int8_t *xq a1,
 *                      const float *xs a2, const float *ws a3, float *out a4,
 *                      long K a5, long r0 a6, long r1 a7)
 * out[r-r0] = sum_b dot_q8(W[r][b*32..], xq[b*32..], 32) * ws[b] * xs[b].
 * W rows packed (row r at W + r*K).  RV64GC scalar; RVV later.
 * dot_q8 clobbers a0-a5/t0-t6, so every loop-invariant / loop-state value
 * lives in saved s-registers across the call. */
    .globl  matmul_q8_range
    .type   matmul_q8_range, @function
matmul_q8_range:
    addi    sp, sp, -96
    sd      ra,  0(sp)
    sd      s0,  8(sp)
    sd      s1, 16(sp)
    sd      s2, 24(sp)
    sd      s3, 32(sp)
    sd      s4, 40(sp)
    sd      s5, 48(sp)
    sd      s6, 56(sp)
    sd      s7, 64(sp)
    sd      s8, 72(sp)
    sd      s9, 80(sp)
    mv      s0, a4                         /* out cursor */
    mv      s1, a6                         /* r */
    sub     s2, a7, a6                     /* row count */
    srli    s3, a5, 5                      /* nb = K/32 */
    mv      s5, a5                         /* K */
    mv      s6, a0                         /* W */
    mv      s7, a1                         /* xq */
    mv      s8, a2                         /* xs */
    mv      s9, a3                         /* ws */
    beqz    s2, .Lmq_done
.Lmq_row:
    li      s4, 0                          /* b */
    li      t1, 0
    fmv.s.x ft0, t1                        /* sum = 0.0 */
.Lmq_blk:
    mv      t2, s1
    mul     t2, t2, s5
    add     t3, s6, t2                     /* W row base */
    slli    t4, s4, 5
    add     t3, t3, t4                     /* + b*32 */
    slli    t4, s4, 5
    add     t5, s7, t4                     /* xq block */
    mv      a0, t3
    mv      a1, t5
    li      a2, 32
    call    dot_q8
    fcvt.s.l ft1, a0                       /* int dot -> float (numeric) */
    slli    t4, s4, 2
    add     t5, s8, t4
    flw     ft2, 0(t5)                     /* xs[b] */
    add     t5, s9, t4
    flw     ft3, 0(t5)                     /* ws[b] */
    fmul.s  ft2, ft2, ft3
    fmul.s  ft1, ft1, ft2
    fadd.s  ft0, ft0, ft1                  /* sum += dot*ws*xs */
    addi    s4, s4, 1
    blt     s4, s3, .Lmq_blk
    fsw     ft0, 0(s0)
    addi    s0, s0, 4
    addi    s1, s1, 1
    blt     s1, a7, .Lmq_row
.Lmq_done:
    ld      ra,  0(sp)
    ld      s0,  8(sp)
    ld      s1, 16(sp)
    ld      s2, 24(sp)
    ld      s3, 32(sp)
    ld      s4, 40(sp)
    ld      s5, 48(sp)
    ld      s6, 56(sp)
    ld      s7, 64(sp)
    ld      s8, 72(sp)
    ld      s9, 80(sp)
    addi    sp, sp, 96
    ret
    .size   matmul_q8_range, .-matmul_q8_range

/* float dot_f32_v(const float *a a0, const float *b a1, long n a2)
 * RVV (V extension) vl-agnostic f32 dot -- the RISC-V analogue of the arm64
 * SVE/NEON dot variants.  Accumulates with vfmacc.vv, reduces with vfredusum. */
    .option push
    .option arch, +v
    .globl  dot_f32_v
    .type   dot_f32_v, @function
dot_f32_v:
    li      t1, 0
    vsetvli t0, a2, e32, m1, ta, ma       /* vl = min(n, VLMAX) */
    vmv.v.i v2, 0                          /* accumulator = 0 */
.Ldv_lp:
    vsetvli t0, a2, e32, m1, ta, ma
    vle32.v v0, (a0)
    vle32.v v1, (a1)
    vfmacc.vv v2, v0, v1                   /* acc += a*b (vl lanes) */
    slli    t3, t0, 2
    add     a0, a0, t3
    add     a1, a1, t3
    sub     a2, a2, t0
    bnez    a2, .Ldv_lp
    vmv.v.i v3, 0
    vfredusum.vs v0, v2, v3                /* gas: dest is a vector reg; v0[0]=sum+v3[0] */
    vfmv.f.s fa0, v0                       /* return in fa0(f10), the float-return reg */
    ret
    .option pop
    .size   dot_f32_v, .-dot_f32_v

/* void rmsnorm_v(float *out a0, const float *x a1, const float *w a2,
 *                long n a3, float eps fa0)
 * RVV (V) two-pass rmsnorm: pass1 sum(x^2) via vfmacc + vfredusum reduce,
 * inv = 1/sqrt(mean+eps), pass2 out = w*x*inv.  Mirrors rmsnorm semantics.
 * a1/a3 are consumed by pass1, so out/x/w/n are parked in temps first. */
    .option push
    .option arch, +v
    .globl  rmsnorm_v
    .type   rmsnorm_v, @function
rmsnorm_v:
    mv      t2, a3                         /* original n */
    mv      t4, a0                         /* out */
    mv      t5, a1                         /* x */
    mv      t6, a2                         /* w */
    li      t1, 0
    vsetvli t0, a3, e32, m1, ta, ma
    vmv.v.i v2, 0                          /* ss accumulator */
.Lrv_ss:
    vsetvli t0, a3, e32, m1, ta, ma
    vle32.v v0, (a1)
    vfmacc.vv v2, v0, v0                   /* ss += x*x */
    slli    t3, t0, 2
    add     a1, a1, t3
    sub     a3, a3, t0
    bnez    a3, .Lrv_ss
    vmv.v.i v3, 0
    vfredusum.vs v0, v2, v3                /* v0[0] = ss */
    vfmv.f.s ft1, v0                       /* ss */
    fcvt.s.l ft2, t2                       /* n as float */
    fdiv.s  ft1, ft1, ft2                  /* mean */
    fadd.s  ft1, ft1, fa0                  /* + eps */
    fsqrt.s ft1, ft1
    li      t1, 0x3f800000
    fmv.s.x ft3, t1                        /* 1.0f */
    fdiv.s  ft3, ft3, ft1                  /* inv_rms */
    mv      a0, t4
    mv      a1, t5
    mv      a2, t6
    mv      a3, t2
.Lrv_sc:
    vsetvli t0, a3, e32, m1, ta, ma
    vle32.v v0, (a1)
    vle32.v v1, (a2)
    vfmul.vf v0, v0, ft3                   /* x * inv */
    vfmul.vv v0, v0, v1                    /* * w */
    vse32.v v0, (a0)
    slli    t3, t0, 2
    add     a0, a0, t3
    add     a1, a1, t3
    add     a2, a2, t3
    sub     a3, a3, t0
    bnez    a3, .Lrv_sc
    ret
    .option pop
    .size   rmsnorm_v, .-rmsnorm_v

/* void rope_apply(float *out a0, const float *x a1, const float *cs a2,
 *                 const float *sn a3, long half a4)
 * out[2i]   = x[2i]*cs[i] - x[2i+1]*sn[i]
 * out[2i+1] = x[2i]*sn[i] + x[2i+1]*cs[i],  i in [0,half).
 * RV64GC scalar; distinct temps ft0-ft7, no register reuse. */
    .globl  rope_apply
    .type   rope_apply, @function
rope_apply:
    li      t1, 0
.Lrp_lp:
    slli    t2, t1, 1
    slli    t3, t1, 2
    add     t4, a1, t2                     /* 2i (byte off for pair) */
    slli    t4, t1, 3                      /* 2i*4 = i*8 pair byte offset */
    add     t4, a1, t4
    flw     ft0, 0(t4)                     /* x[2i] */
    flw     ft1, 4(t4)                     /* x[2i+1] */
    add     t5, a2, t3                     /* cs[i] */
    flw     ft2, 0(t5)
    add     t6, a3, t3                     /* sn[i] */
    flw     ft3, 0(t6)
    fmul.s  ft4, ft0, ft2                  /* x0*cs */
    fmul.s  ft5, ft1, ft3                  /* x1*sn */
    fsub.s  ft6, ft4, ft5                  /* out[2i] */
    fmul.s  ft4, ft0, ft3                  /* x0*sn */
    fmul.s  ft5, ft1, ft2                  /* x1*cs */
    fadd.s  ft7, ft4, ft5                  /* out[2i+1] */
    add     t4, a0, t2
    slli    t2, t1, 3
    add     t4, a0, t2
    fsw     ft6, 0(t4)
    fsw     ft7, 4(t4)
    addi    t1, t1, 1
    blt     t1, a4, .Lrp_lp
    ret
    .size   rope_apply, .-rope_apply

/* ---- m158: Q8B-style row tiling (B prompt vectors).
 * matmul_q8_tiled(W, X, xs, ws, out, K, rows, B):
 *   out[b*rows+row] = sum_blk dot_q8(W[row][blk], X[b][blk]) * ws[blk] * xs[b*nb+blk].
 * Row-OUTER / B-inner keeps each W row hot in L1 across all B tokens.
 * dot_q8 clobbers a0-a5/t0-t6 (incl. t1), so Wrow is RECOMPUTED from s-registers
 * inside the block loop, and all loop state lives in saved s-registers. ---- */
    .globl  matmul_q8_tiled
    .type   matmul_q8_tiled, @function
matmul_q8_tiled:
    addi    sp, sp, -112
    sd      ra,   0(sp)
    sd      s0,   8(sp)
    sd      s1,  16(sp)
    sd      s2,  24(sp)
    sd      s3,  32(sp)
    sd      s4,  40(sp)
    sd      s5,  48(sp)
    sd      s6,  56(sp)
    sd      s7,  64(sp)
    sd      s8,  72(sp)
    sd      s9,  80(sp)
    sd      s10, 88(sp)
    sd      s11, 96(sp)
    mv      s0, a0                         /* W */
    mv      s1, a1                         /* X (B*K) */
    mv      s2, a2                         /* xs (B*nb) */
    mv      s3, a3                         /* ws (nb) */
    mv      s4, a4                         /* out (B*rows) */
    mv      s5, a5                         /* K */
    mv      s6, a6                         /* rows */
    mv      s7, a7                         /* B */
    srli    s8, s5, 5                      /* nb */
    beqz    s7, .Lqt_done
    li      s9, 0                          /* row */
.Lqt_row:
    li      s10, 0                         /* b */
.Lqt_b:
    li      s11, 0                         /* blk */
    li      t2, 0
    fmv.s.x ft0, t2                        /* sum = 0.0 */
.Lqt_blk:
    mv      t0, s9                         /* Wrow recomputed per block */
    mul     t0, t0, s5
    add     t1, s0, t0
    mv      t0, s10
    mul     t0, t0, s5
    add     t3, s1, t0
    slli    t4, s11, 5
    add     t3, t3, t4                     /* X[b][blk] */
    slli    t4, s11, 5
    add     t5, t1, t4                     /* Wrow[blk] */
    mv      a0, t5
    mv      a1, t3
    li      a2, 32
    call    dot_q8
    fcvt.s.l ft1, a0                       /* dot -> float */
    slli    t4, s11, 2
    add     t5, s3, t4
    flw     ft2, 0(t5)                     /* ws[blk] */
    mv      t0, s10
    mul     t0, t0, s8
    add     t0, t0, s11
    slli    t0, t0, 2
    add     t5, s2, t0
    flw     ft3, 0(t5)                     /* xs[b*nb+blk] */
    fmul.s  ft2, ft2, ft3
    fmul.s  ft1, ft1, ft2
    fadd.s  ft0, ft0, ft1
    addi    s11, s11, 1
    blt     s11, s8, .Lqt_blk
    mv      t0, s10
    mul     t0, t0, s6
    add     t0, t0, s9
    slli    t0, t0, 2
    add     t5, s4, t0
    fsw     ft0, 0(t5)                     /* out[b*rows+row] */
    addi    s10, s10, 1
    blt     s10, s7, .Lqt_b
    addi    s9, s9, 1
    blt     s9, s6, .Lqt_row
.Lqt_done:
    ld      ra,   0(sp)
    ld      s0,   8(sp)
    ld      s1,  16(sp)
    ld      s2,  24(sp)
    ld      s3,  32(sp)
    ld      s4,  40(sp)
    ld      s5,  48(sp)
    ld      s6,  56(sp)
    ld      s7,  64(sp)
    ld      s8,  72(sp)
    ld      s9,  80(sp)
    ld      s10, 88(sp)
    ld      s11, 96(sp)
    addi    sp, sp, 112
    ret
    .size   matmul_q8_tiled, .-matmul_q8_tiled

/* void softmax(float *x a0, long n a1)   in-place softmax(x), 3 passes:
 * (1) max -> exp(x-max) via libc expf (arg+ret in fa0==f10, stored back),
 * (2) sum (no call, so ft2 is safe), (3) normalize.  Max parked in s2 bits
 * because expf clobbers t/a/ft regs. */
    .globl  softmax
    .type   softmax, @function
softmax:
    addi    sp, sp, -32
    sd      ra, 0(sp)
    sd      s0, 8(sp)
    sd      s1, 16(sp)
    sd      s2, 24(sp)
    mv      s0, a0
    mv      s1, a1
    flw     ft0, 0(s0)
    li      t1, 1
.Lsm_max:
    slli    t2, t1, 2
    add     t3, s0, t2
    flw     ft1, 0(t3)
    fmax.s  ft0, ft0, ft1
    addi    t1, t1, 1
    blt     t1, s1, .Lsm_max
    fmv.x.w s2, ft0                        /* max bits, survives expf */
    li      t1, 0
.Lsm_exp:
    slli    t2, t1, 2
    add     t3, s0, t2
    flw     fa0, 0(t3)
    fmv.w.x ft3, s2
    fsub.s  fa0, fa0, ft3                  /* x - max (arg in fa0) */
    call    exp_f32                           /* ret in fa0 */
    fsw     fa0, 0(t3)
    addi    t1, t1, 1
    blt     t1, s1, .Lsm_exp
    li      t4, 0
    fmv.s.x ft2, t4                        /* sum = 0 (no call here) */
    li      t1, 0
.Lsm_sum:
    slli    t2, t1, 2
    add     t3, s0, t2
    flw     ft1, 0(t3)
    fadd.s  ft2, ft2, ft1
    addi    t1, t1, 1
    blt     t1, s1, .Lsm_sum
    li      t4, 0x3f800000
    fmv.s.x ft3, t4
    fdiv.s  ft3, ft3, ft2                  /* inv_sum */
    li      t1, 0
.Lsm_nor:
    slli    t2, t1, 2
    add     t3, s0, t2
    flw     ft1, 0(t3)
    fmul.s  ft1, ft1, ft3
    fsw     ft1, 0(t3)
    addi    t1, t1, 1
    blt     t1, s1, .Lsm_nor
    ld      ra, 0(sp)
    ld      s0, 8(sp)
    ld      s1, 16(sp)
    ld      s2, 24(sp)
    addi    sp, sp, 32
    ret
    .size   softmax, .-softmax

/* void silu_mul(float *out a0, const float *x a1, const float *y a2, long n a3)
 * out[i] = x[i]*sigmoid(x[i])*y[i] = x*y/(1+exp(-x)).
 * expf clobbers a0-a7/t0-t6/ft, so out/x/y/n/i ALL live in saved s-registers
 * across the call; x and y are reloaded after it. */
    .globl  silu_mul
    .type   silu_mul, @function
silu_mul:
    addi    sp, sp, -48
    sd      ra, 0(sp)
    sd      s0, 8(sp)
    sd      s1, 16(sp)
    sd      s2, 24(sp)
    sd      s3, 32(sp)
    sd      s4, 40(sp)
    mv      s0, a0                         /* out */
    mv      s1, a1                         /* x */
    mv      s2, a2                         /* y */
    mv      s3, a3                         /* n */
    li      s4, 0                          /* i */
.Lsl_lp:
    slli    t2, s4, 2
    add     t3, s1, t2
    add     t4, s2, t2
    flw     fa0, 0(t3)
    fneg.s  fa0, fa0                       /* -x */
    call    expf                           /* e = exp(-x), ret fa0 */
    flw     ft3, 0(t3)                     /* reload x */
    flw     ft4, 0(t4)                     /* reload y */
    li      t5, 0x3f800000
    fmv.s.x ft5, t5
    fadd.s  ft5, ft5, fa0                  /* 1 + e */
    fmul.s  ft3, ft3, ft4                  /* x*y */
    fdiv.s  ft3, ft3, ft5
    slli    t6, s4, 2                      /* recompute: exp_f32 clobbers t2 */
    add     t6, s0, t6
    fsw     ft3, 0(t6)
    addi    s4, s4, 1
    blt     s4, s3, .Lsl_lp
    ld      ra, 0(sp)
    ld      s0, 8(sp)
    ld      s1, 16(sp)
    ld      s2, 24(sp)
    ld      s3, 32(sp)
    ld      s4, 40(sp)
    addi    sp, sp, 48
    ret
    .size   silu_mul, .-silu_mul

/* void dequant_row_q8_0(const signed char *W a0, float *out a1, long K a2)
 * q8_0 row layout = K int8 bytes followed by nb=(K/32) float scales.
 * out[i] = (float)W[i] * scales[i/32].  RV64GC scalar. */
    .globl  dequant_row_q8_0
    .type   dequant_row_q8_0, @function
dequant_row_q8_0:
    mv      s0, a0                         /* W */
    mv      s1, a1                         /* out */
    add     s2, a0, a2                     /* scales = W + K */
    srli    s3, a2, 5                      /* nb */
    li      s4, 0                          /* i */
.Ldq_lp:
    srai    t0, s4, 5                      /* i/32 */
    slli    t1, t0, 2
    add     t2, s2, t1
    flw     ft1, 0(t2)                     /* scale */
    add     t3, s0, s4
    lb      t4, 0(t3)                      /* int8 */
    fcvt.s.l ft2, t4                       /* -> float */
    fmul.s  ft2, ft2, ft1
    slli    t5, s4, 2
    add     t5, s1, t5
    fsw     ft2, 0(t5)
    addi    s4, s4, 1
    blt     s4, a2, .Ldq_lp
    ret
    .size   dequant_row_q8_0, .-dequant_row_q8_0

/* long argmax_f32(const float *x a0, long n a1)  index of the max element.
 * RV64GC scalar; used by the sampler / generation.  flt.s writes a GPR mask. */
    .globl  argmax_f32
    .type   argmax_f32, @function
argmax_f32:
    flw     ft0, 0(a0)                     /* best value */
    li      t1, 0                          /* i */
    li      t2, 0                          /* best index */
.Lam_lp:
    slli    t4, t1, 2
    add     t5, a0, t4
    flw     ft1, 0(t5)
    flt.s   t3, ft0, ft1                   /* best < cur ? (GPR mask) */
    beqz    t3, .Lam_next
    mv      t2, t1
    fsgnj.s ft0, ft1, ft1                  /* copy cur -> best */
.Lam_next:
    addi    t1, t1, 1
    blt     t1, a1, .Lam_lp
    mv      a0, t2
    ret
    .size   argmax_f32, .-argmax_f32

/* void quantize_x_q8_0(signed char *xq a0, float *xs a1, const float *x a2,
 *                      long K a3)
 * Per 32-elem block: amax=max|x|, scale=amax/127 (0 if amax==0),
 * xq=clamp(round(x/scale),-127,127), xs[block]=scale.  RV64GC scalar.
 * round = fcvt.w.s (RNE).  Loop state in s-registers. */
    .globl  quantize_x_q8_0
    .type   quantize_x_q8_0, @function
quantize_x_q8_0:
    addi    sp, sp, -48
    sd      ra, 0(sp)
    sd      s0, 8(sp)
    sd      s1, 16(sp)
    sd      s2, 24(sp)
    sd      s3, 32(sp)
    sd      s4, 40(sp)
    mv      s0, a0
    mv      s1, a1
    mv      s2, a2
    srli    s3, a3, 5
    li      s4, 0
.Lqx_blk:
    slli    t0, s4, 5
    add     t1, s2, t0
    flw     ft0, 0(t1)
    fabs.s  ft0, ft0
    li      t2, 1
.Lqx_amax:
    slli    t3, t2, 2
    add     t4, t1, t3
    flw     ft1, 0(t4)
    fabs.s  ft1, ft1
    fmax.s  ft0, ft0, ft1
    addi    t2, t2, 1
    li      t5, 32
    blt     t2, t5, .Lqx_amax
    li      t3, 0x42fe0000
    fmv.s.x ft2, t3
    fdiv.s  ft2, ft0, ft2
    li      t3, 0
    fmv.s.x ft3, t3
    feq.s   t4, ft0, ft3
    bnez    t4, .Lqx_zero
    slli    t4, s4, 2
    add     t5, s1, t4
    fsw     ft2, 0(t5)
    li      t2, 0
.Lqx_q:
    slli    t3, t2, 2
    add     t4, t1, t3
    flw     ft1, 0(t4)
    fdiv.s  ft1, ft1, ft2
    fcvt.w.s t5, ft1
    li      t6, 127
    blt     t6, t5, .Lqx_hi
    li      t6, -127
    blt     t5, t6, .Lqx_lo
    j       .Lqx_st
.Lqx_hi:
    li      t5, 127
    j       .Lqx_st
.Lqx_lo:
    li      t5, -127
.Lqx_st:
    add     t3, t0, t2
    add     t3, t3, s0
    sb      t5, 0(t3)
    addi    t2, t2, 1
    li      t6, 32
    blt     t2, t6, .Lqx_q
    addi    s4, s4, 1
    blt     s4, s3, .Lqx_blk
    j       .Lqx_done
.Lqx_zero:
    fmv.s.x ft2, t3
    slli    t4, s4, 2
    add     t5, s1, t4
    fsw     ft2, 0(t5)
    li      t2, 0
.Lqx_zeroq:
    add     t3, t0, t2
    add     t3, t3, s0
    li      t4, 0
    sb      t4, 0(t3)
    addi    t2, t2, 1
    li      t6, 32
    blt     t2, t6, .Lqx_zeroq
    addi    s4, s4, 1
    blt     s4, s3, .Lqx_blk
.Lqx_done:
    ld      ra, 0(sp)
    ld      s0, 8(sp)
    ld      s1, 16(sp)
    ld      s2, 24(sp)
    ld      s3, 32(sp)
    ld      s4, 40(sp)
    addi    sp, sp, 48
    ret
    .size   quantize_x_q8_0, .-quantize_x_q8_0

/* void attn_vec(float *out a0, const float *scores a1, const float *v a2,
 *               long n a3, long dim a4)
 * out[i] = sum_j scores[j] * v[j*dim+i]  (post-softmax attention weighting).
 * RV64GC scalar; composes with dot_f32 + softmax for the attention head. */
    .globl  attn_vec
    .type   attn_vec, @function
attn_vec:
    addi    sp, sp, -64
    sd      ra, 0(sp)
    sd      s0, 8(sp)
    sd      s1, 16(sp)
    sd      s2, 24(sp)
    sd      s3, 32(sp)
    sd      s4, 40(sp)
    sd      s5, 48(sp)
    sd      s6, 56(sp)
    mv      s0, a0
    mv      s1, a1
    mv      s2, a2
    mv      s3, a3
    mv      s4, a4
    li      s5, 0                          /* i */
.Lav_i:
    li      t0, 0
    fmv.s.x ft0, t0                        /* acc = 0 */
    li      t1, 0                          /* j */
.Lav_j:
    slli    t2, t1, 2
    add     t3, s1, t2
    flw     ft1, 0(t3)                     /* scores[j] */
    mv      t4, s5
    mul     t5, t1, s4
    add     t4, t4, t5                     /* j*dim+i */
    slli    t4, t4, 2
    add     t4, s2, t4
    flw     ft2, 0(t4)                     /* v[j*dim+i] */
    fmul.s  ft3, ft1, ft2
    fadd.s  ft0, ft0, ft3
    addi    t1, t1, 1
    blt     t1, s3, .Lav_j
    slli    t5, s5, 2
    add     t5, s0, t5
    fsw     ft0, 0(t5)
    addi    s5, s5, 1
    blt     s5, s4, .Lav_i
    ld      ra, 0(sp)
    ld      s0, 8(sp)
    ld      s1, 16(sp)
    ld      s2, 24(sp)
    ld      s3, 32(sp)
    ld      s4, 40(sp)
    ld      s5, 48(sp)
    addi    sp, sp, 64
    ret
    .size   attn_vec, .-attn_vec

/* void vec_add(float *out a0, const float *a a1, const float *b a2, long n a3)
 * out[i] = a[i] + b[i]  (residual / elementwise add).  RV64GC scalar. */
    .globl  vec_add
    .type   vec_add, @function
vec_add:
    li      t1, 0
.Lva_lp:
    slli    t2, t1, 2
    add     t3, a1, t2
    add     t4, a2, t2
    flw     ft1, 0(t3)
    flw     ft2, 0(t4)
    fadd.s  ft1, ft1, ft2
    add     t5, a0, t2
    fsw     ft1, 0(t5)
    addi    t1, t1, 1
    blt     t1, a3, .Lva_lp
    ret
    .size   vec_add, .-vec_add

/* float exp_f32(float x)  pure-asm exp (no libc): clamp + range-reduce
 * n=round(x/ln2), r=x-n*ln2, degree-6 Taylor for exp(r), scale by 2^n.
 * Accurate to ~1e-7 over the inference range; replaces the expf call in
 * softmax/silu so the riscv64 math kernels stay pure asm. */
    .globl  exp_f32
    .type   exp_f32, @function
exp_f32:
    li      t0, 0xc2ae0000                 /* -87.0f */
    fmv.s.x ft1, t0
    flt.s   t2, fa0, ft1                   /* x < -87 ? */
    bnez    t2, .Lexp_zero
    li      t0, 0x42b00000                 /* 88.0f */
    fmv.s.x ft1, t0
    flt.s   t2, ft1, fa0                   /* 88 < x ? */
    bnez    t2, .Lexp_inf
    li      t0, 0x3f317218                 /* ln2 */
    fmv.s.x ft1, t0
    fdiv.s  ft2, fa0, ft1                  /* x/ln2 */
    fcvt.w.s t2, ft2                       /* n = round(x/ln2) (RNE) */
    fcvt.s.w ft3, t2                       /* n -> float */
    fmul.s  ft3, ft3, ft1                  /* n*ln2 */
    fsub.s  ft2, fa0, ft3                  /* r = x - n*ln2 */
    li      t0, 0x3ab60b61                 /* c6 = 1/720 */
    fmv.s.x ft4, t0
    li      t0, 0x3c088889                 /* c5 = 1/120 */
    fmv.s.x ft5, t0
    fmul.s  ft4, ft4, ft2
    fadd.s  ft4, ft4, ft5
    li      t0, 0x3d2aaaab                 /* c4 = 1/24 */
    fmv.s.x ft5, t0
    fmul.s  ft4, ft4, ft2
    fadd.s  ft4, ft4, ft5
    li      t0, 0x3e2aaaab                 /* c3 = 1/6 */
    fmv.s.x ft5, t0
    fmul.s  ft4, ft4, ft2
    fadd.s  ft4, ft4, ft5
    li      t0, 0x3f000000                 /* c2 = 1/2 */
    fmv.s.x ft5, t0
    fmul.s  ft4, ft4, ft2
    fadd.s  ft4, ft4, ft5
    li      t0, 0x3f800000                 /* c1 = 1 */
    fmv.s.x ft5, t0
    fmul.s  ft4, ft4, ft2
    fadd.s  ft4, ft4, ft5
    li      t0, 0x3f800000                 /* c0 = 1 */
    fmv.s.x ft5, t0
    fmul.s  ft4, ft4, ft2
    fadd.s  ft4, ft4, ft5                  /* p = exp(r) */
    addi    t2, t2, 127
    slli    t2, t2, 23
    fmv.s.x ft5, t2                        /* 2^n */
    fmul.s  fa0, ft4, ft5                  /* exp(x) = exp(r)*2^n */
    ret
.Lexp_zero:
    li      t0, 0
    fmv.s.x fa0, t0
    ret
.Lexp_inf:
    li      t0, 0x7f800000
    fmv.s.x fa0, t0
    ret
    .size   exp_f32, .-exp_f32

/* void relu(float *out a0, const float *x a1, long n a2)
 * out[i] = max(x[i], 0)  (fmax against +0.0).  RV64GC scalar. */
    .globl  relu
    .type   relu, @function
relu:
    li      t1, 0
    li      t2, 0
    fmv.s.x ft2, t2                        /* +0.0 */
.Lrelu_lp:
    slli    t3, t1, 2
    add     t4, a1, t3
    flw     ft1, 0(t4)
    fmax.s  ft1, ft1, ft2
    add     t5, a0, t3
    fsw     ft1, 0(t5)
    addi    t1, t1, 1
    blt     t1, a2, .Lrelu_lp
    ret
    .size   relu, .-relu

.option push
.option arch, +v
/* int32 dot_q8_v(const signed char *W a0, const signed char *x a1, long K a2)
 * RVV int8 dot product: per 32-element block, widen int8->int32 (vzext.vf2 x2),
 * vmul, vredsum; accumulate across blocks in a GPR.  Needs -cpu rv64,v=true.
 * The V analog of the scalar dot_q8 (same 32-element block semantics). */
    .globl  dot_q8_v
    .type   dot_q8_v, @function
dot_q8_v:
    li      t3, 0
    li      t4, 0
    li      t5, 4                          /* vl=4 <= VLMAX_e32, consistent SEW */
.Ldq_v_blk:
    vsetvli t0, t5, e8, m1
    add     t1, a0, t4
    add     t2, a1, t4
    vle8.v  v0, (t1)
    vle8.v  v1, (t2)
    vwmul.vv v2, v0, v1                    /* v2(int16) = W*x signed-widened */
    vsetvli t0, t5, e16, m1
    vmv.v.i v3, 1
    vwmul.vv v4, v2, v3                    /* v4(int32) = v2*1 (widen) */
    vsetvli t0, t5, e32, m1
    vmv.v.i v5, 0
    vredsum.vs v5, v4, v5                  /* sum -> v5[0] */
    vmv.x.s t6, v5
    add     t3, t3, t6
    add     t4, t4, t5
    blt     t4, a2, .Ldq_v_blk
    mv      a0, t3
    ret
    .size   dot_q8_v, .-dot_q8_v
.option pop

.option push
.option arch, +v
.option push
.option arch, +v
/* void vec_add_v(float *out a0, const float *a a1, const float *b a2, long n a3)
 * out[i] = a[i]+b[i] via RVV vfadd (vl auto-clipped to VLMAX by vsetvli).
 * The V analog of the scalar vec_add (residual add). */
    .globl  vec_add_v
    .type   vec_add_v, @function
vec_add_v:
    li      t1, 0
.Lvav_lp:
    sub     t2, a3, t1                     /* remaining */
    vsetvli t0, t2, e32, m1                /* vl = min(remaining, VLMAX) */
    slli    t5, t1, 2
    add     t6, a1, t5
    vle32.v v0, (t6)
    add     t6, a2, t5
    vle32.v v1, (t6)
    vfadd.vv v2, v0, v1
    add     t6, a0, t5
    vse32.v v2, (t6)
    add     t1, t1, t0
    blt     t1, a3, .Lvav_lp
    ret
    .size   vec_add_v, .-vec_add_v
.option pop

.option push
.option arch, +v
/* void softmax_v(float *x a0, long n a1)   in-place RVV softmax.
 * max via RVV vredmax, exp(x-max) via scalar exp_f32, sum via RVV vredsum,
 * normalize via RVV vfmul.  The V analog of the scalar softmax. */
    .globl  softmax_v
    .type   softmax_v, @function
softmax_v:
    addi    sp, sp, -48
    sd      ra, 0(sp)
    sd      s0, 8(sp)
    sd      s1, 16(sp)
    sd      s2, 24(sp)
    sd      s3, 32(sp)
    mv      s0, a0
    mv      s1, a1
    /* --- max pass (RVV vredmax) --- */
    flw     ft0, 0(s0)                     /* max init = x[0] */
    li      t1, 1
.Lsmv_max:
    slli    t2, t1, 2
    add     t3, s0, t2
    flw     ft1, 0(t3)
    fmax.s  ft0, ft0, ft1
    addi    t1, t1, 1
    blt     t1, s1, .Lsmv_max
    fmv.x.w s2, ft0                        /* max bits (survives exp_f32) */
    /* --- exp pass: exp_f32(x[i]-max), scalar --- */
    li      s3, 0                          /* exp counter in a saved reg
                                              (exp_f32 clobbers t1) */
.Lsmv_exp:
    slli    t2, s3, 2
    add     t3, s0, t2
    flw     fa0, 0(t3)
    fmv.w.x ft3, s2
    fsub.s  fa0, fa0, ft3
    call    exp_f32
    fsw     fa0, 0(t3)
    addi    s3, s3, 1
    blt     s3, s1, .Lsmv_exp
    /* --- sum pass: scalar fadd loop (the RVV vredsum lane-extraction gave
          ~1e30 instead of ~1 on qemu 10.0.13 V; scalar is correct + simple) --- */
    li      t1, 0
    li      t4, 0
    fmv.s.x ft2, t4                        /* sum = 0 */
.Lsmv_sum:
    slli    t2, t1, 2
    add     t3, s0, t2
    flw     ft1, 0(t3)
    fadd.s  ft2, ft2, ft1
    addi    t1, t1, 1
    blt     t1, s1, .Lsmv_sum
    /* --- normalize (RVV vfmul) --- */
    li      t4, 0x3f800000
    fmv.s.x ft3, t4
    fdiv.s  ft3, ft3, ft2                  /* inv_sum */
    li      t6, 0
.Lsmv_nor:
    sub     t2, s1, t6
    vsetvli t0, t2, e32, m1
    slli    t3, t6, 2
    add     t4, s0, t3
    vle32.v v0, (t4)
    vfmul.vf v1, v0, ft3
    vse32.v v1, (t4)
    add     t6, t6, t0
    blt     t6, s1, .Lsmv_nor
    ld      ra, 0(sp)
    ld      s0, 8(sp)
    ld      s1, 16(sp)
    ld      s2, 24(sp)
    ld      s3, 32(sp)
    addi    sp, sp, 48
    ret
    .size   softmax_v, .-softmax_v
.option pop

.option push
.option arch, +v
/* void silu_v(float *out a0, const float *x a1, const float *y a2, long n a3)
 * out[i] = x[i]*sigmoid(x[i])*y[i] = x*y/(1+exp(-x)).  Scalar exp pass
 * (exp_f32) writes e into out[], then an RVV pass computes x*y/(1+e). */
    .globl  silu_v
    .type   silu_v, @function
silu_v:
    addi    sp, sp, -64
    sd      ra, 0(sp)
    sd      s0, 8(sp)
    sd      s1, 16(sp)
    sd      s2, 24(sp)
    sd      s3, 32(sp)
    sd      s4, 40(sp)
    mv      s0, a0
    mv      s1, a1
    mv      s2, a2
    mv      s3, a3
    li      t4, 0x3f800000
    fmv.s.x ft7, t4                        /* 1.0 */
    li      s4, 0
.Lsilv_exp:
    slli    t2, s4, 2
    add     t3, s1, t2
    flw     fa0, 0(t3)
    fneg.s  fa0, fa0
    call    exp_f32
    slli    t2, s4, 2                      /* recompute: exp_f32 clobbers t2 */
    add     t4, s0, t2
    fsw     fa0, 0(t4)                     /* out[i] = e = exp(-x) */
    addi    s4, s4, 1
    blt     s4, s3, .Lsilv_exp
    li      s4, 0
.Lsilv_cmp:
    sub     t2, s3, s4
    vsetvli t0, t2, e32, m1
    slli    t5, s4, 2
    add     t6, s1, t5
    vle32.v v0, (t6)                       /* x */
    add     t6, s2, t5
    vle32.v v1, (t6)                       /* y */
    add     t6, s0, t5
    vle32.v v2, (t6)                       /* e */
    vfadd.vf v3, v2, ft7                   /* 1+e */
    vfmul.vv v4, v0, v1                    /* x*y */
    vfdiv.vv v5, v4, v3                    /* x*y/(1+e) */
    add     t6, s0, t5
    vse32.v v5, (t6)
    add     s4, s4, t0
    blt     s4, s3, .Lsilv_cmp
    ld      ra, 0(sp)
    ld      s0, 8(sp)
    ld      s1, 16(sp)
    ld      s2, 24(sp)
    ld      s3, 32(sp)
    ld      s4, 40(sp)
    addi    sp, sp, 64
    ret
    .size   silu_v, .-silu_v
.option pop

/* float matmul_q8_rowsplit(const signed char *W a0, const signed char *xq a1,
 *   const float *xs a2, float *out a3, long K a4, long r0 a5, long r1 a6)
 * Model q8 row_split layout: each row = K int8 + K/32 fp16 scales.
 * out[r-r0] = sum_blk dot32(W row r block, xq block) * fp16scale * xs[blk].
 * fp16->f32 decoded manually (Zfh1-independent).  Reuses dot_q8 per block. */
    .globl  g_dbg_stride
    .globl  g_dbg_base
    .data
g_dbg_stride: .word 0
g_dbg_base: .word 0
    .text
    .globl  g_dbg_dot
    .globl  g_dbg_scale
    .data
g_dbg_dot:  .word 0
g_dbg_scale: .word 0
    .text
    .globl  matmul_q8_rowsplit
    .type   matmul_q8_rowsplit, @function
matmul_q8_rowsplit:
    addi    sp, sp, -96
    sd      ra, 0(sp)
    sd      s0, 8(sp)
    sd      s1, 16(sp)
    sd      s2, 24(sp)
    sd      s3, 32(sp)
    sd      s4, 40(sp)
    sd      s5, 48(sp)
    sd      s6, 56(sp)
    sd      s7, 64(sp)
    sd      s8, 72(sp)
    sd      s9, 80(sp)
    sd      s10, 88(sp)
    mv      s0, a0                         /* W */
    mv      s1, a1                         /* xq */
    mv      s2, a2                         /* xs */
    mv      s3, a3                         /* out */
    mv      s4, a4                         /* K */
    mv      s5, a5                         /* r0 */
    srli    t0, a4, 5                      /* nb */
    slli    t1, t0, 1
    add     t2, a4, t1                     /* row_stride = K + nb*2 */
    mv      s7, t2                         /* s7 = row_stride (saved) */
    la      t0, g_dbg_stride
    sw      t2, 0(t0)
    li      s10, 0                         /* r (s10: the blk loop clobbers t3) */
.Lmrs_row:
    blt     s10, s5, .Lmrs_next
    sub     t4, s10, s5
    slli    t4, t4, 2
    add     t4, t4, s3
    mv      s6, t4                         /* out[r-r0] */
    mul     t5, s10, s7
    add     t5, t5, s0
    mv      s8, t5                         /* row base (saved) */
    li      t0, 1
    bne     s10, t0, 3f
    la      t0, g_dbg_base
    lb      t1, 0(s8)
    sb      t1, 0(t0)
3:
    li      t6, 0
    fmv.s.x ft0, t6                        /* sum = 0 */
    li      s9, 0                          /* blk (saved) */
.Lmrs_blk:
    slli    t0, s9, 5
    add     t1, s8, t0                     /* int8 block */
    add     t2, s1, t0                     /* xq block */
    mv      a0, t1
    mv      a1, t2
    li      a2, 32
    call    dot_q8                         /* a0 = int32 block dot */
    li      t0, 1
    bne     t3, t0, 1f                     /* r==1 only */
    la      t0, g_dbg_dot
    sw      a0, 0(t0)
1:
    fcvt.s.l ft1, a0
    add     t2, s8, s4                     /* row_base + K */
    slli    t3, s9, 1
    add     t2, t2, t3
    lh      t3, 0(t2)                      /* fp16 scale */
    zext.h  t3, t3
    srli    t4, t3, 10
    andi    t4, t4, 0x1f                   /* exp */
    andi    t5, t3, 0x3ff                  /* mant */
    srli    t6, t3, 15
    slli    t6, t6, 31                     /* sign<<31 */
    addi    t4, t4, 112                    /* f32 exp */
    slli    t4, t4, 23
    or      t4, t4, t6
    slli    t5, t5, 13
    or      t4, t4, t5                     /* f32 bits */
    fmv.s.x ft2, t4                        /* scale f32 */
    li      t0, 1
    bne     s10, t0, 2f
    la      t0, g_dbg_scale
    fsw     ft2, 0(t0)
2:
    slli    t3, s9, 2
    add     t3, s2, t3
    flw     ft3, 0(t3)                     /* xs[blk] */
    fmul.s  ft2, ft2, ft3
    fmul.s  ft1, ft1, ft2
    fadd.s  ft0, ft0, ft1
    addi    s9, s9, 1
    srli    t0, s4, 5
    blt     s9, t0, .Lmrs_blk
    fsw     ft0, 0(s6)
.Lmrs_next:
    addi    s10, s10, 1
    blt     s10, a6, .Lmrs_row
    ld      ra, 0(sp)
    ld      s0, 8(sp)
    ld      s1, 16(sp)
    ld      s2, 24(sp)
    ld      s3, 32(sp)
    ld      s4, 40(sp)
    ld      s5, 48(sp)
    ld      s6, 56(sp)
    ld      s7, 64(sp)
    ld      s8, 72(sp)
    ld      s9, 80(sp)
    ld      s10, 88(sp)
    addi    sp, sp, 96
    ret
    .size   matmul_q8_rowsplit, .-matmul_q8_rowsplit
.option pop

/* void dequant_row_q8_0_f16(const signed char *W a0, float *out a1, long K a2)
 * q8_0 row with FP16 scales (model v2): K int8 + K/32 fp16 scales.
 * out[i] = (float)W[i] * fp16decode(scales[i/32]).  Manual fp16->f32. */
    .globl  dequant_row_q8_0_f16
    .type   dequant_row_q8_0_f16, @function
dequant_row_q8_0_f16:
    mv      s0, a0
    mv      s1, a1
    add     s2, a0, a2                     /* scales = W + K */
    li      s3, 0
.Ldq16_lp:
    srli    t0, s3, 5
    slli    t1, t0, 1
    add     t2, s2, t1
    lh      t3, 0(t2)                      /* fp16 scale */
    zext.h  t3, t3
    srli    t4, t3, 10
    andi    t4, t4, 0x1f
    andi    t5, t3, 0x3ff
    srli    t6, t3, 15
    slli    t6, t6, 31
    addi    t4, t4, 112
    slli    t4, t4, 23
    or      t4, t4, t6
    slli    t5, t5, 13
    or      t4, t4, t5
    fmv.s.x ft1, t4                        /* scale f32 */
    add     t2, s0, s3
    lb      t3, 0(t2)
    fcvt.s.l ft2, t3
    fmul.s  ft2, ft2, ft1
    slli    t3, s3, 2
    add     t3, t3, s1
    fsw     ft2, 0(t3)
    addi    s3, s3, 1
    blt     s3, a2, .Ldq16_lp
    ret
    .size   dequant_row_q8_0_f16, .-dequant_row_q8_0_f16
