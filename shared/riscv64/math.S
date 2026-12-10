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
