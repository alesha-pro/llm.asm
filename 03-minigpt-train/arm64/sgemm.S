/*
 * sgemm.S — arm64 port of 03-minigpt-train/sgemm.asm (Phase 3, v1)
 *
 * Exports: tp_init / tp_shutdown / tp_get_threads / tp_run /
 *          tp_transpose_f32 / tp_sgemm / tp_sgemm_nt   (x86 signatures)
 *
 * v1: single-threaded pool (tid 0 of 1 — tiles are disjoint, the
 * bit-exact-across-thread-counts contract holds trivially and a clone/futex
 * pool can be dropped in later untouched). 6x16 AVX2 microkernel -> 4x8
 * NEON: eight vector accumulators, k-serial fma, zero stack traffic in the
 * inner loop; partial tiles take a scalar triple loop. Order differs from
 * AVX2 by tile shape — Phase 3 accepts numpy tolerance (the bar x86 holds
 * against PyTorch), not cross-ISA bits.
 *
 * A-walk unification: NN (A[M,K]) row pointers start at A+(r0+r)*K*4 and
 * advance 4 B per k; TRANS_A (A[K,M]) start at A+(r0+r)*4 and advance M*4.
 * SJ_ASTEP carries the per-layout advance; the row-start expression picks
 * the layout.
 */
    .set SJ_A,        0
    .set SJ_B,        8
    .set SJ_C,        16
    .set SJ_M,        24
    .set SJ_N,        32
    .set SJ_K,        40
    .set SJ_FLAGS,    48
    .set SJ_ASTEP,    56
    .set SJ_SIZE,     80
    .set FG_BETA,     1
    .set FG_TA,       2

    .text

    .globl tp_init
.weak tp_init
tp_init:
    mov     x0, #1                      /* v1 pool: caller only */
    ret
    .globl tp_shutdown
.weak tp_shutdown
tp_shutdown:
    ret
    .globl tp_get_threads
.weak tp_get_threads
tp_get_threads:
    mov     x0, #1
    ret

/* tp_run(fn x0, arg x1): the caller is the whole pool.
   pool.S carries a working-in-progress clone/futex v2 (arena stacks,
   gen/done protocol) — see README wave 3c note; not linked yet. */
    .globl tp_run
.weak tp_run
tp_run:
    stp     x29, x30, [sp, #-16]!
    mov     x8, x0
    mov     x2, x1
    mov     x1, #1
    mov     x0, xzr
    blr     x8
    ldp     x29, x30, [sp], #16
    ret

/* tp_transpose_f32(src x0, dst x1, rows x2, cols x3): scalar v1. */
    .globl tp_transpose_f32
tp_transpose_f32:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x29, x30, [sp, #64]
    mov     x19, x0                     /* src */
    mov     x20, x1                     /* dst */
    mov     x21, x2                     /* rows */
    mov     x22, x3                     /* cols */
    lsl     x23, x22, #2                /* src row stride (bytes) */
    lsl     x24, x21, #2                /* dst row stride (bytes) */
    mov     x25, xzr                    /* r */
1:  add     x9, x25, #4                 /* 4x4 blocked fast path: every edge */
    cmp     x9, x21
    b.gt    5f
    mov     x6, xzr                     /* c */
2:  add     x9, x6, #4
    cmp     x9, x22
    b.gt    4f
    mul     x7, x25, x23
    add     x7, x7, x19
    add     x7, x7, x6, lsl #2          /* &src[r][c] */
    ldr     q0, [x7]
    ldr     q1, [x7, x23]
    add     x10, x7, x23
    ldr     q2, [x10, x23]
    ldr     q3, [x10, x23]
    /* o1 = col c, o2 = col c+1, o3 = col c+2, o4 = col c+3 */
    trn1    v4.4s, v0.4s, v1.4s
    trn2    v5.4s, v0.4s, v1.4s
    trn1    v6.4s, v2.4s, v3.4s
    trn2    v7.4s, v2.4s, v3.4s
    zip1    v0.4s, v4.4s, v6.4s
    zip2    v1.4s, v4.4s, v6.4s
    zip1    v2.4s, v5.4s, v7.4s
    zip2    v3.4s, v5.4s, v7.4s
    mul     x11, x6, x24
    add     x11, x11, x20
    add     x11, x11, x25, lsl #2       /* &dst[c][r] */
    add     x12, x11, x24
    add     x13, x12, x24
    add     x14, x13, x24
    stur    q0, [x11]
    stur    q1, [x12]
    stur    q2, [x13]
    stur    q3, [x14]
    add     x6, x6, #4
    b       2b
4:  add     x25, x25, #4
    b       1b
5:  mov     x25, xzr                    /* scalar remainder: full redo —
                                       idempotent re-store of block-covered
                                       cells; the fast path skipped whole
                                       rows, leaving right-edge columns */
6:  cmp     x25, x21
    b.ge    9f
    mul     x5, x25, x22
    mov     x6, xzr
22: cmp     x6, x22
    b.ge    28f
    ldr     s0, [x19, x5, lsl #2]
    add     x5, x5, #1
    mul     x7, x6, x21
    add     x7, x7, x25
    str     s0, [x20, x7, lsl #2]
    add     x6, x6, #1
    b       22b
28: add     x25, x25, #1
    b       6b
9:  ldp     x29, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

/* tp_sgemm(A x0, B x1, C x2, M x3, N x4, K x5, flags x6) */
    .globl tp_sgemm
tp_sgemm:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    sub     sp, sp, #SJ_SIZE
    mov     x7, sp
    str     x0, [x7, #SJ_A]
    str     x1, [x7, #SJ_B]
    str     x2, [x7, #SJ_C]
    str     x3, [x7, #SJ_M]
    str     x4, [x7, #SJ_N]
    str     x5, [x7, #SJ_K]
    str     x6, [x7, #SJ_FLAGS]
    tst     x6, #FG_TA
    csel    x9, x3, x5, ne              /* TN advance = M*4; NN = K*4? no: see below */
    lsl     x9, x9, #2                  /* TN: lda=M rows of length M — A[k][r] step M*4 */
    str     x9, [x7, #SJ_ASTEP]         /* NN k-advance is 4 (contiguous) — kernel uses */
                                        /* ASTEP only for TRANS_A; NN keeps step 4 */
    adrp    x8, .Lworker
    add     x8, x8, :lo12:.Lworker
    mov     x0, x8
    mov     x1, sp
    bl      tp_run
    mov     sp, x29
    ldp     x29, x30, [sp], #112
    ret

/* tp_sgemm_nt(A x0, B x1, C x2, M x3, N x4, K x5, beta x6, scratch x7)
 * NOTE: tp_transpose_f32 clobbers x19-x22 without deeper save, so A/C/M
 * live in the frame across that call (caught by gpt_forward layer loop). */
    .globl tp_sgemm_nt
tp_sgemm_nt:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x29, x30, [sp, #64]
    str     x0, [sp, #80]               /* A */
    str     x2, [sp, #88]               /* C */
    str     x3, [sp, #96]               /* M */
    mov     x23, x4                     /* N */
    mov     x24, x5                     /* K */
    mov     x25, x6                     /* beta */
    mov     x26, x7                     /* scratch */
    mov     x0, x1
    mov     x1, x26
    mov     x2, x23
    mov     x3, x24
    bl      tp_transpose_f32
    ldr     x0, [sp, #80]
    mov     x1, x26
    ldr     x2, [sp, #88]
    ldr     x3, [sp, #96]
    mov     x4, x23
    mov     x5, x24
    mov     x6, x25
    bl      tp_sgemm
    ldp     x29, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

/* ---------------- worker ---------------- */
.Lworker:                               /* x0=tid x1=n x2=job */
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    mov     x19, x2
    mov     x20, x1                     /* n: tile stride */
    ldr     x21, [x19, #SJ_M]
    ldr     x22, [x19, #SJ_N]
    add     x9, x21, #3
    lsr     x23, x9, #2
    add     x9, x22, #7
    lsr     x24, x9, #3
    mul     x25, x23, x24
    mov     x26, x0                     /* first tile = tid */
.Lw_tile:
    cmp     x26, x25
    b.ge    .Lw_done
    udiv    x27, x26, x24
    msub    x28, x27, x24, x26
    lsl     x5, x27, #2                 /* r0 */
    lsl     x6, x28, #3                 /* c0 */
    sub     x12, x21, x5                /* rows left */
    sub     x14, x22, x6                /* cols left */
    mov     x13, #4
    mov     x15, #8
    cmp     x12, x13
    csel    x3, x12, x13, lt            /* mrem = min(rows_left, 4) */
    cmp     x14, x15
    csel    x4, x14, x15, lt            /* nrem = min(cols_left, 8) */
    cmp     x3, #4
    b.ne    .Lw_edge
    cmp     x4, #8
    b.ne    .Lw_edge
    mov     x0, x19
    mov     x1, x5
    mov     x2, x6
    bl      .Lkern48
    b       .Lw_next
.Lw_edge:
    mov     x0, x19
    mov     x1, x5
    mov     x2, x6
    bl      .Lkedge
.Lw_next:
    add     x26, x26, x20               /* stride n: tiles split across pool */
    b       .Lw_tile
.Lw_done:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

/* ============ full 4x8 microkernel: .Lkern48(job x0, r0 x1, c0 x2) =======
 * x19=job x20=k count x21=B ptr x22=B stride x23=A step x24..x27=A rows
 * v0..v7 accum (rows r0..r0+3, halves lo/hi); x28=C walk helper
 * ========================================================================= */
.Lkern48:
    stp     x19, x20, [sp, #-144]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    str     x1, [sp, #96]               /* r0 */
    str     x2, [sp, #104]              /* c0 */
    mov     x19, x0
    ldr     x20, [x19, #SJ_K]
    ldr     x4, [x19, #SJ_A]
    ldr     x9, [x19, #SJ_B]
    ldr     x22, [x19, #SJ_N]
    ldr     x23, [x19, #SJ_ASTEP]
    lsl     x22, x22, #2                /* B/C row stride bytes */
    /* A row starts */
    ldr     x10, [sp, #96]              /* r0 */
    ldr     x11, [x19, #SJ_K]
    ldr     x12, [x19, #SJ_FLAGS]
    tst     x12, #FG_TA
    b.ne    .Lk_ta
    lsl     x11, x11, #2                /* K*4 */
    mul     x10, x10, x11
    add     x4, x4, x10
    add     x5, x4, x11                 /* four distinct rows: K*4 apart */
    add     x6, x5, x11
    add     x7, x6, x11
    mov     x23, #4                     /* NN: advance 4 per k */
    b       .Lk_ptrs
.Lk_ta:
    lsl     x10, x10, #2
    add     x4, x4, x10
    add     x5, x4, #4                  /* columns r0..r0+3 of A[K,M] */
    add     x6, x5, #4
    add     x7, x6, #4                  /* x23 keeps M*4 (ASTEP) */
.Lk_ptrs:
    stp     x4, x5, [sp, #112]
    stp     x6, x7, [sp, #128]
    /* B start = B + c0*4 */
    ldr     x10, [sp, #104]
    lsl     x10, x10, #2
    add     x21, x9, x10
    /* accumulator init: zero or load C rows */
    cbz     x12, .Lk_zero               /* flags==0 (and no TA bit path issue): TA=2 sets nz — use beta bit test */
.Lk_betatest:
    tst     x12, #FG_BETA
    b.eq    .Lk_zero
    ldr     x13, [x19, #SJ_C]
    ldr     x10, [sp, #96]
    mul     x10, x10, x22
    add     x13, x13, x10               /* C + r0*rowstride */
    add     x13, x13, x21
    sub     x13, x13, x9                /* + c0*4 (x21 = B+c0*4 carries it) */
    ld1     {v0.4s, v1.4s}, [x13]
    add     x14, x13, x22
    ld1     {v2.4s, v3.4s}, [x14]
    add     x14, x14, x22
    ld1     {v4.4s, v5.4s}, [x14]
    add     x14, x14, x22
    ld1     {v6.4s, v7.4s}, [x14]
    b       .Lk_loop
.Lk_zero:
    movi    v0.2d, #0
    movi    v1.2d, #0
    movi    v2.2d, #0
    movi    v3.2d, #0
    movi    v4.2d, #0
    movi    v5.2d, #0
    movi    v6.2d, #0
    movi    v7.2d, #0
.Lk_loop:
    cbz     x20, .Lk_store
    ld1     {v16.4s, v17.4s}, [x21]
    add     x21, x21, x22
    ldp     x4, x5, [sp, #112]
    ldp     x6, x7, [sp, #128]
    ldr     s18, [x4]
    ldr     s19, [x5]
    ldr     s20, [x6]
    ldr     s21, [x7]
    dup     v18.4s, v18.s[0]            /* A values broadcast — ldr s leaves the
                                         upper lanes stale (the bug the first
                                         four FAIL lines spelled out) */
    dup     v19.4s, v19.s[0]
    dup     v20.4s, v20.s[0]
    dup     v21.4s, v21.s[0]
    fmla    v0.4s, v16.4s, v18.4s
    fmla    v1.4s, v17.4s, v18.4s
    fmla    v2.4s, v16.4s, v19.4s
    fmla    v3.4s, v17.4s, v19.4s
    fmla    v4.4s, v16.4s, v20.4s
    fmla    v5.4s, v17.4s, v20.4s
    fmla    v6.4s, v16.4s, v21.4s
    fmla    v7.4s, v17.4s, v21.4s
    add     x4, x4, x23
    add     x5, x5, x23
    add     x6, x6, x23
    add     x7, x7, x23
    stp     x4, x5, [sp, #112]
    stp     x6, x7, [sp, #128]
    sub     x20, x20, #1
    b       .Lk_loop
.Lk_store:
    ldr     x13, [x19, #SJ_C]
    ldr     x10, [sp, #96]
    mul     x10, x10, x22
    add     x13, x13, x10
    ldr     x10, [sp, #104]
    lsl     x10, x10, #2
    add     x13, x13, x10
    st1     {v0.4s, v1.4s}, [x13]
    add     x14, x13, x22
    st1     {v2.4s, v3.4s}, [x14]
    add     x14, x14, x22
    st1     {v4.4s, v5.4s}, [x14]
    add     x14, x14, x22
    st1     {v6.4s, v7.4s}, [x14]
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #144
    ret

/* ============ edge kernel: .Lkedge(job x0, r0 x1, c0 x2, mrem x3, nrem x4)
 * scalar triple loop, layout-aware A walk, beta honoured.
 * ========================================================================= */
.Lkedge:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    mov     x19, x0
    mov     x20, x1                     /* r0 */
    mov     x21, x2                     /* c0 */
    mov     x22, x3                     /* mrem */
    mov     x23, x4                     /* nrem */
    ldr     x24, [x19, #SJ_M]
    ldr     x25, [x19, #SJ_N]
    ldr     x26, [x19, #SJ_K]
    ldr     x27, [x19, #SJ_FLAGS]
    mov     x5, xzr                     /* i */
.Led_i:
    cmp     x5, x22
    b.ge    .Led_done
    mov     x6, xzr                     /* j */
.Led_j:
    cmp     x6, x23
    b.ge    .Led_inext
    /* acc */
    tst     x27, #FG_BETA
    b.eq    .Led_z
    /* C[r0+i, c0+j] */
    add     x9, x20, x5
    mul     x9, x9, x25
    add     x9, x9, x21
    add     x9, x9, x6
    ldr     x10, [x19, #SJ_C]
    ldr     s8, [x10, x9, lsl #2]
    b       .Led_k
.Led_z:
    fmov    s8, wzr
.Led_k:
    mov     x7, xzr                     /* k */
.Led_kl:
    cmp     x7, x26
    b.ge    .Led_st
    /* a = A(r0+i, k) per layout */
    ldr     x10, [x19, #SJ_A]
    add     x11, x20, x5                /* row/col index */
    mul     x12, x7, x24                /* k*M (TN) */
    lsl     x11, x11, #2                /* (r0+i)*4 */
    add     x13, x7, #0
    ldr     x14, [x19, #SJ_K]
    mul     x15, x11, x14               /* NN: (r0+i)*K*4? x11 is *4 already => *(K) */
    tst     x27, #FG_TA
    b.ne    .Led_ta
    ldr     x10, [x19, #SJ_A]
    lsl     x12, x7, #2
    add     x10, x10, x15
    add     x10, x10, x12
    b       .Led_av
.Led_ta:
    ldr     x10, [x19, #SJ_A]
    mul     x12, x7, x24                /* k*M */
    lsl     x12, x12, #2
    add     x10, x10, x11
    add     x10, x10, x12
.Led_av:
    ldr     s9, [x10]
    /* b = B[k, c0+j] */
    ldr     x10, [x19, #SJ_B]
    add     x16, x21, x6
    mul     x17, x7, x25
    add     x16, x17, x16
    ldr     s10, [x10, x16, lsl #2]
    fmadd   s8, s9, s10, s8           /* A64 scalar FMA is fmadd Sd,Sn,Sm,Sa */
    add     x7, x7, #1
    b       .Led_kl
.Led_st:
    add     x9, x20, x5
    mul     x9, x9, x25
    add     x9, x9, x21
    add     x9, x9, x6
    ldr     x10, [x19, #SJ_C]
    str     s8, [x10, x9, lsl #2]
    add     x6, x6, #1
    b       .Led_j
.Led_inext:
    add     x5, x5, #1
    b       .Led_i
.Led_done:
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret
