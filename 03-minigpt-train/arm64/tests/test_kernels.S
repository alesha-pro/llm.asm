/* test_kernels.S — one kernel job per process (Phase 3 arm64 wave 1).
 * header (32B): mode u32 | eps u32 (f32 bits, mode 2; 0 for mode 3) | N u64 | D u64
 * mode 2 (fwd):  stdin x[N*D], w[D]      -> stdout out[N*D], inv_rms[N]
 * mode 3 (bwd):  stdin dy, x, w, inv_rms, dw0 -> stdout dx[N*D], dw[D]
 * Region map (pool-relative):
 *   0      fwd x    / bwd dy
 *   64K    fwd w    / bwd x
 *   128K   fwd out  / bwd w
 *   192K   fwd ir   / bwd ir (in)
 *   224K               bwd dw (in-place)
 *   256K               bwd dx
 */
    .set P0, 0
    .set P1, 65536
    .set P2, 131072
    .set P3, 196608
    .set P4, 229376
    .set P5, 262144
    .set P6, 327680
    .set P7, 393216
    .set P8, 458752

    .text
    .globl _start
_start:
    adrp    x19, pool
    add     x19, x19, :lo12:pool        /* region base */
    mov     x1, x19
    mov     x2, #32
    bl      rdall
    ldr     w20, [x19]                  /* mode */
    ldr     w21, [x19, #4]              /* eps bits */
    ldr     x22, [x19, #8]              /* N */
    ldr     x23, [x19, #16]             /* D */
    mul     x24, x22, x23               /* N*D */
    cmp     w20, #3
    b.eq    .Lbwd_in
    cmp     w20, #2
    b.eq    .Lfwd
    cbz     w20, .Lrope
    cmp     w20, #4
    b.eq    .Lmha
    cmp     w20, #5
    b.eq    .Ladamw
    cmp     w20, #13
    b.eq    .Lce
    cmp     w20, #8
    b.eq    .Lmhabwd
    cmp     w20, #9
    b.eq    .Lgnorm
    cmp     w20, #10
    b.eq    .Lnorm4
    cmp     w20, #11
    b.eq    .Llr
    cmp     w20, #12
    b.eq    .Lrng
    cmp     w20, #7
    b.eq    .Lsm7
    cmp     w20, #6
    b.eq    .Lvscale
    b       .Lswiglu

/* mode 4 mha_fwd: B=1,H=2,hd=8 fixed; N=T, scale bits @4.
   in Q=P0,K=P1,V=P2 (T*16 f each) -> dump probs P=BH*T*T? p layout [bh,T,T]:
   dump P (2*T*T f from P3) + out (P4). */
.Lmha:
    mov     x1, x19
    mov     x2, x24, lsl #1             /* Q = T*hd*2? N*T * D*hd*H=T*16: x24=T*16 f: lsl#2 */
    mov     x2, x24, lsl #2
    bl      rdall
    add     x1, x19, #P1
    mov     x2, x24, lsl #2
    bl      rdall
    add     x1, x19, #P2
    mov     x2, x24, lsl #2
    bl      rdall
    /* tp_mha_fwd(Q P0, K P1, V P2, P P3, out P4, B=1, T=N field, H=2, x8=hd=8, s0=scale) */
    adrp    x0, pool
    add     x0, x0, :lo12:pool
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    add     x1, x1, #P1
    adrp    x2, pool
    add     x2, x2, :lo12:pool
    add     x2, x2, #P2
    adrp    x3, pool
    add     x3, x3, :lo12:pool
    add     x3, x3, #P3
    adrp    x4, pool
    add     x4, x4, :lo12:pool
    add     x4, x4, #P4
    mov     x5, #1
    mov     x6, x22                     /* T */
    mov     x7, #2                      /* H */
    mov     x8, #8                      /* hd */
    fmov    s0, w21                     /* scale — from the pre-overwrite save */
    bl      tp_mha_fwd
    /* dump out (T*16 f) then probs (2*T*T f) */
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    add     x1, x1, #P4
    mov     x2, x24, lsl #2
    bl      wrall
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    add     x1, x1, #P3
    mul     x2, x22, x22
    lsl     x2, x2, #3                  /* 2*T*T floats *4 */
    bl      wrall
    b       .Lexit

/* mode 5 adamw: hdr mode | lr f32@4 | wd f32@8 | bc1 f32@12 | bc2 f32@16 |
   N=n | D=0. in p=P0,g=P1,m=P2,v=P3 (n each). dump p,m,v. */
.Ladamw:
    ldr     w24, [x19, #16]             /* wd  */
    ldr     w25, [x19, #24]             /* bc1 */
    ldr     w26, [x19, #28]             /* bc2 */
    mov     x1, x19
    mov     x2, x22, lsl #2
    bl      rdall
    add     x1, x19, #P1
    mov     x2, x22, lsl #2
    bl      rdall
    add     x1, x19, #P2
    mov     x2, x22, lsl #2
    bl      rdall
    add     x1, x19, #P3
    mov     x2, x22, lsl #2
    bl      rdall
    adrp    x0, pool
    add     x0, x0, :lo12:pool          /* p */
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    add     x1, x1, #P1                 /* g */
    adrp    x2, pool
    add     x2, x2, :lo12:pool
    add     x2, x2, #P2                 /* m */
    adrp    x3, pool
    add     x3, x3, :lo12:pool
    add     x3, x3, #P3                 /* v */
    mov     x4, x22                     /* n */
    fmov    s0, w21                     /* lr */
    fmov    s1, w24
    fmov    s2, w25
    fmov    s3, w26
    bl      tp_adamw_range
    mov     x1, x19
    mov     x2, x22, lsl #2
    bl      wrall
    add     x1, x19, #P2
    mov     x2, x22, lsl #2
    bl      wrall
    add     x1, x19, #P3
    mov     x2, x22, lsl #2
    bl      wrall
    b       .Lexit

.Lsm7:
    /* mode 7: softmax standalone: N=n floats at P0 -> in place, dump. */
    mov     x1, x19
    mov     x2, x22, lsl #2
    bl      rdall
    adrp    x0, pool
    add     x0, x0, :lo12:pool
    mov     x1, x22
    bl      softmax_avx2
    mov     x1, x19
    mov     x2, x22, lsl #2
    bl      wrall
    b       .Lexit

/* mode 6 vec_scale: hdr mode | scale@4 | N=n | D=1. in x=P0. dump. */
.Lvscale:
    mov     x1, x19
    mov     x2, x24, lsl #2
    bl      rdall
    mov     x0, x19
    mov     x1, x22
    fmov    s0, w21
    bl      tp_vec_scale
    mov     x1, x19
    mov     x2, x24, lsl #2
    bl      wrall
    b       .Lexit
.Lrope:
    /* mode 0: hdr mode|flags(is_bwd)|BT(n64 = B*T with B=1)|hd ; T = D field.
       in: x[BT*H? H=2 heads] cos[T*hd/2] sin[T*hd/2].
       layout: P0=x(BT*D), P1=cos, P2=sin; then rope fwd; dump; rope bwd; dump. */
    mov     x1, x19
    mov     x2, x24, lsl #3             /* x = BT*H*hd floats = N*D*2 */
    bl      rdall
    add     x1, x19, #P1
    mov     x2, x24, lsl #1             /* cos: BT*hd/2 floats = x24 lsl 1 B */
    bl      rdall
    add     x1, x19, #P2
    mov     x2, x24, lsl #1
    bl      rdall
    /* fwd: tp_rope_batch(x P0, cos P1, sin P2, B=1, T, H=2, hd, 0) */
    adrp    x0, pool
    add     x0, x0, :lo12:pool
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    add     x1, x1, #P1
    mov     x2, x0
    add     x2, x2, #P2
    mov     x3, #1
    mov     x4, x22                     /* T = N field (B = 1) */
    mov     x5, #2                      /* H fixed at 2 for the harness */
    mov     x6, x23                     /* hd = D field */
    mov     x7, xzr
    bl      tp_rope_batch
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    mov     x2, x24, lsl #3
    bl      wrall
    /* bwd undo: tp_rope_batch(P0, P1, P2, 1, T, 2, hd, 1) */
    adrp    x0, pool
    add     x0, x0, :lo12:pool
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    add     x1, x1, #P1
    mov     x2, x0
    add     x2, x2, #P2
    mov     x3, #1
    mov     x4, x22
    mov     x5, #2
    mov     x6, x23
    mov     x7, #1
    bl      tp_rope_batch
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    mov     x2, x24, lsl #3
    bl      wrall
    b       .Lexit
.Lswiglu:
    /* mode 1: hdr mode|flags(0 fwd /1 bwd)|n(N)|0(D); in gate(P0), up(P1)
       fwd out act(P2); bwd adds d_act, gate again? driver layout:
       fwd: gate, up -> act ; bwd: d_gate=P5, d_up=P4 reuse slots below */
    mov     x1, x19
    mov     x2, x24, lsl #2             /* N floats (driver packs n as N*D = n*1) */
    bl      rdall                       /* gate */
    add     x1, x19, #P1
    mov     x2, x24, lsl #2
    bl      rdall                       /* up */
    adrp    x0, pool
    add     x0, x0, :lo12:pool
    add     x0, x0, #P2                 /* act out */
    mov     x1, x19                     /* gate */
    adrp    x2, pool
    add     x2, x2, :lo12:pool
    add     x2, x2, #P1                 /* up */
    mov     x3, x24                     /* n floats */
    bl      tp_swiglu_fwd
    mov     x1, x19
    add     x1, x1, #P2
    mov     x2, x24, lsl #2
    bl      wrall
    b       .Lexit
.Lfwd:
    /* fwd inputs */
    mov     x1, x19
    mov     x2, x24, lsl #2
    bl      rdall
    add     x1, x19, #P1
    mov     x2, x23, lsl #2
    bl      rdall
    /* tp_rmsnorm_fwd(out x0=P2, ir x1=P3, x x2=P0, w x3=P1, N x4, D x5, s0) */
    adrp    x0, pool
    add     x0, x0, :lo12:pool
    add     x0, x0, #P2
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    add     x1, x1, #P3
    adrp    x2, pool
    add     x2, x2, :lo12:pool
    adrp    x3, pool
    add     x3, x3, :lo12:pool
    add     x3, x3, #P1
    mov     x4, x22
    mov     x5, x23
    fmov    s0, w21                     /* eps */
    bl      tp_rmsnorm_fwd
    /* dump out then ir */
    adrp    x0, pool
    add     x0, x0, :lo12:pool
    add     x1, x0, #P2
    mov     x2, x24, lsl #2
    bl      wrall
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    add     x1, x1, #P3
    mov     x2, x22, lsl #2
    bl      wrall
    b       .Lexit
.Lbwd_in:
    mov     x1, x19
    mov     x2, x24, lsl #2
    bl      rdall                       /* dy */
    add     x1, x19, #P1
    mov     x2, x24, lsl #2
    bl      rdall                       /* x */
    add     x1, x19, #P2
    mov     x2, x23, lsl #2
    bl      rdall                       /* w */
    add     x1, x19, #P3
    mov     x2, x22, lsl #2
    bl      rdall                       /* inv_rms */
    add     x1, x19, #P4
    mov     x2, x23, lsl #2
    bl      rdall                       /* dw0 */
    /* tp_rmsnorm_bwd(dx=P5, dw=P4, dy=P0, x=P1, ir=P3, w=P2, N, D) */
    mov     x0, x19
    add     x0, x0, #P5
    mov     x1, x19
    add     x1, x1, #P4
    mov     x2, x19
    mov     x3, x19
    add     x3, x3, #P1
    mov     x4, x19
    add     x4, x4, #P3
    mov     x5, x19
    add     x5, x5, #P2
    mov     x6, x22
    mov     x7, x23
    bl      tp_rmsnorm_bwd
    mov     x1, x19
    add     x1, x1, #P5
    mov     x2, x24, lsl #2
    bl      wrall
    mov     x1, x19
    add     x1, x1, #P4
    mov     x2, x23, lsl #2
    bl      wrall
.Lexit:
    mov     x0, xzr
    mov     x8, #94
    svc     #0

rdall:                                  /* x1=buf x2=len */
    cbz     x2, 2f
1:  mov     x0, xzr
    mov     x8, #63
    svc     #0
    cmp     x0, #0
    b.le    1b
    add     x1, x1, x0
    subs    x2, x2, x0
    b.ne    1b
2:  ret
wrall:                                  /* x1=buf x2=len */
    cbz     x2, 2f
1:  mov     x0, #1
    mov     x8, #64
    svc     #0
    add     x1, x1, x0
    subs    x2, x2, x0
    b.ne    1b
2:  ret

    .bss
    .align 6
pool:   .space 1048576

    .text

/* mode 8 mha_bwd: N=T, D=H*hd(16); scale@4. in Q P0, K P1, V P2, d_out P3.
   run fwd (P P4, out P5), then bwd(dq P6? — layout below); dump dq,dk,dv. */
.Lmhabwd:
    mov     x1, x19
    mov     x2, x24, lsl #2
    bl      rdall                       /* Q */
    add     x1, x19, #P1
    mov     x2, x24, lsl #2
    bl      rdall                       /* K */
    add     x1, x19, #P2
    mov     x2, x24, lsl #2
    bl      rdall                       /* V */
    add     x1, x19, #P3
    mov     x2, x24, lsl #2
    bl      rdall                       /* d_out */
    /* fwd: Q P0 K P1 V P2 -> P=P4, out=P5 */
    mov     x0, x19
    add     x1, x19, #P1
    add     x2, x19, #P2
.Lmha_b_cont:
    adrp    x3, pool
    add     x3, x3, :lo12:pool
    add     x3, x3, #P4                 /* P scratch */
    adrp    x4, pool
    add     x4, x4, :lo12:pool
    add     x4, x4, #P5                 /* out scratch */
    mov     x5, #1
    mov     x6, x22
    mov     x7, #2
    mov     x8, #8
    fmov    s0, w21
    bl      tp_mha_fwd
    /* bwd: do P3, Q P0, K P1, V P2, P P4 -> dQ P6, dK P7, dV P8 */
    adrp    x0, pool
    add     x0, x0, :lo12:pool
    add     x0, x0, #P3
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    adrp    x2, pool
    add     x2, x2, :lo12:pool
    add     x2, x2, #P1
    adrp    x3, pool
    add     x3, x3, :lo12:pool
    add     x3, x3, #P2
    adrp    x4, pool
    add     x4, x4, :lo12:pool
    add     x4, x4, #P4
    adrp    x5, pool
    add     x5, x5, :lo12:pool
    add     x5, x5, #P6
    adrp    x6, pool
    add     x6, x6, :lo12:pool
    add     x6, x6, #P7
    adrp    x7, pool
    add     x7, x7, :lo12:pool
    add     x7, x7, #P8
    mov     x8, #1
    mov     x9, x22                     /* T */
    mov     x10, #2                     /* H */
    mov     x11, #8                     /* hd */
    fmov    s0, w21
    bl      tp_mha_bwd
    mov     x1, x19
    add     x1, x1, #P6
    mov     x2, x24, lsl #2
    bl      wrall
    mov     x1, x19
    add     x1, x1, #P7
    mov     x2, x24, lsl #2
    bl      wrall
    mov     x1, x19
    add     x1, x1, #P8
    mov     x2, x24, lsl #2
    bl      wrall
    b       .Lexit

/* mode 9 grad_norm: N=n, x@P0; dump s0 (4B). */
.Lgnorm:
    mov     x1, x19
    mov     x2, x24, lsl #2
    bl      rdall
    mov     x0, x19
    mov     x1, x22
    bl      tp_grad_norm
    adrp    x1, s_dump
    add     x1, x1, :lo12:s_dump
    str     s0, [x1]
    mov     x2, #4
    bl      wrall
    b       .Lexit

/* mode 10 init_normal: seed@4(u32), N=n, std@16; dump dst (n floats). */
.Lnorm4:
    adrp    x0, pool
    add     x0, x0, :lo12:pool
    mov     x1, x22
    ldr     w9, [x19, #16]
    fmov    s0, w9
    adrp    x2, seed8
    add     x2, x2, :lo12:seed8
    ldr     w8, [x19, #4]
    str     x8, [x2]
    bl      init_normal_f32             /* x2 arg dies inside — fine here:
                                           the callee only re-reads x2 */
    mov     x1, x19
    mov     x2, x22, lsl #2
    bl      wrall
    b       .Lexit

/* mode 11 compute_lr: step@4, total@8(u64? — 4 low), warmup@12, max@16; dump 4B */
.Llr:
    ldr     w0, [x19, #4]                     /* step (u32) */
    ldr     x1, [x19, #8]                     /* total */
    ldr     w2, [x19, #16]                    /* warmup */
    ldr     w9, [x19, #20]
    fmov    s0, w9
    bl      compute_lr
    adrp    x1, s_dump
    add     x1, x1, :lo12:s_dump
    str     s0, [x1]
    mov     x2, #4
    bl      wrall
    b       .Lexit

/* mode 12 rng: seed lo@4 hi@8; dump 4 u64 = 32B */
.Lrng:
    adrp    x20, seed8
    add     x20, x20, :lo12:seed8      /* rng_next eats x0-x3 — hold state
                                         pointer in a callee-saved reg */
    ldr     x8, [x19, #4]
    str     x8, [x20]
    adrp    x19, rng_out
    add     x19, x19, :lo12:rng_out   /* output cursor across the calls —
                                         x1 dies inside rng_next */
    mov     x4, #4
1:  mov     x0, x20
    bl      rng_next_u64
    str     x0, [x19], #8
    subs    x4, x4, #1
    b.ne    1b
    mov     x1, x19
    sub     x1, x1, #32
    mov     x2, #32
    bl      wrall
    b       .Lexit

    .bss
    .align 6
seed8:   .space 8
s_dump:  .space 8
rng_out: .space 32
    .set P4x, 0

    .text

/* mode 13 cross-entropy: N rows @ P0 (logits, N*V f32), targets (u32) @ P1;
   losses @ P2; dump losses + in-place dlogits(P0) + mean(f32). */
.Lce:
    and     x26, x21, #1                /* write_dlogits = flags bit0 — grab
                                           BEFORE x21 is reused for V; keep it
                                           in a callee reg across rdall/marsh */
    ldr     x21, [x19, #16]             /* V = D field */
    mov     x1, x19
    mov     x2, x24, lsl #2
    bl      rdall                       /* logits (N*V) */
    add     x1, x19, #P1
    mov     x2, x22, lsl #2
    bl      rdall                       /* targets u32 */
    adrp    x0, pool
    add     x0, x0, :lo12:pool
    adrp    x1, pool
    add     x1, x1, :lo12:pool
    add     x1, x1, #P2                 /* losses out */
    adrp    x2, pool
    add     x2, x2, :lo12:pool
    add     x2, x2, #P1                 /* targets */
    mov     x3, x22                     /* N */
    mov     x4, x21                     /* V */
    mov     x5, x26                     /* write_dlogits (saved below) */
    bl      tp_cross_entropy_fwd_bwd
.Lce_go:
    adrp    x1, s_dump
    add     x1, x1, :lo12:s_dump
    str     s0, [x1]
    mov     x1, x19
    add     x1, x1, #P2
    mov     x2, x22, lsl #2
    bl      wrall                       /* losses */
    mov     x1, x19
    mov     x2, x24, lsl #2
    bl      wrall                       /* dlogits in place */
    adrp    x1, s_dump
    add     x1, x1, :lo12:s_dump
    mov     x2, #4
    bl      wrall                       /* mean */
    b       .Lexit
