/*
 * threads.S — arm64 port of shared/threads.asm (FAST_Q8 path only)
 *
 * clone arm64 (legacy): x0=flags x1=stack x2=ptid x3=tls x4=ctid, x8=220.
 * Returns twice — child resumes at the instruction after svc with x0=0,
 * sp=stack, other GPs from the parent snapshot (we pass tid in x6).
 * A72: no LSE -> ll/sc (ldxr/stlxr). pause->yield, lfence->dmb ishld.
 * Worker polls tp_gen with plain loads + dmb ish on observe (acquire);
 * job publish uses ldaxr/stlxr xadd (release). Done-slots: stlr / ldar.
 */
    .include "constants.inc"

    .equ SPIN_LIMIT_FAST,     200       /* worker yields before park (svc-per-poll: keep small) */
    .equ SPIN_LIMIT_CONTEND,  64
    .equ WAIT_SPIN_FAST,      200       /* main yields before backoff re-kick */
    .equ WAIT_SPIN_CONTEND,   32
    .equ WAIT_SPIN_RETRY,     8
    .equ CONTEND_LATCH_YIELDS,8
    .equ DEFAULT_MAX_THREADS, 32
    .equ SYS_clock_nanosleep, 115

    .extern sys_mmap_anon, sys_detect_cpus
    .extern matmul_q8_0_range, quantize_x_q8_0, gqa_attn_range

    .text

/* =====================================================================
 * uint64 tp_init(uint64 n_threads x0)   [0 = auto]
 * ===================================================================== */
    .globl tp_init
tp_init:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x29, [sp, #32]
    stp     x26, x30, [sp, #48]
    mov     x19, x0                       /* requested */
    bl      sys_detect_cpus
    mov     x20, x0                       /* avail cpus */

    mov     x21, x19
    cbnz    x19, .ti_clamp
    /* auto: min(32, max(1, cpus-1)) */
    subs    x21, x20, #1
    cmp     x21, #1
    b.ge    .ti_acap
    mov     x21, #1
.ti_acap:
    cmp     x21, #DEFAULT_MAX_THREADS
    b.le    .ti_store
    mov     x21, #DEFAULT_MAX_THREADS
    b       .ti_store
.ti_clamp:
    cmp     x21, #1
    b.ge    .ti_c2
    mov     x21, #1
.ti_c2:
    cmp     x21, #MAX_THREADS
    b.le    .ti_store
    mov     x21, #MAX_THREADS
.ti_store:
    adrp    x0, tp_n_threads
    add     x0, x0, :lo12:tp_n_threads
    str     x21, [x0]
    adrp    x0, tp_gen
    add     x0, x0, :lo12:tp_gen
    stp     wzr, wzr, [x0]              /* gen, stop */
    stp     wzr, wzr, [x0, #8]          /* wspin, wait_spin */
    str     wzr, [x0, #16]              /* yields */
    adrp    x0, tp_waiters
    add     x0, x0, :lo12:tp_waiters
    str     wzr, [x0]
    adrp    x0, tp_done
    add     x0, x0, :lo12:tp_done
    str     wzr, [x0]
    adrp    x1, tp_done_arr
    add     x1, x1, :lo12:tp_done_arr
    add     x9, x1, #4096
.ti_clrd:
    stp     wzr, wzr, [x1]
    add     x1, x1, #16
    cmp     x1, x9
    b.lt    .ti_clrd
    mov     x26, #1
.ti_spawn:
    cmp     x26, x21
    b.hs    .ti_spinmode
    mov     x0, #WORKER_STACK_SIZE
    bl      sys_mmap_anon
    cmp     x0, #0
    b.lt    .ti_spawnfail
    mov     x5, x0                      /* stack base = unique per-worker tls */
    add     x1, x0, #WORKER_STACK_SIZE    /* child sp = top of mapping */
    ldr     x0, =CLONE_THREAD_FLAGS
    add     x2, x5, #8                  /* ptidptr: qemu-user EINVALs CLONE_THREAD
                                           clone without a tid slot */
    add     x4, x5, #12                 /* ctidptr */
    mov     x3, x5                      /* x3=tls (arm64 clone arg order): unique
                                           stack base; qemu-user requires
                                           CLONE_SETTLS w/ CLONE_THREAD.
                                           TPIDR_EL0 never read. */
    mov     x6, x26                       /* (best-effort; x6 is caller-saved) */
    sub     x7, x1, #16
    str     x26, [x7]                     /* tid slot ON THE CHILD'S STACK */
    mov     x8, #SYS_clone
    svc     #0
    /* legacy clone = returns twice (like x86): the child resumes at the PC
       right after svc with x0=0, sp=stack arg, all other GPs from the
       parent's snapshot (x6=tid).  Ordering: <0 error, ==0 child, >0 parent. */
    cmp     x0, #0
    b.lt    .ti_spawnfail
    cbz     x0, .ti_child
    add     x26, x26, #1
    b       .ti_spawn
.ti_child:
    b       .worker_entry
.ti_spawnfail:
    adrp    x0, tp_n_threads
    add     x0, x0, :lo12:tp_n_threads
    str     x26, [x0]
    cmp     x26, #1
    b.ge    .ti_spinmode
    mov     x26, #1
    adrp    x0, tp_n_threads
    add     x0, x0, :lo12:tp_n_threads
    str     x26, [x0]
.ti_spinmode:
    adrp    x0, tp_n_threads
    add     x0, x0, :lo12:tp_n_threads
    ldr     x2, [x0]
    adrp    x0, tp_worker_spin
    add     x0, x0, :lo12:tp_worker_spin
    adrp    x3, tp_wait_spin
    add     x3, x3, :lo12:tp_wait_spin
    cmp     x2, x20
    b.lo    .ti_fast
    mov     w4, #4
    mov     w5, #16
    b       .ti_setspin
.ti_fast:
    mov     w4, #8
    mov     w5, #32
.ti_setspin:
    str     w4, [x0]
    str     w5, [x3]
    adrp    x0, tp_n_threads
    add     x0, x0, :lo12:tp_n_threads
    ldr     x0, [x0]
    ldp     x21, x22, [sp, #16]
    ldp     x23, x29, [sp, #32]
    ldp     x26, x30, [sp, #48]
    ldp     x19, x20, [sp], #80
    ret

/* =====================================================================
 * worker entry: x6=tid, sp=own stack top
 * ===================================================================== */
.worker_entry:
    sub     sp, sp, #64
    stp     x29, x30, [sp]
    mov     x29, sp
    ldr     x19, [sp, #48]                /* tid (written by tp_init) */
    mov     w20, wzr                      /* my_gen */
    adrp    x21, tp_gen
    add     x21, x21, :lo12:tp_gen
    adrp    x22, tp_worker_spin
    add     x22, x22, :lo12:tp_worker_spin
    adrp    x23, tp_done
    add     x23, x23, :lo12:tp_done
    adrp    x24, tp_stop
    add     x24, x24, :lo12:tp_stop
    adrp    x25, tp_done_arr
    add     x25, x25, :lo12:tp_done_arr
.ww:
    ldr     w1, [x22]                   /* spin budget (yields) */
.wspin:
    ldr     w2, [x21]                   /* yield svc below = fresh every round;
                                           no LL/SC: TCG serialises + livelocks */
    cmp     w2, w20
    b.ne    .wgot
    mov     x8, #SYS_sched_yield
    svc     #0
    subs    w1, w1, #1
    b.ne    .wspin
.wp2:
    /* park on GEN: kick WAKEs this queue with the bump already visible;
       kernel val re-check vs w20 (our last RMW-fresh read) = wake-loss proof */
    mov     x0, x21
    mov     x1, #FUTEX_WAIT_PRIVATE
    mov     w2, w20
    mov     x3, xzr
    mov     x4, xzr
    mov     x8, #SYS_futex
    svc     #0
    b       .ww
.wgot:
    dmb     ish
    ldr     w3, [x24]
    cbnz    w3, .wexit
    mov     w20, w2
    adrp    x4, tp_M
    add     x4, x4, :lo12:tp_M
    ldr     x4, [x4]                      /* M (0 = attention job: heads in x22? see below) */
    adrp    x5, tp_n_threads
    add     x5, x5, :lo12:tp_n_threads
    ldr     x5, [x5]                      /* N (plain: only written once pre-spawn) */
    cbz     x4, .wdone
    sub     x6, x5, #1
    mul     x7, x4, x19
    add     x7, x7, x6
    udiv    x14, x7, x5                   /* r0 */
    add     x7, x19, #1
    cmp     x7, x5
    b.eq    .wlast
    mul     x7, x4, x7
    add     x7, x7, x6
    udiv    x15, x7, x5                   /* r1 */
    b       .wrun
.wlast:
    mov     x15, x4
.wrun:
    cmp     x15, x14
    b.le    .wdone
    adrp    x0, tp_W
    add     x0, x0, :lo12:tp_W
    ldp     x0, x1, [x0]                  /* W/base, x/pos */
    adrp    x2, tp_out
    add     x2, x2, :lo12:tp_out
    ldr     x2, [x2]                      /* out|packed */
    adrp    x9, tp_K
    add     x9, x9, :lo12:tp_K
    ldr     x3, [x9]                      /* K; 0=attn */
    cbz     x3, .wattn
    mov     x4, x14
    mov     x5, x15
    bl      matmul_q8_0_range
    b       .wdone
.wattn:
    mov     x3, x14
    mov     x4, x15
    bl      gqa_attn_range
.wdone:
    lsl     x9, x19, #6
    add     x9, x25, x9
.wpost:
    dmb     ish                        /* release: job results (out buffer, q8_xs)
                                           visible before the done slot */
    str     w20, [x9]                   /* single writer per slot; plain store */
    dmb     ish
    mov     x0, x23                       /* WAKE(tp_done): main may be parked */
    mov     x1, #FUTEX_WAKE_PRIVATE       /* there (kick reset it to 0 first */
    mov     w2, #FUTEX_WAKE_ALL           /* jobs); post->wake order gives a
    mov     x3, xzr                       /* fresh slot on main's re-scan */
    mov     x4, xzr
    mov     x8, #SYS_futex
    svc     #0
    b       .ww
.wexit:
    mov     x0, xzr
    mov     x8, #SYS_exit
    svc     #0

/* =====================================================================
 * void tp_shutdown(void)
 * ===================================================================== */
    .globl tp_shutdown
tp_shutdown:
    adrp    x0, tp_gen
    add     x0, x0, :lo12:tp_gen
    adrp    x1, tp_stop
    add     x1, x1, :lo12:tp_stop
    mov     w2, #1
    str     w2, [x1]
.ts_bump:
    ldaxr   w2, [x0]
    add     w2, w2, #1
    stlxr   w3, w2, [x0]
    cbnz    w3, .ts_bump
    dmb     ish
    mov     x1, #FUTEX_WAKE_PRIVATE
    mov     w2, #FUTEX_WAKE_ALL
    mov     x3, xzr
    mov     x4, xzr
    mov     x8, #SYS_futex
    svc     #0
    ret

/* =====================================================================
 * .tp_kick — gen++ release + WAKE; returns new gen in w0
 * ===================================================================== */
.tp_kick:
    stp     x19, x20, [sp, #-32]!
    stp     x29, x30, [sp, #16]
    adrp    x19, tp_gen
    add     x19, x19, :lo12:tp_gen
.tk_bump:
    ldr     w1, [x19]                   /* single writer (main); no LL/SC:
                                           TCG serialises those and livelocks */
    add     w2, w1, #1
    dmb     ish                        /* release: params + q8_xq visible before
                                           the gen bump that wakes workers */
    str     w2, [x19]
    mov     w20, w2
    dmb     ish
    adrp    x0, tp_done
    add     x0, x0, :lo12:tp_done
    str     wzr, [x0]                   /* clear done barrier */
    dmb     ish
    mov     x0, x19                     /* WAKE(tp_gen): workers park here;
                                           bump happened first => their recheck
                                           sees the job on any exit path */
    mov     x1, #FUTEX_WAKE_PRIVATE
    mov     w2, #FUTEX_WAKE_ALL
    mov     x3, xzr
    mov     x4, xzr
    mov     x8, #SYS_futex
    svc     #0
    mov     w0, w20
    ldp     x29, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

/* =====================================================================
 * .tp_wait — x0 = expected gen; wait for slot==gen, tid 1..N-1
 * ===================================================================== */
.tp_wait:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x29, [sp, #48]
    str     x30, [sp, #64]
    adrp    x19, tp_done_arr
    add     x19, x19, :lo12:tp_done_arr
    mov     x20, x0
    mov     x21, #1
    adrp    x22, tp_n_threads
    add     x22, x22, :lo12:tp_n_threads
    ldr     x22, [x22]                    /* N (written once, pre-spawn) */
    adrp    x24, tp_wait_spin
    add     x24, x24, :lo12:tp_wait_spin
.twv_init:
    adrp    x23, tp_done
    add     x23, x23, :lo12:tp_done
.twv_tid:
    cmp     x21, x22
    b.hs    .twv_done
    lsl     x25, x21, #6
    add     x25, x19, x25
    ldr     w9, [x24]                   /* RMW-scan budget (ticks) */
.twv_spin:
    ldr     w11, [x25]                  /* futex recheck below = ground truth */
    cmp     w11, w20
    b.eq    .twv_next
    subs    w9, w9, #1
    b.ne    .twv_spin
    /* budget out: timed poll-WAIT on THIS slot (500us): a stale-val entry
       returns EAGAIN instantly (kernel re-read); a fresh match sleeps ≤500us.
       Wake delivery is irrelevant — we poll; only ONE thread does this, so
       syscall overhead stays negligible. */
    adrp    x3, .LpkT
    add     x3, x3, :lo12:.LpkT
    add     x3, x3, #48
    mov     x0, x25
    mov     x1, #FUTEX_WAIT_PRIVATE
    mov     w2, w11
    mov     x4, xzr
    mov     x8, #SYS_futex
    svc     #0
    b       .twv_init
.twv_next:
    add     x21, x21, #1
    b       .twv_init
.twv_done:

    dmb     ishld
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x25, x29, [sp, #48]
    ldr     x30, [sp, #64]
    ldp     x19, x20, [sp], #80
    ret

/* =====================================================================
 * .tp_core — dispatch job already stored in tp_*; x19..x23 = W,x,out,M,K
 * frame: 80B caller (tp_matmul/tp_gqa_attn), [sp,#56] = gen scratch
 * ===================================================================== */
.tp_core:
    adrp    x9, tp_n_threads
    add     x9, x9, :lo12:tp_n_threads
    ldr     x9, [x9]
    cmp     x9, #1
    b.le    .tc_single
    str     x30, [sp, #64]
    bl      .tp_kick
    str     w0, [sp, #56]
    adrp    x9, tp_n_threads
    add     x9, x9, :lo12:tp_n_threads
    ldr     x9, [x9]
    add     x0, x22, x9
    sub     x0, x0, #1
    udiv    x0, x0, x9                    /* main rows/h = ceil(M/N) */
    cbz     x0, .tc_wait
    cbz     x23, .tc_attn
    mov     x10, x0
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x23
    mov     x4, xzr
    mov     x5, x10
    bl      matmul_q8_0_range
    b       .tc_wait
.tc_attn:
    adrp    x9, tp_n_threads
    add     x9, x9, :lo12:tp_n_threads
    ldr     x9, [x9]
    add     x4, x22, x9
    sub     x4, x4, #1
    udiv    x4, x4, x9
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, xzr
    bl      gqa_attn_range
.tc_wait:
    ldr     w0, [sp, #56]
    bl      .tp_wait
    ldr     x30, [sp, #64]
    ret
.tc_single:
    cbz     x23, .tc_s_attn
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x23
    mov     x4, xzr
    mov     x5, x22
    b       matmul_q8_0_range
.tc_s_attn:
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, xzr
    mov     x4, x22
    b       gqa_attn_range

/* =====================================================================
 * void tp_matmul_q8_0(W x0, x x1, out x2, M x3, K x4)
 * ===================================================================== */
    .globl tp_matmul_q8_0
tp_matmul_q8_0:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x29, [sp, #32]
    stp     x30, xzr, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x0, x20
    mov     x1, x23
    bl      quantize_x_q8_0
    adrp    x9, tp_W
    add     x9, x9, :lo12:tp_W
    stp     x19, x20, [x9]
    adrp    x9, tp_out
    add     x9, x9, :lo12:tp_out
    stp     x21, x22, [x9]
    adrp    x9, tp_K
    add     x9, x9, :lo12:tp_K
    str     x23, [x9]
    bl      .tp_core
    ldp     x23, x29, [sp, #32]
    ldr     x30, [sp, #48]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

/* =====================================================================
 * void tp_gqa_attn(base x0, pos x1, packed x2, n_heads x3)
 * ===================================================================== */
    .globl tp_gqa_attn
tp_gqa_attn:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x29, [sp, #32]
    stp     x30, xzr, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, xzr
    adrp    x9, tp_W
    add     x9, x9, :lo12:tp_W
    stp     x19, x20, [x9]
    adrp    x9, tp_out
    add     x9, x9, :lo12:tp_out
    stp     x21, x22, [x9]
    adrp    x9, tp_K
    add     x9, x9, :lo12:tp_K
    str     x23, [x9]
    bl      .tp_core
    ldp     x23, x29, [sp, #32]
    ldr     x30, [sp, #48]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret
    .section .bss
    .align 6
tp_gen:         .space 4
tp_stop:        .space 4
tp_worker_spin: .space 4
tp_wait_spin:   .space 4
tp_yields:      .space 4
    .align 3
tp_n_threads:   .space 8
tp_W:           .space 8
tp_x:           .space 8
tp_out:         .space 8
tp_M:           .space 8
tp_K:           .space 8
    .align 6
tp_waiters:     .space 4
    .space 60
    .align 6
tp_done:        .space 4
    .space 60
    .align 6
tp_done_arr:    .space 4096
    .data
    .align 4
.LpkT:  .quad 0, 100000
        .quad 0, 1000000
        .quad 0, 10000000
        .quad 0, 500000
    .text
