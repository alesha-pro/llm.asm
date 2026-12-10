/*
 * pool.S — real clone/futex worker pool for the Phase-3 trainer (v2).
 *
 * Generic API identical to the x86 sgemm.asm pool (and to the v1
 * pass-through this file retires):
 *   uint64 tp_init(uint64 want x0)   0 = auto (affinity cpus, cap 8);
 *                                    returns live thread count
 *   void   tp_shutdown(void)
 *   uint64 tp_get_threads(void)      1 before tp_init
 *   void   tp_run(fn x0, arg x1)     fn(tid, n, arg) on every member;
 *                                    the caller is tid 0 and joins.
 * Lazy: tp_run self-initialises if nobody called tp_init (the test
 * harnesses don't).  Kernel tiles are disjoint, so results stay
 * bit-exact across thread counts.
 *
 * Proven facts reused from shared/arm64/threads.S (Phase 1):
 *   - legacy arm64 clone x0=flags x1=stack x2=ptid x3=tls x4=ctid,
 *     x8=220; child wakes after the svc with x0=0, sp=stack top, GPs
 *     from the parent snapshot (tid also at [sp_top-16]);
 *   - CLONE_THREAD_FLAGS carries FILES|SYSVSEM|SETTLS (qemu-user);
 *   - A72: exclusive pair ldaxr/stlxr, no LSE; publish = plain store +
 *     dmb ish (single gen writer); park = futex_wait(val) so the kernel
 *     recheck is the lost-wake proof.
 * One cumulative done pair: gen rounds r=1.., done target = r*(n-1);
 * done is never reset, stale wakes are harmless, shutdown joins.
 */
    .include "constants.inc"

    .equ POOL_MAX,    8
    .equ WSTACK,      0x10000
    .equ SPIN_YIELDS, 400
    .equ PG_GEN,      0
    .equ PG_DONE,     4
    .equ PG_STOP,     8
    .equ PG_N,        16
    .equ PG_FN,       24
    .equ PG_ARG,      32
    .equ PG_SZ,       40

    .text

    .globl tp_init
tp_init:
    stp     x19, x20, [sp, #-64]!       /* frame first: guard must not eat x30/x0 */
    mov     x19, x0                     /* want */
    adrp    x8, tp_pool
    add     x8, x8, :lo12:tp_pool
    ldr     x20, [x8, #PG_N]
    cbnz    x20, .tpi_done0             /* live pool: keep PG_N */
    ldr     w1, [x8, #PG_STOP]          /* w1 not w0: x0 carries `want` —
                                           .tpi_body reads it after the ldp */
    cbnz    w1, .tpi_done1              /* shut down: stay single-threaded */
    cbnz    x19, .tpi_go0               /* arena gone but not stopped: re-spawn */
.tpi_go0:
    ldp     x19, x20, [sp], #64
    b       .tpi_body                   /* fall into full init (frame re-pushed there) */
.tpi_done0:
    mov     x0, x20
    ldp     x19, x20, [sp], #64
    ret
.tpi_done1:
    mov     x0, #1
    ldp     x19, x20, [sp], #64
    ret
.tpi_body:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #48]         /* bl clobbers x30 (mmap): keep the
                                           real return address in frame */
    mov     x19, x0                     /* want */
    bl      sys_detect_cpus
    mov     x20, x0                     /* avail */
    adrp    x21, tp_pool
    add     x21, x21, :lo12:tp_pool
    mov     x22, x20                    /* auto default: all cpus */
    cbz     x19, .tpi_sz
    mov     x22, x19                    /* want path */
    cmp     x22, #1
    b.ge    .tpi_s1
    mov     x22, #1
.tpi_s1:
    cmp     x22, x20
    b.le    .tpi_s2
    mov     x22, x20
.tpi_s2:
.tpi_sz:
    cmp     x22, #POOL_MAX
    b.le    .tpi_set
    mov     x22, #POOL_MAX
.tpi_set:
    str     wzr, [x21, #PG_GEN]
    str     wzr, [x21, #PG_DONE]
    str     wzr, [x21, #PG_STOP]
    str     x22, [x21, #PG_N]
    /* one contiguous arena for all worker stacks: POOL_MAX x 64 KiB,
       allocated once (per-iter mmap returned junk on the 3rd call when
       the previous slice sat flush against vvar) */
    mov     x0, #(POOL_MAX*WSTACK)
    bl      sys_mmap_anon
    cmp     x0, #4096                   /* NULL and -errno both rejected */
    b.lt    .tpi_fail
    adrp    x8, tp_sarena
    add     x8, x8, :lo12:tp_sarena
    str     x0, [x8]
    mov     x24, x0                     /* slice cursor */
    mov     x23, #1                     /* next tid */
.tpi_spawn:
    cmp     x23, x22
    b.ge    .tpi_done
    mov     x5, x24
    add     x24, x24, #WSTACK
    add     x1, x5, #WSTACK             /* child sp = slice top */
    mov     x0, #0x0F00
    movk    x0, #0xD, lsl #16
    add     x2, x5, #8                  /* ptid slot */
    mov     x3, x5                      /* tls */
    add     x4, x5, #12                 /* ctid slot */
    mov     x6, x23                     /* tid in the snapshot */
    sub     x7, x1, #16
    str     x23, [x7]                   /* tid slot under the child sp */
    mov     x8, #SYS_clone
    svc     #0
    cmp     x0, #0
    b.lt    .tpi_shrink
    cbz     x0, .tpi_child
    add     x23, x23, #1
    b       .tpi_spawn
.tpi_shrink:
    mov     x22, x23                    /* live = spawned + caller */
    str     x22, [x21, #PG_N]
    b       .tpi_done
.tpi_fail:
    mov     x22, #1
    str     x22, [x21, #PG_N]
    b       .tpi_done
.tpi_child:
    b       .tpw_entry
.tpi_done:
    mov     x0, x22
    ldp     x29, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

    .globl tp_get_threads
tp_get_threads:
    adrp    x0, tp_pool
    add     x0, x0, :lo12:tp_pool
    ldr     x0, [x0, #PG_N]
    cbz     x0, .tgt1
    ret
.tgt1:
    mov     x0, #1
    ret

    .globl tp_shutdown
tp_shutdown:
    stp     x19, x30, [sp, #-32]!
    adrp    x19, tp_pool
    add     x19, x19, :lo12:tp_pool
    ldr     x1, [x19, #PG_N]
    cmp     x1, #1
    b.le    .tps_ret
    mov     w0, #1
    str     w0, [x19, #PG_STOP]
    dmb     ish
    ldr     w0, [x19, #PG_GEN]
    add     w0, w0, #1
    str     w0, [x19, #PG_GEN]
    dmb     ish
    mov     x0, x19
    mov     x1, #FUTEX_WAKE_PRIVATE
    mov     x2, #FUTEX_WAKE_ALL
    mov     x8, #SYS_futex
    svc     #0
    ldr     x1, [x19, #PG_N]    /* reload: the wake setup clobbered x1 with
                                   the futex op — PG_N must come back */
    ldr     w4, [x19, #PG_GEN]
    sub     x6, x1, #1
    mul     x6, x4, x6              /* target lives in x6: x3 is the futex
                                       timeout arg and must stay NULL */
.tps_j:
    ldr     w4, [x19, #PG_DONE]
    cmp     x4, x6
    b.ge    .tps_fin
    mov     x0, x19
    add     x0, x0, #PG_DONE
    mov     x1, #FUTEX_WAIT_PRIVATE
    mov     w2, w4
    mov     x3, xzr
    mov     x4, xzr
    mov     x8, #SYS_futex
    svc     #0
    b       .tps_j
.tps_fin:
    mov     x0, #1
    str     x0, [x19, #PG_N]
.tps_ret:
    ldp     x19, x30, [sp], #32
    ret

    .globl tp_run
tp_run:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]         /* x23 = target */
    mov     x19, x0
    mov     x20, x1
    adrp    x21, tp_pool
    add     x21, x21, :lo12:tp_pool
    ldr     x22, [x21, #PG_N]
    cbz     x22, .tpr_lazy
.tpr_go:
    cmp     x22, #1
    b.le    .tpr_solo
    str     x19, [x21, #PG_FN]
    str     x20, [x21, #PG_ARG]
    dmb     ish
    ldr     w23, [x21, #PG_GEN]
    add     w23, w23, #1
    str     w23, [x21, #PG_GEN]
    dmb     ish
    mov     x0, x21
    mov     x1, #FUTEX_WAKE_PRIVATE
    mov     x2, #FUTEX_WAKE_ALL
    mov     x8, #SYS_futex
    svc     #0
    sub     x3, x22, #1
    mul     x23, x23, x3                /* target BEFORE blr (x23 survives) */
    mov     x0, xzr
    mov     x1, x22
    mov     x2, x20
    blr     x19
.tpr_w:
    ldr     w4, [x21, #PG_DONE]
    cmp     x4, x23
    b.ge    .Ltpr_acq
.Ltpr_acq:
    dmb     ish                        /* Capy #8: ACQUIRE -- order the worker
                                          result reads after observing PG_DONE */
    b       .tpr_ret
    mov     x0, x21
    add     x0, x0, #PG_DONE
    mov     x1, #FUTEX_WAIT_PRIVATE
    mov     w2, w4
    mov     x3, xzr
    mov     x4, xzr
    mov     x8, #SYS_futex
    svc     #0
    b       .tpr_w
.tpr_solo:
    mov     x0, xzr
    mov     x1, x22
    mov     x2, x20
    blr     x19
    b       .tpr_ret
.tpr_lazy:
    stp     x19, x20, [sp, #48]         /* stash fn/arg in the FREE slots:
                                           0/8 hold the caller's x19/x20
                                           until .tpr_ret restores them */
    mov     x0, xzr
    bl      tp_init
    ldp     x19, x20, [sp, #48]
    adrp    x21, tp_pool
    add     x21, x21, :lo12:tp_pool
    ldr     x22, [x21, #PG_N]
    b       .tpr_go
.tpr_ret:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* worker: child entered with sp = stack top, tid at [sp-16]+64 frame */
.tpw_entry:
    sub     sp, sp, #64
    stp     x29, x30, [sp]
    mov     x29, sp
    ldr     x19, [sp, #48]
    mov     x20, xzr
    adrp    x21, tp_pool
    add     x21, x21, :lo12:tp_pool
    add     x24, x21, #PG_DONE
    cmp     x19, #0
    b.ne    .tpw_ww
    mov     x19, x6
.tpw_ww:
    mov     w23, #SPIN_YIELDS
.tpw_spin:
    ldr     w2, [x21, #PG_GEN]
    cmp     w2, w20
    b.ne    .tpw_got
    mov     x8, #SYS_sched_yield
    svc     #0
    subs    w23, w23, #1
    b.ne    .tpw_spin
    mov     x0, x21
    mov     x1, #FUTEX_WAIT_PRIVATE
    mov     w2, w20
    mov     x3, xzr
    mov     x4, xzr
    mov     x8, #SYS_futex
    svc     #0
    b       .tpw_ww
.tpw_got:
    dmb     ish
    mov     w20, w2
    ldr     w3, [x21, #PG_STOP]
    cbnz    w3, .tpw_exit
    ldr     x4, [x21, #PG_FN]
    ldr     x5, [x21, #PG_ARG]
    ldr     x1, [x21, #PG_N]
    mov     x0, x19
    mov     x2, x5
    blr     x4
    ldaxr   w6, [x24]
    add     w7, w6, #1
    stlxr   w8, w7, [x24]
    cbnz    w8, .tpw_bump
    b       .tpw_after
.tpw_bump:
    ldaxr   w6, [x24]
    add     w7, w6, #1
    stlxr   w8, w7, [x24]
    cbnz    w8, .tpw_bump
.tpw_after:
    dmb     ish
    ldr     w9, [x21, #PG_GEN]
    ldr     x10, [x21, #PG_N]
    sub     x10, x10, #1
    mul     w9, w9, w10
    cmp     w7, w9
    b.lt    .tpw_ww
    mov     x0, x24
    mov     x1, #FUTEX_WAKE_PRIVATE
    mov     x2, #FUTEX_WAKE_ALL
    mov     x8, #SYS_futex
    svc     #0
    b       .tpw_ww
.tpw_exit:
    ldaxr   w6, [x24]
    add     w7, w6, #1
    stlxr   w8, w7, [x24]
    cbnz    w8, .tpw_exitb
    b       .tpw_exw
.tpw_exitb:
    ldaxr   w6, [x24]
    add     w7, w6, #1
    stlxr   w8, w7, [x24]
    cbnz    w8, .tpw_exitb
.tpw_exw:
    dmb     ish
    mov     x0, x24
    mov     x1, #FUTEX_WAKE_PRIVATE
    mov     x2, #FUTEX_WAKE_ALL
    mov     x8, #SYS_futex
    svc     #0
    mov     x0, xzr
    mov     x8, #SYS_exit
    svc     #0

    .bss
    .align 6
    .globl tp_pool
tp_pool:
    .space PG_SZ

    .bss
    .align 4
tp_sarena:
    .space 8
