/* ======================================================================
 * 06 Zero-App Ephemeral OS — arm64 SMP (zapp_smp.S).
 *
 * Lift of src/zapp_smp.asm (x86-64 NASM, 683 lines): cache-line-isolated
 * parallel-job dispatch + zero-contention spin-barrier + menu-idle sleep.
 *
 * x86 boots APs with Local-APIC INIT+SIPI into a relocatable 16->32->64
 * trampoline at PA 0x8000; arm64 replaces the whole trampoline with the
 * PSCI CPU_ON conduit already proven in 02-baremetal (HVC #0,
 * FID 0xC4000003, target = the secondary's mp_affinity = its CPU id) and
 * enters zapp_ap_c_entry directly.  The spin-barrier itself (g_job_gen
 * monotonic generation + per-CPU 64B-isolated completion slots) ports 1:1.
 *
 * x86 -> arm64 instruction map:
 *   `pause`            -> nop            (spin hint; A72 dual-issue tolerates)
 *   `sti; hlt; cli`    -> wfe            (idle; wakes on SEV/IRQ/event)
 *   broadcast Fixed IPI-> sev            (Send-Event: wakes every parked core)
 *   rdtsc delay        -> CNTVCT_EL0     (arm generic timer counter)
 *   CPUID detect       -> PSCI probe     (CPU_ON INVALID_PARAMS => no more CPUs)
 *   lock or [mask]     -> ldr/orr/str + dmb ish  (single-word, no LSE needed)
 *
 * Concurrency contract (identical to x86): the publisher writes job metadata
 * THEN g_job_gen (release); workers spin on g_job_gen, re-check g_job_job_gen
 * (staleness), run fn(tid, nact, ctx) for tid < nact, then stamp their own
 * done-slot.  BSP runs slice 0 inline and waits on slots [1 .. nact-1].
 * ========================================================================== */

.set ZAPP_MAX_CPUS, 32
.set AP_STACK_SIZE, 0x10000            /* 64 KiB per AP stack (x86 parity) */

/* ======================================================================
 * Cache-line-isolated shared state (64-byte sections — x86 false-sharing
 * isolation ports directly: g_ctrl / g_job / g_job_gen / per-CPU slots).
 * ====================================================================== */
.data
.balign 64
g_ctrl:
g_ctrl_sleep_flag:  .word 1            /* +0x00: 1 = idle wfe, 0 = active spin */
g_ctrl_active_cpus: .word 1            /* +0x04: active worker count (incl BSP) */
g_ctrl_online_mask: .quad 1            /* +0x08: online CPU bitmask (bit0 = BSP) */
    .globl g_ctrl_num_cpus           /* ui_draw_controls_card reads it (fact #290) */
g_ctrl_num_cpus:    .word 1            /* +0x10: total online CPUs */
                    .space 44          /* pad g_ctrl line to 64B */

.bss
.balign 64
g_job:
g_job_fn:           .space 8           /* +0x00: parallel fn(tid,nthreads,ctx) */
g_job_ctx:          .space 8           /* +0x08: void *ctx */
g_job_job_gen:      .space 8           /* +0x10: job generation (0 when idle) */
g_job_nact:         .space 4           /* +0x18: int32 nact */
                    .space 36
.balign 64
g_job_gen:          .space 8           /* monotonic dispatch generation */
                    .space 56
.balign 64
g_worker_done:      .space (ZAPP_MAX_CPUS * 64)   /* per-CPU done_gen slots */
g_ap_stacks:        .space 8           /* AP stacks base (set by zapp_smp_init) */

.text

/* ======================================================================
 * int zapp_smp_init(uint64 ap_stacks_base, int max_cpus)   [x0, w1] -> w0
 * Clamps max_cpus, zeroes the job state, then probes+boots APs 1..N-1 with
 * PSCI CPU_ON.  A CPU_ON that answers INVALID_PARAMS (-2) means the vCPU
 * does not exist (qemu -smp smaller than max_cpus) so we stop booting —
 * this replaces x86 detect_logical_cpus (CPUID leaf 0x0B/1/0x80000008).
 * Returns the number of online CPUs.
 * ====================================================================== */
.globl zapp_smp_init
zapp_smp_init:
    stp   x19, x20, [sp, #-16]!
    stp   x21, x22, [sp, #-16]!
    stp   x23, x24, [sp, #-16]!
    str   x30, [sp, #-16]!             /* save LR: bl .smpi_zero clobbers it */
    mov   x19, x0                      /* x19 = ap_stacks_base */
    mov   w20, w1                      /* w20 = max_cpus */

    /* clamp max_cpus to [1, ZAPP_MAX_CPUS] */
    cmp   w20, #ZAPP_MAX_CPUS
    b.le  .smpi_maxhi
    mov   w20, #ZAPP_MAX_CPUS
.smpi_maxhi:
    cmp   w20, #1
    b.ge  .smpi_maxlo
    mov   w20, #1
.smpi_maxlo:

    /* zero g_job (64B) + g_job_gen (64B) + g_worker_done (32*64B) */
    ldr   x0, =g_job
    mov   w1, #64
    bl    .smpi_zero
    ldr   x0, =g_job_gen
    mov   w1, #64
    bl    .smpi_zero
    ldr   x0, =g_worker_done
    mov   w1, #(ZAPP_MAX_CPUS * 64)
    bl    .smpi_zero

    /* control: asleep, only BSP online, 1 cpu */
    ldr   x0, =g_ctrl_sleep_flag
    mov   w1, #1
    str   w1, [x0]
    ldr   x0, =g_ctrl_online_mask
    mov   x1, #1
    str   x1, [x0]
    ldr   x0, =g_ctrl_num_cpus
    mov   w1, #1
    str   w1, [x0]
    ldr   x0, =g_ctrl_active_cpus
    mov   w1, #1
    str   w1, [x0]

    /* publish the AP stacks base for zapp_ap_c_entry */
    ldr   x0, =g_ap_stacks
    str   x19, [x0]
    dmb   ish

    /* --- probe + boot APs 1..max_cpus-1 --- */
    mov   w21, #1                      /* w21 = ap index */
    mov   w22, #1                      /* w22 = online count (BSP) */
.smpi_aploop:
    cmp   w21, w20
    b.ge  .smpi_apdone

    /* PSCI CPU_ON(target_mp_affinity=ap, entry=zapp_ap_c_entry, ctx=ap).
     * FID 0xC4000003 built as mov+movk (gas 2.44 cross-as rejects movw,
     * same constraint as 02-baremetal kernel.S:365). */
    mov   w0, #3
    movk  w0, #0xc400, lsl #16
    mov   x1, x21                      /* target = ap mp_affinity */
    adrp  x2, zapp_ap_c_entry
    add   x2, x2, :lo12:zapp_ap_c_entry
    mov   x3, x21                      /* context_id -> x0 at AP entry = tid */
    hvc   #0
    cmp   x0, #0
    b.ne  .smpi_apdone                 /* -2 INVALID_PARAMS => no such vCPU */

    /* wait (bounded) for the AP to set its online bit */
    ldr   x0, =g_ctrl_online_mask
    mov   x1, #1
    lsl   x1, x1, x21
    movz  w23, #0x8480                 /* bounded spin (~tens of ms): */
    movk  w23, #0x1e, lsl #16          /* 0x1E8480 = 2000000 */
.smpi_wait:
    ldr   x2, [x0]
    tst   x2, x1
    b.ne  .smpi_online
    subs  w23, w23, #1
    b.ne  .smpi_wait
    b     .smpi_apdone                 /* timeout: stop booting further APs */
.smpi_online:
    dmb   ish
    add   w22, w22, #1                 /* online++ */
    add   w21, w21, #1                 /* ap++ */
    b     .smpi_aploop
.smpi_apdone:

    /* num_cpus = online; active = min(online, 20) (x86 tunable cap) */
    ldr   x0, =g_ctrl_num_cpus
    str   w22, [x0]
    mov   w0, w22
    cmp   w0, #20
    b.le  .smpi_active
    mov   w0, #20
.smpi_active:
    ldr   x1, =g_ctrl_active_cpus
    str   w0, [x1]
    dmb   ish
    mov   w0, w22                      /* return online count */

    ldr   x30, [sp], #16
    ldp   x23, x24, [sp], #16
    ldp   x21, x22, [sp], #16
    ldp   x19, x20, [sp], #16
    ret

/* .smpi_zero(x0 = dst, w1 = bytes) — internal byte-zero helper */
.smpi_zero:
    mov   w2, #0
.smpi_zloop:
    subs  w1, w1, #8
    b.lt  .smpi_zdone
    str   xzr, [x0], #8
    b     .smpi_zloop
.smpi_zdone:
    ret

/* ======================================================================
 * void zapp_ap_c_entry(uint64 tid)    [x0 = PSCI context_id]
 * AP entry: build this core's stack, untrap FP/NEON, stamp the online bit,
 * then loop between the zero-contention spin-barrier (active) and wfe
 * (menu-idle).  x86 zapp_ap_c_entry parity: the outer loop checks
 * sleep_flag/active_cpus, the inner spin loop watches g_job_gen, runs
 * fn(tid, nact, ctx) for tid < nact, stamps g_worker_done[tid].
 * ====================================================================== */
.globl zapp_ap_c_entry
zapp_ap_c_entry:
    /* x0 = tid (PSCI context_id).  The AP enters with an UNDEFINED sp (the
     * PSCI CPU_ON conduit installs no stack), so stash tid in x19 (free at AP
     * entry) and build the stack BEFORE the first stp — 02 secondary_entry
     * parity (it does adrp/mov-sp before any stp too). */
    mov   x19, x0                      /* x19 = tid */
    ldr   x0, =g_ap_stacks
    ldr   x0, [x0]
    add   x1, x19, #1
    lsl   x1, x1, #16
    add   x0, x0, x1
    mov   sp, x0

    stp   x19, x20, [sp, #-16]!
    stp   x21, x22, [sp, #-16]!

    /* CPACR_EL1 FPEN + ZEN — firmware resets trap FP/NEON/SVE; BSP boot.S set
     * FPEN for CPU0 only.  Capy #7: workers can receive SVE jobs, so enable
     * ZEN here too (02-baremetal secondary_entry parity). */
    mov   x0, #(3 << 20 | 3 << 16)
    msr   CPACR_EL1, x0
    isb

    /* atomically mark online: g_ctrl_online_mask |= 1<<tid */
    ldr   x0, =g_ctrl_online_mask
    mov   x1, #1
    lsl   x1, x1, x19
    ldr   x2, [x0]
    orr   x2, x2, x1
    str   x2, [x0]
    dmb   ish

    /* x21 = &g_worker_done[tid] (this core's isolated completion slot) */
    ldr   x21, =g_worker_done
    lsl   x22, x19, #6                 /* tid * 64 */
    add   x21, x21, x22
    mov   x20, xzr                     /* x20 = my_gen = 0 */

.ape_outer:
    /* active fast path?  sleep_flag==0 && tid < active_cpus */
    ldr   x0, =g_ctrl_sleep_flag
    ldr   w0, [x0]
    cbnz  w0, .ape_idle
    ldr   x0, =g_ctrl_active_cpus
    ldr   w0, [x0]
    cmp   w19, w0
    b.ge  .ape_idle

.ape_spin:
    /* lock-free spin-barrier: watch g_job_gen */
    ldr   x0, =g_job_gen
    ldr   x1, [x0]
    cmp   x1, x20
    b.ne  .ape_got
    /* re-check wake/active before spinning again */
    ldr   x0, =g_ctrl_sleep_flag
    ldr   w0, [x0]
    cbnz  w0, .ape_idle
    ldr   x0, =g_ctrl_active_cpus
    ldr   w0, [x0]
    cmp   w19, w0
    b.ge  .ape_idle
    nop                                /* spin hint (x86 `pause`) */
    b     .ape_spin

.ape_got:
    mov   x20, x1                      /* my_gen = cur */
    ldr   x0, =g_job_job_gen
    ldr   x0, [x0]
    cmp   x0, x1
    b.ne  .ape_spin                    /* stale job (gen bumped twice) */
    ldr   x0, =g_job_nact
    ldr   w1, [x0]                     /* w1 = nact */
    cmp   w19, w1
    b.ge  .ape_spin                    /* tid >= nact: nothing for us */
    ldr   x3, =g_job_fn
    ldr   x3, [x3]                     /* x3 = fn */
    ldr   x4, =g_job_ctx
    ldr   x2, [x4]                     /* x2 = ctx */
    mov   x0, x19                      /* x0 = tid */
    blr   x3                           /* fn(tid, nthreads=nact, ctx) */
    dmb   ishst                        /* Capy #8: release result writes before
                                          publishing done_gen */
    str   x20, [x21]                   /* g_worker_done[tid].done_gen = cur */
    b     .ape_spin

.ape_idle:
    /* race-free re-check: a job may have arrived while we were idle */
    ldr   x0, =g_job_gen
    ldr   x1, [x0]
    cmp   x1, x20
    b.ne  .ape_idle_got
    ldr   x0, =g_ctrl_sleep_flag
    ldr   w0, [x0]
    cbnz  w0, .ape_wfe
    ldr   x0, =g_ctrl_active_cpus
    ldr   w0, [x0]
    cmp   w19, w0
    b.lt  .ape_outer                   /* woken + active -> spin path */
.ape_wfe:
    wfe
    b     .ape_outer

.ape_idle_got:
    mov   x20, x1
    ldr   x0, =g_job_job_gen
    ldr   x0, [x0]
    cmp   x0, x1
    b.ne  .ape_outer
    ldr   x0, =g_job_nact
    ldr   w1, [x0]
    cmp   w19, w1
    b.ge  .ape_outer
    ldr   x3, =g_job_fn
    ldr   x3, [x3]                     /* x3 = fn */
    ldr   x4, =g_job_ctx
    ldr   x2, [x4]                     /* x2 = ctx */
    mov   x0, x19                      /* x0 = tid */
    blr   x3                           /* fn(tid, nthreads=nact, ctx) */
    str   x20, [x21]
    b     .ape_outer

/* ======================================================================
 * void zapp_smp_dispatch(fn, ctx)     [x0 = fn, x1 = ctx]
 * Single-core: tail-call fn(0, 1, ctx).  Parallel: publish job + generation,
 * run slice 0 on the BSP, wait on per-CPU completion slots [1..nact-1].
 * Signature matches dispatch_run's ST_DISPATCH tail-call (zapp_llm.S:1271).
 * ====================================================================== */
.globl zapp_smp_dispatch
zapp_smp_dispatch:
    mov   x9, x0                       /* save fn */
    ldr   x0, =g_ctrl_active_cpus
    ldr   w0, [x0]
    cmp   w0, #1
    b.gt  .sdisp_par
    /* single-core fast path: fn(tid=0, nthreads=1, ctx) */
    mov   x2, x1                       /* ctx */
    mov   x0, xzr                      /* tid = 0 */
    mov   w1, #1                       /* nthreads = 1 */
    br    x9

.sdisp_par:
    stp   x19, x20, [sp, #-16]!
    stp   x21, x22, [sp, #-16]!
    stp   x23, x24, [sp, #-16]!
    str   x30, [sp, #-16]!             /* save LR: blr/bl below clobber it */
    mov   x19, x9                      /* fn */
    mov   x20, x1                      /* ctx */
    mov   w21, w0                      /* nact = active_cpus */

    /* wake parked cores if asleep */
    ldr   x0, =g_ctrl_sleep_flag
    ldr   w0, [x0]
    cbnz  w0, .sdisp_wake
.sdisp_awake:
    /* next_gen = g_job_gen + 1 */
    ldr   x0, =g_job_gen
    ldr   x22, [x0]
    add   x22, x22, #1
    /* publish metadata, THEN the generation (release) */
    ldr   x0, =g_job_fn
    str   x19, [x0]
    ldr   x0, =g_job_ctx
    str   x20, [x0]
    ldr   x0, =g_job_nact
    str   w21, [x0]
    ldr   x0, =g_job_job_gen
    str   x22, [x0]
    dmb   ish
    ldr   x0, =g_job_gen
    str   x22, [x0]
    dmb   ish

    /* BSP executes slice 0: fn(tid=0, nthreads=nact, ctx) */
    mov   x0, xzr
    mov   w1, w21
    mov   x2, x20
    blr   x19

    /* wait on completion slots [1 .. nact-1] */
    ldr   x0, =g_worker_done
    add   x0, x0, #64                  /* &g_worker_done[1] */
    sub   w23, w21, #1                 /* remaining = nact - 1 */
.sdisp_wait:
    ldr   x1, [x0]
    cmp   x1, x22
    b.ne  .sdisp_wait
    add   x0, x0, #64
    subs  w23, w23, #1
    b.ne  .sdisp_wait

    ldr   x0, =g_job_job_gen
    str   xzr, [x0]
    dmb   ish

    ldr   x30, [sp], #16
    ldp   x23, x24, [sp], #16
    ldp   x21, x22, [sp], #16
    ldp   x19, x20, [sp], #16
    ret
.sdisp_wake:
    bl    zapp_smp_wake
    b     .sdisp_awake

/* ======================================================================
 * Topology / idle control (x86 parity).
 * ====================================================================== */
.globl zapp_smp_num_cpus
zapp_smp_num_cpus:
    ldr   x0, =g_ctrl_num_cpus
    ldr   w0, [x0]
    ret

.globl zapp_smp_active_cpus
zapp_smp_active_cpus:
    ldr   x0, =g_ctrl_active_cpus
    ldr   w0, [x0]
    ret

/* void zapp_smp_set_active_cpus(int n) — clamp [1, num_cpus]; if waking from
 * idle, broadcast + no-op dispatch to sync cores into spin mode. */
.globl zapp_smp_set_active_cpus
zapp_smp_set_active_cpus:
    str   x30, [sp, #-16]!             /* save LR: bl zapp_smp_wake clobbers */
    cmp   w0, #1
    b.ge  .sset_lo
    mov   w0, #1
.sset_lo:
    ldr   x1, =g_ctrl_num_cpus
    ldr   w1, [x1]
    cmp   w0, w1
    b.le  .sset_hi
    mov   w0, w1
.sset_hi:
    ldr   x1, =g_ctrl_active_cpus
    str   w0, [x1]
    ldr   x1, =g_ctrl_sleep_flag
    ldr   w1, [x1]
    cbnz  w1, .sset_done
    cmp   w0, #1
    b.le  .sset_done
    bl    zapp_smp_wake
.sset_done:
    ldr   x30, [sp], #16
    ret

/* void zapp_smp_wake(void) — clear sleep, sev-wake parked cores, no-op
 * dispatch to synchronise them into the spin-barrier. */
.globl zapp_smp_wake
zapp_smp_wake:
    str   x30, [sp, #-16]!             /* save LR: bl zapp_smp_dispatch clobbers */
    ldr   x0, =g_ctrl_num_cpus
    ldr   w0, [x0]
    cmp   w0, #1
    b.le  .swake_done
    ldr   x0, =g_job_job_gen
    str   xzr, [x0]
    ldr   x0, =g_ctrl_sleep_flag
    mov   w1, #0
    str   w1, [x0]
    dmb   ish
    sev                                /* wake every parked core (x86 bcast IPI) */
    /* no-op dispatch to sync: fn(tid,nthreads,ctx) with empty body */
    adrp  x0, .swake_noop
    add   x0, x0, :lo12:.swake_noop
    mov   x1, xzr
    bl    zapp_smp_dispatch
.swake_done:
    ldr   x30, [sp], #16
    ret

/* void zapp_smp_sleep(void) — signal all cores to park in wfe. */
.globl zapp_smp_sleep
zapp_smp_sleep:
    ldr   x0, =g_ctrl_num_cpus
    ldr   w0, [x0]
    cmp   w0, #1
    b.le  .ssleep_done
    ldr   x0, =g_job_job_gen
    str   xzr, [x0]
    ldr   x0, =g_ctrl_sleep_flag
    mov   w1, #1
    str   w1, [x0]
    dmb   ish
.ssleep_done:
    ret

/* .swake_noop — empty parallel kernel (synchronise APs into hot-spin) */
.swake_noop:
    ret