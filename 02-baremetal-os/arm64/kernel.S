/* ======================================================================
 * kernel.S — bare-metal Qwen3-0.6B shim (Phase 2, arm64 port)
 *
 * Boots on qemu -machine virt (and is written to be bootable on a real
 * Cortex-A72 / Pi 4 via its firmware payload path). Prints a banner over the
 * UART and validates the .asmbin header passed in RAM. MMU on (identity map).
 *
 * QEMU virt passes the kernel entry at _start with x0 = 0 (no bootloader) —
 * so this image deliberately takes the model from RAM via the qemu
 * -device loader path (fixed address) rather than parsing the FDT.
 *
 * Enabled: 4-level MMU (identity map, 1GB huge pages, SCTLR = bit 12 only),
 * 2 KiB exception vector table (panic + GICv2 IRQ routing), GIC-400 with the
 * EL1 *virtual* timer (PPI 27) and PL011 RX (SPI 33) delivered as real IRQs,
 * WFI-based idle in the REPL loop. Links shared/arm64/{math,matmul}.S — the same
 * engine objects the phase-1 Linux port builds — and smoke-tests them at boot.
 *
 * Remaining TODO (Phase 2 parity with the x86 bare-metal OS):
 *   - SMP via PSCI (cpu-on; SMC traps at EL1 on qemu virt without EL2/EL3)
 *   - interrupt-driven REPL (RX ring in the IRQ handler; WFI wake + read)
 * NOTE: engine kernels scratch x0-x15 — reload model offsets from g_dbg1 after
 * every bl (stage-1 bug found the hard way: fault at 0x80000000 = RAM end).
 *   - VGA/framebuffer console (fbcon), PS/2 or USB HID keyboard
 *   - the REPL chat, threading, and zero-copy .asmbin binding — prefill stage 1
 *     (dequant embedding row -> rmsnorm with real weights + real eps) already
 *     runs bit-exact at EL1 every boot, checksums from tests/stage1_golden.py;
 *     what remains is transformer.S's g_ctx (mmap arena -> fixed-RAM
 *     carve-out) for the attention/FFN body. Stage 3 (this file) already
 *     computes real Q/K/V for token 0; lesson baked into rotchk: AArch64
 *     integer eor/adrp never touch flags — comparisons need cmp/cmn/tst.
 * ========================================================================= */
.include "constants.inc"

.section .text
.globl kernel_main

/* ----- .asmbin passed via qemu -device loader, fixed RAM address ----- */
.equ  MODEL_RAM_BASE, 0x48000000
.equ  MODEL_MAGIC,     0x4c4d5341
.equ  MODEL_VERSION_MIN, 1
.equ  MODEL_VERSION_MAX, 2
.equ  UART0,           0x09000000

/* ----- GIC-400 (qemu virt): distributor + CPU interface ----- */
.equ  GICD,             0x08000000
.equ  GICC,             0x08010000
.equ  GICD_CTLR,        0x000
.equ  GICD_IGROUPR,     0x080
.equ  GICD_ISENABLER,   0x100
.equ  GICD_IPRIORITYR,  0x400             /* byte per irq: +33 = uart0 SPI */
.equ  GICD_ITARGETSR,   0x800             /* byte per irq: +33 = uart0 SPI */
.equ  GICC_CTLR,        0x000
.equ  GICC_PMR,         0x004
.equ  GICC_IAR,         0x00C
.equ  GICC_EOIR,        0x010
.equ  IRQ_TIMER_EL1V,   27                /* ARM architected NS-EL1 VIRT timer PPI (virt machine DT: ppi 27) */


/* ----- serial helpers: clobbers x0-x4, PRESERVES x19-x28 (the stage-7 loop
       keeps its model base + layer counter there; a print must not eat them) ----- */
.globl write_cstr_raw
.globl msg_panic
.globl msg_far
.globl msg_nl
write_cstr_raw:
    stp     x19, x20, [sp, #-16]!
    mov     x19, x0
    mov     x20, #0
.w_loop:
    ldrb    w1, [x19, x20]
    cbz     w1, .w_done
    mov     x0, #UART0
    add     x0, x0, #0x18
.w_txff:
    ldr     w2, [x0]               /* round-95 fix: UARTFR — wait for TX space */
    tst     w2, #0x20              /* TXFF */
    b.ne    .w_txff
    mov     x0, #UART0
    str     w1, [x0]
    add     x20, x20, #1
    b       .w_loop
.w_done:
    mov     x0, x19
    ldp     x19, x20, [sp], #16
    ret



/* ----- UART input ----- */
/* read_char: polls UART data register, returns next char in w0 (0 = no input) */
.globl read_char
read_char:
    mov     x0, #UART0
    add     x0, x0, #0x18            /* round-95 fix: UARTFR.RXFE -- don't read DR when FIFO empty */
    ldr     w1, [x0]
    tst     w1, #0x10                /* RXFE bit 4: RX FIFO empty -> no byte yet */
    b.ne    .rc_empty
    mov     x0, #UART0
    ldr     w0, [x0]                 /* UARTDR: RX data byte */
    ret
.rc_empty:
    mov     x0, xzr
    ret

/* char_echo: echo w0 to UART (w0 = char) */
.globl echo_char
echo_char:
    mov     x1, #UART0
    mov     w1, w0
    str     w1, [x1]
    ret

/* ----- ARM architected timer ----- */
/* timer_ns: returns nanoseconds since epoch (CNTPCT * 1e9 / CNTFRQ) */
.globl timer_ns
timer_ns:
    mrs     x0, CNTPCT_EL0        /* physical counter */
    mrs     x1, CNTFRQ_EL0        /* frequency in Hz */
    /* x0 = ticks; convert to ns: ticks * 1e9 / freq */
    ldr     x2, =1000000000
    mul     x0, x0, x2
    udiv    x0, x0, x1
    ret

/* timer_ms: returns milliseconds since epoch */
/* x30 parked: `bl timer_ns` overwrites it with the return address into this
 * function, so the `ret` below would branch back to the `ldr` and loop.  Identical
 * defect and identical fix to shared/arm64/kernel.S, found in the same round-111
 * sweep -- the two copies are separate link units (02 links its own kernel.S, the
 * root Makefile links the shared one) so fixing one leaves the other broken. */
.globl timer_ms
timer_ms:
    stp     x29, x30, [sp, #-16]!
    bl      timer_ns
    ldr     x1, =1000000
    udiv    x0, x0, x1
    ldp     x29, x30, [sp], #16
    ret

/* ----- decimal print of a 64-bit value (small values): MSB-first via stack buffer ----- */
.globl print_u64_raw
print_u64_raw:
    /* MSB-first decimal via stack buffer (16 bytes) */
    stp     x20, xzr, [sp, #-16]!       /* m118: x20 is the digit counter and
                                         * running quotient -- callee-saved; the
                                         * 32-byte digit frame is allocated below
                                         * the save, so no slot conflicts */
    sub     sp, sp, #32
    mov     x20, x0
    mov     x1, #10
    mov     w8, #0
.fill_loop:
    mov     x0, x20
    udiv    x2, x0, x1
    mul     x3, x2, x1
    sub     x3, x20, x3     /* digit */
    add     x4, sp, w8
    strb    w3, [x4]
    add     w8, w8, #1
    mov     x20, x2
    cmp     x20, #0
    b.ne    .fill_loop
.print_loop:
    cmp     w8, #0
    b.eq    .print_done
    sub     w8, w8, #1
    add     x4, sp, w8
    ldrb    w3, [x4]
    add     w3, w3, #'0'
    mov     x0, #UART0
    add     x0, x0, #0x18
.pt_txff:
    ldr     w2, [x0]               /* round-95 fix: UARTFR — wait for TX space */
    tst     w2, #0x20              /* TXFF */
    b.ne    .pt_txff
    mov     x0, #UART0
    str     w3, [x0]
    b       .print_loop
.print_done:
    add     sp, sp, #32
    ldp     x20, xzr, [sp], #16
    ret

.bss
    .align 3
g_timer_irqs: .space 8
g_dbg1:         .space 128              /* +64: token id for position 1 (stage-8 bounce) */
g_dbg2:         .space 8
    .text

/* ======================================================================
 * irq_handler — EL1 IRQ vector (see boot.S vector table @0x280).
 * Ack the GIC, count timer PPIs, re-arm +1 s, EOI. Minimal save/restore.
 * ====================================================================== */
.globl irq_handler
irq_handler:
    /* The engine kernels are leaf-hot: rope_apply keeps loop state in x9-x16
       with NO stack frame; the timer IRQ can land between any two of its
       instructions. A handler that lives in EL1 with the kernel must save
       EVERY caller-saved GPR (AAPCS64 x0-x18) — anything else is a data race
       against the interrupted instruction stream. */
    sub     sp, sp, #152
    stp     x0, x1, [sp]
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    stp     x6, x7, [sp, #48]
    stp     x8, x9, [sp, #64]
    stp     x10, x11, [sp, #80]
    stp     x12, x13, [sp, #96]
    stp     x14, x15, [sp, #112]
    stp     x16, x17, [sp, #128]
    str     x30, [sp, #144]
    ldr     x0, =GICC
    ldr     w0, [x0, #GICC_IAR]           /* acknowledge (also fetches id) */
    mov     w2, w0                        /* keep the id for EOI */
    cmp     w0, #1020                     /* spurious? */
    b.eq    .irq_eoi
    cmp     w0, #IRQ_TIMER_EL1V
    b.eq    .irq_count
    cmp     w0, #33                       /* uart RX: level line drops when the
                                             polling loop reads RDR — just count */
    b.ne    .irq_eoi
.irq_count:
    ldr     x0, =g_timer_irqs
    ldr     x1, [x0]
    add     x1, x1, #1
    str     x1, [x0]
    cmp     w2, #IRQ_TIMER_EL1V           /* only the timer needs re-arming */
    b.ne    .irq_eoi
    /* the PPI is LEVEL = CTL.ENABLE AND CTL.ISTATUS. ISTATUS latches set at
       match and is not cleared by moving CVAL — re-arm must pulse ENABLE off
       (clears ISTATUS and the line) then back on with the new compare value.
       Without this, EOI immediately re-pends: 100 % IRQ storm. */
    mov     w0, wzr
    msr     CNTV_CTL_EL0, x0              /* disable -> line low */
    mrs     x0, CNTVCT_EL0
    mrs     x1, CNTFRQ_EL0
    add     x0, x0, x1                    /* now + 1 s */
    msr     CNTV_CVAL_EL0, x0
    mov     w0, #1
    msr     CNTV_CTL_EL0, x0              /* enable with fresh compare */
.irq_eoi:
    ldr     x0, =GICC
    str     w2, [x0, #GICC_EOIR]
    ldp     x0, x1, [sp]
    ldp     x2, x3, [sp, #16]
    ldp     x4, x5, [sp, #32]
    ldp     x6, x7, [sp, #48]
    ldp     x8, x9, [sp, #64]
    ldp     x10, x11, [sp, #80]
    ldp     x12, x13, [sp, #96]
    ldp     x14, x15, [sp, #112]
    ldp     x16, x17, [sp, #128]
    ldr     x30, [sp, #144]
    add     sp, sp, #152
    eret

/* ======================================================================
 * gic_init — GICv2 dist+cpu for the single EL1-virt timer PPI (27),
 * arm CNTV_CTL_EL0, then unmask IRQ at DAIF.
 * ====================================================================== */
gic_init:
    stp     x19, x20, [sp, #-16]!       /* m118: x19 = GICD/GICC base, x20 =
                                         * UART0 base -- callee-saved; no call
                                         * inside, so x30 needs no save */
    ldr     x19, =GICD
    mov     w0, #1
    str     w0, [x19, #GICD_CTLR]         /* enable distributor */
    /* irq27: group 0 (GICD_CTLR=1 enables group 0 only in qemu's NS view;
       a group-1 target would never dispatch) */
    ldr     w0, [x19, #GICD_IGROUPR]
    bic     w0, w0, #0x08000000   /* bit 27 -> group 0 */
    str     w0, [x19, #GICD_IGROUPR]
    /* priority = 0x20 (numeric < PMR 0x80, else masked!), target = CPU0 */
    mov     w0, #0x20
    strb    w0, [x19, #GICD_IPRIORITYR + IRQ_TIMER_EL1V]
    mov     w0, #1
    strb    w0, [x19, #GICD_ITARGETSR + IRQ_TIMER_EL1V]
    /* enable IRQ27 (word 0 bit 27) */
    mov     w0, #1
    lsl     w0, w0, #27
    str     w0, [x19, #GICD_ISENABLER]
    /* enable IRQ33 = PL011 uart0 SPI (word 1 bit 1: 33-32) */
    mov     w0, #1
    lsl     w0, w0, #1
    str     w0, [x19, #GICD_ISENABLER + 4]
    /* irq33: group 0, priority 0x20, target CPU0 */
    ldr     w0, [x19, #GICD_IGROUPR + 4]  /* word1 covers 32..63 */
    bic     w0, w0, #2                    /* bit (33-32)=1 -> group 0 */
    str     w0, [x19, #GICD_IGROUPR + 4]
    mov     w0, #0x20
    strb    w0, [x19, #GICD_IPRIORITYR + 33]
    mov     w0, #1
    strb    w0, [x19, #GICD_ITARGETSR + 33]
    /* uart IMSC1 (offset 0x44): bit 4 = RX interrupt enable */
    ldr     x20, =UART0
    ldr     w0, [x20, #0x44]
    orr     w0, w0, #0x10
    str     w0, [x20, #0x44]
    /* cpu interface: enable, priority mask 0x80 */
    ldr     x19, =GICC
    mov     w0, #1
    str     w0, [x19, #GICC_CTLR]
    mov     w0, #0x80
    str     w0, [x19, #GICC_PMR]
    /* arm the EL1 *virtual* timer: CVAL = CNTVCT + freq (fires ~1s out).
       PPI 27 (NS EL1 virt) is the line wired to the GIC in virt's DT. */
    mrs     x0, CNTVCT_EL0
    mrs     x1, CNTFRQ_EL0
    add     x0, x0, x1
    msr     CNTV_CVAL_EL0, x0
    mov     x0, #1                        /* ENABLE, IMASK=0 */
    msr     CNTV_CTL_EL0, x0
    /* unmask IRQ */
    msr     DAIFClr, #2
    ldp     x19, x20, [sp], #16
    ret

/* Wait up to ~5 s for the first timer IRQ; returns tick count in x0 */
gic_wait_ticks:
    stp     x19, x20, [sp, #-32]!       /* m118: x19-x22 callee-saved.  x19's
                                         * `ldr x19, =1000` is dead (never read)
                                         * but a pair save costs nothing extra
                                         * and keeps the write intact */
    stp     x21, x22, [sp, #16]
    ldr     x19, =1000
    mrs     x20, CNTFRQ_EL0               /* deadline: now + 5*freq */
    ldr     x21, =5
    mul     x20, x20, x21
    mrs     x22, CNTPCT_EL0
    add     x20, x20, x22
.gwt_loop:
    ldr     x0, =g_timer_irqs
    ldr     x0, [x0]
    cbnz    x0, .gwt_done
    mrs     x1, CNTPCT_EL0
    cmp     x1, x20
    b.ge    .gwt_done
    b       .gwt_loop
.gwt_done:
    ldr     x0, =g_timer_irqs
    ldr     x0, [x0]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

kernel_main:
    /* boot timestamp */
    bl      timer_ns
    mov     x9, x0

    /* banner */
    adrp    x0, msg_banner
    add     x0, x0, :lo12:msg_banner
    bl      write_cstr_raw
    adrp    x0, msg_banner2
    add     x0, x0, :lo12:msg_banner2
    bl      write_cstr_raw

    /* --- PSCI conduit probe (round-91): QEMU virt selects the PSCI
     * conduit by boot EL — SMC when virtualization=on (EL2), HVC when
     * off (EL1, the default -M virt; hw/arm/virt.c psci_conduit).  02
     * runs at EL1, so HVC is the candidate.  PSCI_VERSION FID
     * 0x84000000 -> 0x10001 (v1.1) prints as decimal 65537; a trap
     * lands in the sync vector (.panic). --- */
    adrp    x0, msg_psci_probe
    add     x0, x0, :lo12:msg_psci_probe
    bl      write_cstr_raw
    mov     w0, #0                    /* gas 2.44 cross-as rejects movw — movz+movk */
    movk    w0, #0x8400, lsl #16        /* 0x84000000 PSCI_VERSION */
    hvc     #0
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw

    /* --- SMP bring-up (round-91): PSCI CPU_ON via HVC (the EL1
     * conduit).  FID 0xC4000003 = CPU_ON 64-bit; target = the
     * secondary's mp_affinity 0x00000001 (QEMU arm_get_cpu_by_id
     * matches arm_cpu_mp_affinity, "MP ID without feature bits" — the
     * MPIDR_EL1 readout adds V7MP bit31, so the secondary prints
     * 0x80000001 while its affinity is 1).  Status 0 = SUCCESS; with
     * -smp 1 the agent answers INVALID_PARAMS (-2). --- */
    adrp    x0, msg_cpu_on
    add     x0, x0, :lo12:msg_cpu_on
    bl      write_cstr_raw
    mov     w0, #3                    /* gas 2.44 cross-as rejects movw */
    movk    w0, #0xc400, lsl #16        /* 0xC4000003 CPU_ON (64-bit) */
    mov     w1, #1                    /* target MPIDR = secondary affinity */
    adrp    x2, secondary_entry
    add     x2, x2, :lo12:secondary_entry
    mov     x3, xzr                   /* context_id */
    hvc     #0
    cmp     x0, #0                    /* status: 0 = SUCCESS */
    b.ne    .cpu_on_failed
    bl      print_u64_raw             /* prints 0 */
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    /* one secondary released (CPU_ON target 1) -> 2 online cores; the
     * worker loop and tp_matmul_q8_0_range read this.  Set BEFORE sec_go so the
     * AP sees N=2 when it wakes.  (Extend when more cores are released.) */
    adrp    x0, smp_n_threads
    add     x0, x0, :lo12:smp_n_threads
    mov     w1, #2
    str     w1, [x0]
    dmb     ish
    /* secondary released: let it print its banner before we continue, so
     * the shared PL011 does not interleave the two streams. */
    adrp    x0, sec_go
    add     x0, x0, :lo12:sec_go
    mov     w1, #1
    str     w1, [x0]
    dmb     ish
    adrp    x0, sec_done
    add     x0, x0, :lo12:sec_done
.sec_wait_done:
    ldr     w1, [x0]
    cbz     w1, .sec_wait_done
    dmb     ish
    b       .cpu_on_done
.cpu_on_failed:
    bl      print_u64_raw             /* prints the error status */
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
.cpu_on_done:

    /* model header from RAM (qemu -device loader) */
    mov     x19, #MODEL_RAM_BASE
    /* magic */
    ldr     w0, [x19, #0]
    ldr     w10, =MODEL_MAGIC
    cmp     w0, w10
    b.ne    .k_bad_header
    /* version 1..2 */
    ldr     w0, [x19, #4]
    cmp     w0, #MODEL_VERSION_MIN
    b.lt    .k_bad_header
    cmp     w0, #MODEL_VERSION_MAX
    b.gt    .k_bad_version
    /* dim 1..16384 and % 32 */
    ldr     w0, [x19, #8]                     /* dim */
    cmp     w0, #1
    b.lt    .k_bad_header
    mov     w10, #16384
    cmp     w0, w10
    b.gt    .k_bad_header
    and     w1, w0, #31
    cbnz    w1, .k_bad_dim_mul32
    /* 8 dims non-zero (dim..head_dim) */
    mov     x12, x19
    add     x12, x12, #8
    mov     x10, #0
.Lmm_check_dims:
    ldr     w1, [x12]
    cbz     w1, .k_bad_header
    add     x12, x12, #4
    add     x10, x10, #1
    cmp     x10, #8
    b.lt    .Lmm_check_dims
    /* flag bits — tied-emb + QK-norm required */
    ldr     w1, [x19, #60]                       /* HDR_FLAGS */
    tst     w1, #1
    b.eq     .k_bad_flags
    tst     w1, #2
    b.eq     .k_bad_flags
    /* HT_MASK == 0x7FFFF */
    ldr     w0, [x19, #56]
    ldr     w1, =0x7FFFF
    cmp     w0, w1
    b.ne    .k_bad_ht
    adrp    x0, msg_ok
    add     x0, x0, :lo12:msg_ok
    bl      write_cstr_raw


    adrp    x0, msg_dim
    add     x0, x0, :lo12:msg_dim
    bl      write_cstr_raw
    mov     x19, #MODEL_RAM_BASE                 /* reload (write_cstr_raw clobbers x19) */
    ldr     w0, [x19, #8]                       /* dim (u32) */
    ldr     x0, [x19, #8]
    and     x0, x0, #0xffffffff
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw

    /* elapsed uptime */
    bl      timer_ns
    sub     x0, x0, x9
    ldr     x1, =1000000
    udiv    x0, x0, x1
    mov     x21, x0
    adrp    x0, msg_uptime
    add     x0, x0, :lo12:msg_uptime
    bl      write_cstr_raw
    mov     x0, x21
    bl      print_u64_raw
    adrp    x0, msg_ms
    add     x0, x0, :lo12:msg_ms
    bl      write_cstr_raw

    bl      gic_init
    bl      gic_wait_ticks                /* x0 = number of timer IRQs seen */
    mov     x21, x0                       /* survive the string prints */
    adrp    x0, msg_gic
    add     x0, x0, :lo12:msg_gic
    bl      write_cstr_raw
    mov     x0, x21
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw

    /* ==================================================================
     * shared-kernel smoke test: the SAME math/matmul objects the phase-1
     * Linux port links must compute correctly at EL1 bare-metal.
     *  1. rmsnorm_avx2(ones,ones,1024,eps=1e-6): every lane = 1/sqrt(1+eps)
     *     -> checks the kernel ABI, fmla/fsqrt paths AND the eps fix.
     *  2. dot_f32_avx2(ones,ones,64) = 64.0f exactly (0x42800000).
     * ================================================================== */
    adrp    x0, msg_kern
    add     x0, x0, :lo12:msg_kern
    bl      write_cstr_raw
    /* rmsnorm(out, x, w, n, eps) */
    adrp    x0, k_out
    add     x0, x0, :lo12:k_out
    adrp    x1, k_ones
    add     x1, x1, :lo12:k_ones
    mov     x2, x1                        /* w = same ones */
    mov     x3, #1024
    ldr     w4, =0x358637BD               /* eps = 1e-6f */
    fmov    s0, w4
    bl      rmsnorm_avx2
    adrp    x0, k_out
    add     x0, x0, :lo12:k_out
    ldr     w1, [x0]                      /* out[0] bits */
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    str     w1, [x4]                      /* stash for reporting */
    ldr     w0, =0x3F7FFFF8               /* expect 1/sqrt(1+eps) */
    sub     w2, w1, w0
    add     w3, w2, #2
    cmp     w3, #4                        /* |diff| <= 2 ulp */
    b.hi    .kern_fail
    adrp    x0, msg_rms_ok
    add     x0, x0, :lo12:msg_rms_ok
    bl      write_cstr_raw
    /* dot_f32_avx2(ones, ones, 64) */
    adrp    x0, k_ones
    add     x0, x0, :lo12:k_ones
    adrp    x1, k_ones
    add     x1, x1, :lo12:k_ones
    mov     x2, #64
    bl      dot_f32_avx2
    fmov    w1, s0
    adrp    x4, g_dbg2
    add     x4, x4, :lo12:g_dbg2
    str     w1, [x4]
    ldr     w0, =0x42800000               /* 64.0f exact */
    cmp     w1, w0
    b.ne    .kern_fail
    adrp    x0, msg_dot_ok
    add     x0, x0, :lo12:msg_dot_ok
    bl      write_cstr_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .kern_done
.kern_fail:
    adrp    x0, msg_kern_err
    add     x0, x0, :lo12:msg_kern_err
    bl      write_cstr_raw
    adrp    x0, msg_rms_lbl
    add     x0, x0, :lo12:msg_rms_lbl
    bl      write_cstr_raw
    adrp    x0, g_dbg1
    add     x0, x0, :lo12:g_dbg1
    ldr     w0, [x0]
    bl      print_u64_raw
    adrp    x0, msg_dot_lbl
    add     x0, x0, :lo12:msg_dot_lbl
    bl      write_cstr_raw
    adrp    x0, g_dbg2
    add     x0, x0, :lo12:g_dbg2
    ldr     w0, [x0]
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
.kern_done:

    /* ==================================================================
     * real-model tensor walk at EL1: header offsets -> section fit-check
     * -> embedding row0 rolling checksum -> final_norm[0].
     * Goldens for qwen3-0.6b-q8_0.asmbin v2 (dim=1024, vocab=151936):
     *   embed row0 rotsum = 0x815C2055, final_norm[0] = 3.9375f
     * (computed independently with python from the .asmbin file).
     * ================================================================== */
    adrp    x0, msg_tens
    add     x0, x0, :lo12:msg_tens
    bl      write_cstr_raw
    mov     x19, #MODEL_RAM_BASE
    ldr     w5, [x19, #4]                 /* version */
    ldr     w1, [x19, #8]                 /* dim */
    ldr     w2, [x19, #32]                /* vocab */
    ldr     w3, [x19, #16]                /* n_layers */
    ldr     x8, [x19, #72]                /* off_embed */
    ldr     x9, [x19, #80]                /* off_layers */
    ldr     x10, [x19, #88]               /* layer_stride */
    ldr     x11, [x19, #96]               /* off_final */
    ldr     x12, [x19, #104]              /* file_size */
    /* row_stride = dim + (v2 ? dim>>4 : dim>>3) */
    cmp     w5, #2
    b.ne    .tw_v1
    lsr     x6, x1, #4
    b       .tw_rs
.tw_v1:
    lsr     x6, x1, #3
.tw_rs:
    add     x6, x1, x6                    /* row_stride */
    adrp    x0, g_dbg1
    add     x0, x0, :lo12:g_dbg1
    str     x8, [x0]                      /* off_embed */
    str     x11, [x0, #8]                 /* off_final */
    str     w1, [x0, #16]                 /* dim */
    ldr     w4, [x19, #60]                /* flags */
    str     w4, [x0, #20]
    str     x9, [x0, #32]                 /* off_layers */
    str     x10, [x0, #40]                /* layer_stride */
    /* embed_end = off_embed + vocab*row_stride <= off_layers */
    mul     x7, x2, x6
    add     x7, x8, x7
    cmp     x7, x9
    b.hi    .tw_fail
    /* layers_end = off_layers + n_layers*stride <= off_final */
    mul     x4, x3, x10
    add     x4, x9, x4
    cmp     x4, x11
    b.hi    .tw_fail
    /* final_end = off_final + dim*4 <= file_size <= 896 MiB (RAM window) */
    add     x1, x11, x1, lsl #2
    cmp     x1, x12
    b.hi    .tw_fail
    ldr     x1, =0x38000000
    cmp     x12, x1
    b.hi    .tw_fail
    /* embed row0 rotsum: acc=(acc+byte) rotl 3, over row_stride bytes */
    add     x0, x19, x8
    mov     x1, x6
    mov     x2, xzr                       /* acc */
    mov     x3, xzr                       /* idx */
.tw_sum:
    ldrb    w4, [x0, x3]
    add     w2, w2, w4
    ror     w2, w2, #29                   /* rotl #3 */
    add     x3, x3, #1
    cmp     x3, x1
    b.lt    .tw_sum
    ldr     w0, =0x815C2055
    cmp     w2, w0
    b.ne    .tw_fail
    /* final_norm[0] == 3.9375f (0x407C0000) for this checkpoint */
    add     x0, x19, x11
    ldr     w0, [x0]
    ldr     w1, =0x407C0000
    cmp     w0, w1
    b.ne    .tw_fail
    adrp    x0, msg_tens_ok
    add     x0, x0, :lo12:msg_tens_ok
    bl      write_cstr_raw
    b       .tw_done
.tw_fail:
    adrp    x0, msg_tens_err
    add     x0, x0, :lo12:msg_tens_err
    bl      write_cstr_raw
.tw_done:

    /* ==================================================================
     * prefill stage 1 at EL1 on REAL weights:
     *   dequant_row_q8_0(embed row 0) -> rmsnorm_avx2(x, final_norm, hdr eps)
     * whole-vector rolling-checksum goldens (python, independent path):
     *   h0: 0x93AB4931   normed: 0xEF01E12A
     * ================================================================== */
    adrp    x0, msg_stg1
    add     x0, x0, :lo12:msg_stg1
    bl      write_cstr_raw
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x8, [x4]                      /* off_embed */
    ldr     x11, [x4, #8]                 /* off_final */
    ldr     w5, [x4, #16]                 /* dim */
    ldr     w6, [x4, #20]                 /* flags */
    mov     x19, #MODEL_RAM_BASE
    /* matmul_set_fp16(flags & 4) */
    and     x0, x6, #4
    bl      matmul_set_fp16
    /* dequant_row_q8_0(row = base+off_embed, out = k_buf1, K = dim)
       NOTE: kernels scratch x0-x15 — every arg is reloaded per call. */
    add     x0, x19, x8
    adrp    x1, k_buf1
    add     x1, x1, :lo12:k_buf1
    mov     x2, x5
    bl      dequant_row_q8_0
    /* rotsum k_buf1 (dim*4 bytes) */
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w5, [x4, #16]                 /* dim (reloaded — caller-saved) */
    adrp    x0, k_buf1
    add     x0, x0, :lo12:k_buf1
    lsl     x1, x5, #2
    mov     x2, xzr
    mov     x3, xzr
.s1_sum1:
    ldrb    w4, [x0, x3]
    add     w2, w2, w4
    ror     w2, w2, #29
    add     x3, x3, #1
    cmp     x3, x1
    b.lt    .s1_sum1
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    str     w2, [x4, #24]                 /* stash actual h0 rotsum */
    ldr     w0, =0x93AB4931
    cmp     w2, w0
    b.ne    .s1_fail
    /* rmsnorm(out=k_buf2, x=k_buf1, w=base+off_final, n=dim, eps=hdr) */
    adrp    x0, k_buf2
    add     x0, x0, :lo12:k_buf2
    adrp    x1, k_buf1
    add     x1, x1, :lo12:k_buf1
    adrp    x2, g_dbg1
    add     x2, x2, :lo12:g_dbg1
    ldr     x2, [x2, #8]                  /* off_final */
    mov     x19, #MODEL_RAM_BASE
    add     x2, x2, x19                   /* w = base + off_final */
    ldr     w3, [x4, #16]                 /* n = dim */
    ldr     w4, [x19, #40]                /* eps bits from the model header */
    fmov    s0, w4
    bl      rmsnorm_avx2
    /* rotsum k_buf2 */
    adrp    x0, k_buf2
    add     x0, x0, :lo12:k_buf2
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w5, [x4, #16]
    lsl     x1, x5, #2
    mov     x2, xzr
    mov     x3, xzr
.s1_sum2:
    ldrb    w4, [x0, x3]
    add     w2, w2, w4
    ror     w2, w2, #29
    add     x3, x3, #1
    cmp     x3, x1
    b.lt    .s1_sum2
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    str     w2, [x4, #28]                 /* stash actual normed rotsum */
    ldr     w0, =0xEF01E12A
    cmp     w2, w0
    b.ne    .s1_fail
    adrp    x0, msg_stg1_ok
    add     x0, x0, :lo12:msg_stg1_ok
    bl      write_cstr_raw
    b       .s1_done
.s1_fail:
    adrp    x0, msg_stg1_err
    add     x0, x0, :lo12:msg_stg1_err
    bl      write_cstr_raw
.s1_rep:
    adrp    x0, msg_s1a
    add     x0, x0, :lo12:msg_s1a
    bl      write_cstr_raw
    adrp    x0, g_dbg1
    add     x0, x0, :lo12:g_dbg1
    ldr     w0, [x0, #24]
    bl      print_u64_raw
    adrp    x0, msg_sp
    add     x0, x0, :lo12:msg_sp
    bl      write_cstr_raw
    adrp    x0, g_dbg1
    add     x0, x0, :lo12:g_dbg1
    ldr     w0, [x0, #28]
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .s1_done
.s1_done:

    /* ==================================================================
     * prefill stage 2 at EL1: Q8_0 quantize of the stage-1 normed h0 +
     * real int8 matmul over layer-0 q_proj rows 0..15 (attention Q-proj,
     * first 16/2048 outputs).  In-layer layout: 4 norm vectors
     * (4096+512+512+4096 = 9216 B) then wq.  Golden: rotsum over the
     * 16-f32 output — regenerated by tests/stage1_golden.py.
     * Reference fuses dot*sf+acc like the kernel's fmla (f64 intermediates,
     * single f32 rounding); the plain double-rounding variant diverges in
     * low ulps and was rejected by this check before being fixed.
     * ================================================================== */
    adrp    x0, msg_stg2
    add     x0, x0, :lo12:msg_stg2
    bl      write_cstr_raw
    /* quantize_x_q8_0(x = k_buf2, K = dim) */
    adrp    x0, k_buf2
    add     x0, x0, :lo12:k_buf2
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w1, [x4, #16]                 /* 32-bit: slot+4 holds flags (0x7)! */
    bl      quantize_x_q8_0
    /* matmul_q8_0_range(W = base+off_layers+9216, x=ignored, out=k_buf3,
       K=dim, r0=0, r1=16) */
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #32]
    mov     x6, #9216                     /* wq offset inside a layer block */
    add     x0, x0, x6
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x2, k_buf3
    add     x2, x2, :lo12:k_buf3
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]                 /* 32-bit — see note above */
    mov     x4, xzr
    mov     x5, #16
    bl      tp_matmul_q8_0_range            /* round-92: SMP pool, drop-in for matmul_q8_0_range */
    /* rotsum k_buf3 (64 bytes) */
    adrp    x0, k_buf3
    add     x0, x0, :lo12:k_buf3
    mov     x1, #64
    mov     x2, xzr
    mov     x3, xzr
.s2_sum:
    ldrb    w4, [x0, x3]
    add     w2, w2, w4
    ror     w2, w2, #29
    add     x3, x3, #1
    cmp     x3, x1
    b.lt    .s2_sum
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    str     w2, [x4, #48]                 /* actual qkv rotsum */
    ldr     w0, =0xBA14DBC1               /* golden: qkv rows0-15 rotsum (tests/stage1_golden.py) */
    cmp     w2, w0
    b.ne    .s2_fail
    adrp    x0, msg_stg2_ok
    add     x0, x0, :lo12:msg_stg2_ok
    bl      write_cstr_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .s2_done
.s2_fail:
    adrp    x0, msg_stg2_err
    add     x0, x0, :lo12:msg_stg2_err
    bl      write_cstr_raw
    adrp    x0, msg_qkv_lbl
    add     x0, x0, :lo12:msg_qkv_lbl
    bl      write_cstr_raw
    adrp    x0, g_dbg1
    add     x0, x0, :lo12:g_dbg1
    ldr     w0, [x0, #48]
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
.s2_done:

    /* ==================================================================
     * prefill stage 3 at EL1: full layer-0 attention inputs —
     *   init_rope_freqs (64 f64, bit-exact vs the SAME kernel captured
     *     natively under Linux — cross-OS engine equivalence),
     *   compute_rope_cs at pos 0 (cos==1.0, sin==0.0 bit-exact),
     *   q/k/v_proj full 2048+1024+1024 rows, rotsum goldens from
     *     tests/stage1_golden.py stage3().
     * ================================================================== */
    adrp    x0, msg_stg3
    add     x0, x0, :lo12:msg_stg3
    bl      write_cstr_raw
    /* init_rope_freqs(k_invf, 128, theta from header) */
    adrp    x0, k_invf
    add     x0, x0, :lo12:k_invf
    mov     x1, #128
    mov     x19, #MODEL_RAM_BASE
    ldr     w4, [x19, #44]                /* theta bits (1e6f) */
    fmov    s0, w4
    bl      init_rope_freqs
    /* bit-compare 64 f64 against the native-captured golden */
    adrp    x0, k_invf
    add     x0, x0, :lo12:k_invf
    adrp    x1, k_rope_gold
    add     x1, x1, :lo12:k_rope_gold
    mov     x2, xzr
.s3_rope:
    ldr     x3, [x0, x2, lsl #3]
    ldr     x4, [x1, x2, lsl #3]
    cmp     x3, x4
    b.ne    .s3_fail
    add     x2, x2, #1
    cmp     x2, #64
    b.lt    .s3_rope
    /* rope_apply indexes cos/sin PER HEAD (slot i*hd*4), so every one of the
       16 head slots must hold a valid table: pre-fill both 4 KiB tables with
       the pos-0 identity constants (1.0f / 0.0f), then compute_rope_cs
       overwrites the first half (64 f32) with the real kernel values — which
       for pos 0 are the same constants anyway. */
    adrp    x0, k_cos
    add     x0, x0, :lo12:k_cos
    mov     w1, #0x3F800000
    mov     x2, xzr
.s3_pre1:
    str     w1, [x0, x2, lsl #2]
    add     x2, x2, #1
    cmp     x2, #1024
    b.lt    .s3_pre1
    adrp    x0, k_sin
    add     x0, x0, :lo12:k_sin
    mov     x2, xzr
.s3_pre2:
    str     wzr, [x0, x2, lsl #2]
    add     x2, x2, #1
    cmp     x2, #1024
    b.lt    .s3_pre2
    /* compute_rope_cs(cos, sin, inv_freq, half=64, pos=0) */
    adrp    x0, k_cos
    add     x0, x0, :lo12:k_cos
    adrp    x1, k_sin
    add     x1, x1, :lo12:k_sin
    adrp    x2, k_invf
    add     x2, x2, :lo12:k_invf
    mov     x3, #64
    mov     x4, xzr
    bl      compute_rope_cs
    adrp    x0, k_cos
    add     x0, x0, :lo12:k_cos
    ldr     w2, =0x3F800000               /* f32 cos(0) == 1.0 exactly (fcvt of d1) */
    ldr     w3, [x0]
    cmp     w3, w2
    b.ne    .s3_fail
    adrp    x0, k_sin
    add     x0, x0, :lo12:k_sin
    ldr     w3, [x0]                      /* f32 sin(0) == +-0.0 (poly keeps sign) */
    bic     w3, w3, #0x80000000
    cbnz    w3, .s3_fail
    /* every cos/sin lane identical at pos 0: sample-check lane 63 too */
    ldr     w3, [x0, #252]
    bic     w3, w3, #0x80000000
    cbnz    w3, .s3_fail
    /* --- full projections (x = k_buf2 normed; already quantized in stage 2,
           matmul re-reads q8_xq/q8_xs globals — quantize once more for safety) --- */
    adrp    x0, k_buf2
    add     x0, x0, :lo12:k_buf2
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w1, [x4, #16]
    bl      quantize_x_q8_0
    /* q: W = base + off_layers + 9216, rows 0..2048 -> k_buf4 */
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #32]
    mov     x6, #9216
    add     x0, x0, x6
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x2, k_buf4
    add     x2, x2, :lo12:k_buf4
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #2048
    bl      tp_matmul_q8_0_range
    adrp    x0, k_buf4
    add     x0, x0, :lo12:k_buf4
    mov     x1, #8192
    ldr     w7, =0x1EAD913D
    bl      .s3_rotchk
    cbnz    x0, .s3_fail
    /* k: W += 2048*1088 = 0x220000, 1024 rows -> k_buf5 */
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #32]
    mov     x6, #9216
    add     x0, x0, x6
    ldr     x6, =0x220000
    add     x0, x0, x6
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x2, k_buf5
    add     x2, x2, :lo12:k_buf5
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #1024
    bl      tp_matmul_q8_0_range
    adrp    x0, k_buf5
    add     x0, x0, :lo12:k_buf5
    mov     x1, #4096
    ldr     w7, =0x02325CDE
    bl      .s3_rotchk
    cbnz    x0, .s3_fail
    /* v: W += 1024*1088 = 0x110000 more */
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #32]
    mov     x6, #9216
    add     x0, x0, x6
    ldr     x6, =0x330000                 /* 0x220000 + 0x110000 */
    add     x0, x0, x6
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x2, k_buf6
    add     x2, x2, :lo12:k_buf6
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #1024
    bl      tp_matmul_q8_0_range
    adrp    x0, k_buf6
    add     x0, x0, :lo12:k_buf6
    mov     x1, #4096
    ldr     w7, =0x25CB2D3D
    bl      .s3_rotchk
    cbnz    x0, .s3_fail
    adrp    x0, msg_stg3_ok
    add     x0, x0, :lo12:msg_stg3_ok
    bl      write_cstr_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .s3_done
.s3_fail:
    adrp    x0, msg_stg3_err
    add     x0, x0, :lo12:msg_stg3_err
    bl      write_cstr_raw
    adrp    x0, g_dbg1
    add     x0, x0, :lo12:g_dbg1
    ldr     x0, [x0, #56]                 /* both words: actual (low) golden (high) */
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
.s3_done:
    b       .s4_start

    /* x0 = ptr, x1 = len, w7 = golden -> result x0: 0 ok / 1 mismatch
       (internal regs x2,x3,x4 only — rotsum over bytes) */
.s3_rotchk:
    mov     x2, xzr
    mov     x3, xzr
.s3_rc_lp:
    ldrb    w4, [x0, x3]
    add     w2, w2, w4
    ror     w2, w2, #29
    add     x3, x3, #1
    cmp     x3, x1
    b.lt    .s3_rc_lp
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    str     w2, [x4, #56]                 /* last actual rotsum */
    str     w7, [x4, #60]                 /* golden as seen */
    cmp     w2, w7                        /* AArch64 eor NEVER sets flags (it has
                                             no S form) — must use cmp */
    cset    x0, ne
    ret

.s4_start:

    /* ==================================================================
     * prefill stage 4 at EL1:
     *  a) rope_apply_avx2 IDENTITY at pos 0 — synthetic nonzero ramp:
     *     x*1 -/+ p*0 == x exactly; the order-sensitive rolling checksum
     *     over 8 KiB catches any permutation/arithmetic slip.
     *  b) full layer-0 gate/up MLP projections (3072+3072 rows; intra-layer
     *     offsets 6693888 / 10036224 — verified: norms 9216 + wq 2228224
     *     + wk 1114112 + wv 1114112 + wo(2048-col) 2228224; running sum
     *     + up + down == layer_stride 16720896 EXACTLY).
     * Goldens: tests/stage1_golden.py stage4().
     * ================================================================== */
    adrp    x0, msg_stg4
    add     x0, x0, :lo12:msg_stg4
    bl      write_cstr_raw
    /* fill ramp[i] = (i+1).0f (no zeros: +-0 identity hazards avoided) */
    adrp    x0, k_ramp
    add     x0, x0, :lo12:k_ramp
    mov     x1, xzr
.s4_fill:
    add     w2, w1, #1
    ucvtf   s0, w2
    str     s0, [x0, x1, lsl #2]
    add     x1, x1, #1
    cmp     x1, #2048
    b.lt    .s4_fill
    /* checksum before (also validates the fill itself) */
    adrp    x0, k_ramp
    add     x0, x0, :lo12:k_ramp
    mov     x1, #8192
    ldr     w7, =0x7D9ADDE3
    bl      .s3_rotchk
    cbnz    x0, .s4_fail
    /* rope_apply(vec, cos, sin, heads, head_dim). Kernel contract (shared/transformer.asm
       too): ONE call covers a span whose heads all share the cos block; the block is
       hd*4 bytes (front half = frequencies, back half = replication — pos-0 cs is 1.0/0.0
       everywhere, so the holes read valid values). Identity therefore holds over the full
       2048-float vector in a single (16, 128) call. */
    adrp    x0, k_ramp
    add     x0, x0, :lo12:k_ramp
    adrp    x1, k_cos
    add     x1, x1, :lo12:k_cos
    adrp    x2, k_sin
    add     x2, x2, :lo12:k_sin
    mov     x3, #16
    mov     x4, #128
    bl      rope_apply_avx2
    /* same checksum => rope applied identity at pos 0 */
    adrp    x0, k_ramp
    add     x0, x0, :lo12:k_ramp
    mov     x1, #8192
    ldr     w7, =0x7D9ADDE3
    bl      .s3_rotchk
    cbnz    x0, .s4_fail
    adrp    x0, msg_s4a
    add     x0, x0, :lo12:msg_s4a
    bl      write_cstr_raw
    /* re-quantize x = k_buf2 (input unchanged since stage 3; re-run so the
       block is independently valid), then gate + up */
    adrp    x0, k_buf2
    add     x0, x0, :lo12:k_buf2
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w1, [x4, #16]
    bl      quantize_x_q8_0
    /* gate: W = base + off_layers + 6693888 -> k_buf7, 3072 rows */
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #32]
    ldr     x6, =6693888
    add     x0, x0, x6
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x2, k_buf7
    add     x2, x2, :lo12:k_buf7
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #3072
    bl      tp_matmul_q8_0_range
    adrp    x0, k_buf7
    add     x0, x0, :lo12:k_buf7
    mov     x1, #12288
    ldr     w7, =0x46BA1ADC
    bl      .s3_rotchk
    cbnz    x0, .s4_fail
    /* up: + 10036224 -> k_buf8 */
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #32]
    ldr     x6, =10036224
    add     x0, x0, x6
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x2, k_buf8
    add     x2, x2, :lo12:k_buf8
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #3072
    bl      tp_matmul_q8_0_range
    adrp    x0, k_buf8
    add     x0, x0, :lo12:k_buf8
    mov     x1, #12288
    ldr     w7, =0x5FD62F11
    bl      .s3_rotchk
    cbnz    x0, .s4_fail
    adrp    x0, msg_stg4_ok
    add     x0, x0, :lo12:msg_stg4_ok
    bl      write_cstr_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .s5_start
.s4_fail:
    adrp    x0, msg_stg4_err
    add     x0, x0, :lo12:msg_stg4_err
    bl      write_cstr_raw
    adrp    x0, g_dbg1
    add     x0, x0, :lo12:g_dbg1
    ldr     x0, [x0, #56]
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
.s4_done:

.s5_start:
    /* ==================================================================
     * stage 5 — causal attention for token 0 (pos 0):
     *   softmax over a single score == 1.0 exactly (checked),
     *   att_out = gather of v by the gqa head map (kv = head/2),
     *   o_proj (K=2048, wo at intra-layer 4465664, row stride 2176),
     *   residual add into k_buf2 (normed += o_out) — completing the
     *   attention half of layer 0 for the first token.
     * ================================================================== */
    adrp    x0, msg_stg5
    add     x0, x0, :lo12:msg_stg5
    bl      write_cstr_raw
    /* softmax([0.25], 1) -> [1.0f] */
    adrp    x0, k_sm
    add     x0, x0, :lo12:k_sm
    ldr     w1, =0x3E800000               /* 0.25f */
    str     w1, [x0]
    mov     x1, #1
    bl      softmax_avx2
    adrp    x0, k_sm
    add     x0, x0, :lo12:k_sm
    ldr     w1, [x0]
    ldr     w2, =0x3F800000
    cmp     w1, w2
    b.ne    .s5_fail
    adrp    x0, msg_s5a
    add     x0, x0, :lo12:msg_s5a
    bl      write_cstr_raw
    /* gather att[h*128 ..] = v[(h/2)*128 ..] for 16 heads (gqa_ratio 2) */
    adrp    x0, k_att
    add     x0, x0, :lo12:k_att
    adrp    x1, k_buf6
    add     x1, x1, :lo12:k_buf6
    mov     x2, xzr                       /* dst word idx 0..2047 */
.s5_gather:
    lsr     x4, x2, #7                    /* head index h = word / 128 */
    lsr     x5, x4, #1                    /* kv head = h / 2 (gqa_ratio 2) */
    lsl     x6, x5, #7                    /* * 128 */
    and     x7, x2, #127
    add     x6, x6, x7                    /* src word idx */
    ldr     w7, [x1, x6, lsl #2]
    str     w7, [x0, x2, lsl #2]
    add     x2, x2, #1
    cmp     x2, #2048
    b.lt    .s5_gather
    /* quantize att (K=2048) + o_proj */
    adrp    x0, k_att
    add     x0, x0, :lo12:k_att
    mov     x1, #2048
    bl      quantize_x_q8_0
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #32]
    ldr     x6, =4465664                  /* wo after wq+wk+wv rows */
    add     x0, x0, x6
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x2, k_buf9
    add     x2, x2, :lo12:k_buf9
    mov     x3, #2048
    mov     x4, xzr
    mov     x5, #1024
    bl      tp_matmul_q8_0_range
    adrp    x0, k_buf9
    add     x0, x0, :lo12:k_buf9
    mov     x1, #4096
    ldr     w7, =0x7BA6EFD1
    bl      .s3_rotchk
    cbnz    x0, .s5_fail
    adrp    x0, msg_s5b
    add     x0, x0, :lo12:msg_s5b
    bl      write_cstr_raw
    /* true residual: h1 = h0 + o_out (over the PRE-norm activations, matching
       the engine; k_att is dead since its quantize fed o_proj) */
    adrp    x0, k_buf1
    add     x0, x0, :lo12:k_buf1
    adrp    x1, k_buf9
    add     x1, x1, :lo12:k_buf9
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w2, [x4, #16]                 /* 32-bit: slot +16=dim +20=flags */
    bl      vec_add_avx2                  /* k_buf1 = h0 + o_out = h1 (in place) */
    adrp    x0, k_buf1
    add     x0, x0, :lo12:k_buf1
    mov     x1, #4096
    ldr     w7, =0xB982E998
    bl      .s3_rotchk
    cbnz    x0, .s5_fail
    adrp    x0, msg_stg5_ok
    add     x0, x0, :lo12:msg_stg5_ok
    bl      write_cstr_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .s6_start
.s5_fail:
    adrp    x0, msg_stg5_err
    add     x0, x0, :lo12:msg_stg5_err
    bl      write_cstr_raw
    adrp    x0, g_dbg1
    add     x0, x0, :lo12:g_dbg1
    ldr     x0, [x0, #56]
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
.s5_done:
    nop                          /* falls through to stage 6 */

    /* ==================================================================
     * stage 6 — MLP half of layer 0 for token 0 (completes the layer):
     *  post-attention RMSNorm (layer-0 intra offset 5120 — the 4th norm:
     *  input 4096 + q_norm 512 + k_norm 512), fresh gate/up through the
     *  post-norm activations, silu_mul (in place over gate), down (K=3072,
     *  intra 13378560, row stride 3264), and the second residual.
     *  h2 is the layer-0 output for token 0.
     * ================================================================== */
.s6_start:
    adrp    x0, msg_stg6
    add     x0, x0, :lo12:msg_stg6
    bl      write_cstr_raw
    /* h1n = rmsnorm(h1=k_buf1, w=base+off_layers+5120, dim, eps) -> k_out */
    adrp    x0, k_out
    add     x0, x0, :lo12:k_out
    adrp    x1, k_buf1
    add     x1, x1, :lo12:k_buf1
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x2, [x4, #32]
    ldr     x7, =5120
    add     x2, x2, x7
    mov     x19, #MODEL_RAM_BASE
    add     x2, x2, x19
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]                 /* n = dim */
    ldr     w4, [x19, #40]                /* eps bits straight from the mapped header */
    fmov    s0, w4
    bl      rmsnorm_avx2
    adrp    x0, k_out
    add     x0, x0, :lo12:k_out
    mov     x1, #4096
    ldr     w7, =0x1BE4BF63
    bl      .s3_rotchk
    cbnz    x0, .s6_fail
    adrp    x0, msg_s6a
    add     x0, x0, :lo12:msg_s6a
    bl      write_cstr_raw
    /* quantize h1n, gate2/up2 through k_buf7/k_buf8 */
    adrp    x0, k_out
    add     x0, x0, :lo12:k_out
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w1, [x4, #16]
    bl      quantize_x_q8_0
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #32]
    ldr     x6, =6693888
    add     x0, x0, x6
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x2, k_buf7
    add     x2, x2, :lo12:k_buf7
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #3072
    bl      tp_matmul_q8_0_range
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #32]
    ldr     x6, =10036224
    add     x0, x0, x6
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x2, k_buf8
    add     x2, x2, :lo12:k_buf8
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #3072
    bl      tp_matmul_q8_0_range
    /* silu_mul(gate=k_buf7, up=k_buf8, 3072) — in place over k_buf7 */
    adrp    x0, k_buf7
    add     x0, x0, :lo12:k_buf7
    adrp    x1, k_buf8
    add     x1, x1, :lo12:k_buf8
    mov     x2, #3072
    bl      silu_mul_avx2
    adrp    x0, k_buf7
    add     x0, x0, :lo12:k_buf7
    mov     x1, #12288
    ldr     w7, =0x1A76AA0B
    bl      .s3_rotchk
    cbnz    x0, .s6_fail
    adrp    x0, msg_s6b
    add     x0, x0, :lo12:msg_s6b
    bl      write_cstr_raw
    /* quantize silu output at K=3072; down: intra 13378560, K=3072, 1024 rows */
    adrp    x0, k_buf7
    add     x0, x0, :lo12:k_buf7
    mov     x1, #3072
    bl      quantize_x_q8_0
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #32]
    ldr     x6, =13378560
    add     x0, x0, x6
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x2, k_buf9
    add     x2, x2, :lo12:k_buf9
    mov     x3, #3072
    mov     x4, xzr
    mov     x5, #1024
    bl      tp_matmul_q8_0_range
    adrp    x0, k_buf9
    add     x0, x0, :lo12:k_buf9
    mov     x1, #4096
    ldr     w7, =0xD9A01B8E
    bl      .s3_rotchk
    cbnz    x0, .s6_fail
    adrp    x0, msg_s6c
    add     x0, x0, :lo12:msg_s6c
    bl      write_cstr_raw
    /* second residual: h2 = h1(k_buf1) + down(k_buf9); k_buf1 now holds the
       layer-0 output — the running hidden state for token 0 */
    adrp    x0, k_buf1
    add     x0, x0, :lo12:k_buf1
    adrp    x1, k_buf9
    add     x1, x1, :lo12:k_buf9
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w2, [x4, #16]
    bl      vec_add_avx2
    adrp    x0, k_buf1
    add     x0, x0, :lo12:k_buf1
    mov     x1, #4096
    ldr     w7, =0x90F49F62
    bl      .s3_rotchk
    cbnz    x0, .s6_fail
    adrp    x0, msg_stg6_ok
    add     x0, x0, :lo12:msg_stg6_ok
    bl      write_cstr_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .s7_entry
.s6_fail:
    b       .repl_prompt
    adrp    x0, msg_stg6_err
    add     x0, x0, :lo12:msg_stg6_err
    bl      write_cstr_raw
    adrp    x0, g_dbg1
    add     x0, x0, :lo12:g_dbg1
    ldr     x0, [x0, #56]
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw


.s7_entry:
    /* ==================================================================
     * stage 7 — the WHOLE prefill: 28 transformer layers for token 0 with
     * engine-true weights (per-layer input_norm at intra +0 — stages 1-6
     * double as kernel unit tests using global final_norm as their weight
     * source; stage 7 is the first end-to-end consumer), q/k per-head
     * QK-RMSNorm (+ identity rope at pos 0, kept for shape fidelity),
     * pos-0 attention as the gqa gather, o_proj/residual, post-norm,
     * gate/up/silu/down/residual. Then final RMSNorm + tied-embedding
     * logits over ALL vocab rows + argmax.
     * Goldens: tests/fullchain.py (per-layer h, hf, logits rotsum, token id).
     * ================================================================== */
    adrp    x0, msg_stg7
    add     x0, x0, :lo12:msg_stg7
    bl      write_cstr_raw
    /* h = embed row 0 (token id 0 — same start the golden script replays) */
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #0]                  /* off_embed */
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x1, k_buf1
    add     x1, x1, :lo12:k_buf1
    ldr     w2, [x4, #16]                 /* K = dim */
    bl      dequant_row_q8_0
    /* Layer addressing is plain 64-bit — phase-1 uses raw mmap VAs. (A u32
       "wrap parity" experiment here broke layers 0..2: truncation applies to
       nothing on this path.) */
    /* entry check FIRST (helpers may clobber temporaries; persistent set is
       established after, so nothing can eat it) */
    adrp    x0, k_buf1
    add     x0, x0, :lo12:k_buf1
    mov     x1, #4096
    ldr     w7, =0x93AB4931
    bl      .s3_rotchk
    cbnz    x0, .s7_ent_bad
    b       .s7_ent_ok
.s7_ent_bad:
    adrp    x0, msg_stg7_err
    add     x0, x0, :lo12:msg_stg7_err
    bl      write_cstr_raw
    b       .repl_prompt
.s7_ent_ok:
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x21, [x4, #32]                /* off_layers (64-bit, persistent) */
    ldr     x22, [x4, #40]                /* layer_stride */
    mov     x20, xzr
    mov     x26, xzr                      /* token position — the tok0 pass appeared to
                                             work only because x26 happened to be zero:
                                             an earlier anchor-missed patch silently
                                             dropped this init AND the id store below. */
    ldr     x9, =872
    str     x9, [x4, #64]                 /* position-1 token id, in MEMORY (x8/x23
                                             victims of the storm; the slot was reading
                                             zero, so the bounce re-ran embed row 0) */
    b       .s7_loop                      /* (control flow used to fall through into
                                           the copy helper when it was inserted at the
                                           loop label — a wild 4096-byte trampoline) */
.s8_copy:                               /* dst x0, src x1, n x2 (bytes, %32==0) */
    ldp     q10, q11, [x1], #32
    stp     q10, q11, [x0], #32
    subs    x2, x2, #32
    b.ne    .s8_copy
    ret
.s7_loop:
    mul     x10, x20, x22
    add     x10, x21, x10
    add     x25, x10, x19                 /* x25 = wbase VA (pure 64-bit, phase-1 parity) */
    /* 1. normed = rmsnorm(h, wbase+0, dim, eps) */
    adrp    x0, k_buf2
    add     x0, x0, :lo12:k_buf2
    adrp    x1, k_buf1
    add     x1, x1, :lo12:k_buf1
    mov     x2, x25
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    ldr     w4, [x19, #40]
    fmov    s0, w4
    bl      rmsnorm_avx2
    /* 2. quantize normed (K=dim) */
    adrp    x0, k_buf2
    add     x0, x0, :lo12:k_buf2
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w1, [x4, #16]
    bl      quantize_x_q8_0
    /* 3. q/k/v projections (offsets from the layer table: memmap.mjs layout) */
    mov     x0, x25
    ldr     x6, =9216
    add     x0, x0, x6
    adrp    x2, k_buf4
    add     x2, x2, :lo12:k_buf4
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #2048
    bl      tp_matmul_q8_0_range
    mov     x0, x25
    ldr     x6, =2237440
    add     x0, x0, x6
    adrp    x2, k_buf5
    add     x2, x2, :lo12:k_buf5
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #1024
    bl      tp_matmul_q8_0_range
    mov     x0, x25
    ldr     x6, =3351552
    add     x0, x0, x6
    adrp    x2, k_buf6
    add     x2, x2, :lo12:k_buf6
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #1024
    bl      tp_matmul_q8_0_range
    /* 4. per-head QK RMSNorm: 16 q-heads over k_buf4 (w=+4096), 8 k-heads over
       k_buf5 (w=+4608); in place, n=128. rope at pos 0 is the identity (proven
       by stage 4's bit-exact check), so it is skipped here. */
    adrp    x23, k_buf4
    add     x23, x23, :lo12:k_buf4
    mov     x24, xzr
.s7_qn:
    mov     x0, x23
    mov     x1, x23
    add     x2, x25, #4096
    mov     w3, #128
    ldr     w4, [x19, #40]
    fmov    s0, w4
    bl      rmsnorm_avx2
    add     x23, x23, #512
    add     x24, x24, #1
    cmp     x24, #16
    b.lt    .s7_qn
    adrp    x23, k_buf5
    add     x23, x23, :lo12:k_buf5
    mov     x24, xzr
.s7_kn:
    mov     x0, x23
    mov     x1, x23
    ldr     x7, =4608                     /* 4608 = 0x1200: imm12/shift12 cannot
                                             encode it (4095 cap / must fit #imm12
                                             or #imm12<<12 exactly) — register form */
    add     x2, x25, x7
    mov     w3, #128
    ldr     w4, [x19, #40]
    fmov    s0, w4
    bl      rmsnorm_avx2
    add     x23, x23, #512
    add     x24, x24, #1
    cmp     x24, #8
    b.lt    .s7_kn
    /* 4b. rope at pos x26 (identity at 0 — skipped then) and write the K/V caches
       at (l*2 + t); kv-head byte offsets match the attention reads below. */
    cbz     x26, .s8_rd_end               /* t=0: no rope (identity) — straight to caches */
    adrp    x0, k_cos
    add     x0, x0, :lo12:k_cos
    adrp    x1, k_sin
    add     x1, x1, :lo12:k_sin
    adrp    x2, k_invf
    add     x2, x2, :lo12:k_invf
    mov     x3, #64
    mov     x4, x26
    bl      compute_rope_cs
    adrp    x0, k_buf4
    add     x0, x0, :lo12:k_buf4
    adrp    x1, k_cos
    add     x1, x1, :lo12:k_cos
    adrp    x2, k_sin
    add     x2, x2, :lo12:k_sin
    mov     x3, #16
    mov     x4, #128
    bl      rope_apply_avx2
    adrp    x0, k_buf5
    add     x0, x0, :lo12:k_buf5
    adrp    x1, k_cos
    add     x1, x1, :lo12:k_cos
    adrp    x2, k_sin
    add     x2, x2, :lo12:k_sin
    mov     x3, #8
    mov     x4, #128
    bl      rope_apply_avx2
    cbz     x26, .s8_rd_end
    /* (t=1 falls through: rope already applied to q and k above) */
.s8_rd_end:

    mov     x13, x20
    lsl     x13, x13, #1
    add     x13, x13, x26
    lsl     x13, x13, #12
    adrp    x0, k_kc
    add     x0, x0, :lo12:k_kc
    add     x0, x0, x13
    adrp    x1, k_buf5
    add     x1, x1, :lo12:k_buf5
    mov     x2, #4096
    bl      .s8_copy
    adrp    x0, k_vc
    add     x0, x0, :lo12:k_vc
    add     x0, x0, x13
    adrp    x1, k_buf6
    add     x1, x1, :lo12:k_buf6
    mov     x2, #4096
    bl      .s8_copy
    /* 5. general GQA attention over positions 0..x26 (x26 = token index):
       scores_hh[p] = fmul(dot_f32(q_hh, k_row(l,p,kv)), 1/sqrt(128))
       prob = softmax(scores, x26+1)
       att_hh = Σ_p fmaf(prob[p], v_row[j], att_hh)         (scalar FMA, fused)
       At x26=0 this is bit-identical to the old gather: softmax of one element is
       exactly 1.0 (stage 5) and fma(1.0, v, +0.0) = v. */
    adrp    x27, k_buf4
    add     x27, x27, :lo12:k_buf4
    mov     x24, xzr                      /* hh */
.s7_attn_h:
    lsl     x9, x24, #9
    add     x10, x27, x9                  /* q head */
    lsr     x15, x24, #1
    lsl     x15, x15, #9                  /* kv head byte offset */
    adrp    x11, k_smh
    add     x11, x11, :lo12:k_smh
    mov     x12, xzr                      /* p */
.s7_sc_p:
    mov     x13, x20
    lsl     x13, x13, #1
    add     x13, x13, x12
    lsl     x13, x13, #12                 /* (l*2 + p) * 4096 */
    adrp    x14, k_kc
    add     x14, x14, :lo12:k_kc
    add     x14, x14, x15
    add     x1, x14, x13                  /* k row */
    mov     x0, x10
    mov     x2, #128
    bl      dot_f32_avx2
    adrp    x14, k_inv_sqrt_hd
    ldr     s1, [x14, #:lo12:k_inv_sqrt_hd]
    fmul    s0, s0, s1
    str     s0, [x11, x12, lsl #2]
    add     x12, x12, #1
    cmp     x12, x26
    b.le    .s7_sc_p
    adrp    x1, k_smh
    add     x1, x1, :lo12:k_smh            /* softmax needs its own x0: scores base (row 0) */
    add     x0, x1, xzr
    add     x1, x26, #1
    bl      softmax_avx2
    /* zero att head dst (k_att2 + hh*512), then per-position fused accumulate */
    adrp    x16, k_att2
    add     x16, x16, :lo12:k_att2
    lsl     x9, x24, #9
    add     x16, x16, x9                  /* att head out */
    movi    v9.2d, #0
    mov     x9, xzr
.s7_az:
    add     x18, x16, x9
    stp     q9, q9, [x18]
    add     x9, x9, #32
    cmp     x9, #512
    b.lt    .s7_az
    mov     x12, xzr
.s7_av_p:
    adrp    x17, k_smh
    add     x17, x17, :lo12:k_smh
    ldr     s5, [x17, x12, lsl #2]        /* prob[p] */
    mov     x13, x20
    lsl     x13, x13, #1
    add     x13, x13, x12
    lsl     x13, x13, #12
    adrp    x14, k_vc
    add     x14, x14, :lo12:k_vc
    add     x14, x14, x15
    add     x14, x14, x13                 /* v row */
    mov     x9, xzr
.s7_ai:
    ldr     s6, [x14, x9]
    ldr     s7, [x16, x9]
    fmadd   s7, s5, s6, s7
    str     s7, [x16, x9]
    add     x9, x9, #4
    cmp     x9, #512
    b.lt    .s7_ai
    add     x12, x12, #1
    cmp     x12, x26
    b.le    .s7_av_p
    add     x24, x24, #1
    cmp     x24, #16
    b.lt    .s7_attn_h
    /* 6. quant att from k_att2 (K=2048), o_proj (W=+4465664), residual 1 */
    adrp    x0, k_att2
    add     x0, x0, :lo12:k_att2
    mov     x1, #2048
    bl      quantize_x_q8_0
    mov     x0, x25
    ldr     x6, =4465664
    add     x0, x0, x6
    adrp    x2, k_buf9
    add     x2, x2, :lo12:k_buf9
    mov     x3, #2048
    mov     x4, xzr
    mov     x5, #1024
    bl      tp_matmul_q8_0_range
    adrp    x0, k_buf1
    add     x0, x0, :lo12:k_buf1
    adrp    x1, k_buf9
    add     x1, x1, :lo12:k_buf9
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w2, [x4, #16]
    bl      vec_add_avx2
    /* 7. postnorm rmsnorm(h, wbase+5120) -> k_out, quantize */
    adrp    x0, k_out
    add     x0, x0, :lo12:k_out
    adrp    x1, k_buf1
    add     x1, x1, :lo12:k_buf1
    ldr     x7, =5120
    add     x2, x25, x7
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    ldr     w4, [x19, #40]
    fmov    s0, w4
    bl      rmsnorm_avx2
    adrp    x0, k_out
    add     x0, x0, :lo12:k_out
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w1, [x4, #16]
    bl      quantize_x_q8_0
    /* 8. gate/up MLP halves */
    mov     x0, x25
    ldr     x6, =6693888
    add     x0, x0, x6
    adrp    x2, k_buf7
    add     x2, x2, :lo12:k_buf7
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #3072
    bl      tp_matmul_q8_0_range
    mov     x0, x25
    ldr     x6, =10036224
    add     x0, x0, x6
    adrp    x2, k_buf8
    add     x2, x2, :lo12:k_buf8
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w3, [x4, #16]
    mov     x4, xzr
    mov     x5, #3072
    bl      tp_matmul_q8_0_range
    /* 9. silu_mul in place over k_buf7, quantize at K=3072, down, residual 2 */
    adrp    x0, k_buf7
    add     x0, x0, :lo12:k_buf7
    adrp    x1, k_buf8
    add     x1, x1, :lo12:k_buf8
    mov     x2, #3072
    bl      silu_mul_avx2
    adrp    x0, k_buf7
    add     x0, x0, :lo12:k_buf7
    mov     x1, #3072
    bl      quantize_x_q8_0
    mov     x0, x25
    ldr     x6, =13378560
    add     x0, x0, x6
    adrp    x2, k_buf9
    add     x2, x2, :lo12:k_buf9
    mov     x3, #3072
    mov     x4, xzr
    mov     x5, #1024
    bl      tp_matmul_q8_0_range
    adrp    x0, k_buf1
    add     x0, x0, :lo12:k_buf1
    adrp    x1, k_buf9
    add     x1, x1, :lo12:k_buf9
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w2, [x4, #16]
    bl      vec_add_avx2

    /* layer checkpoint: k_buf1 (h2) vs the per-layer table */
    adrp    x0, k_buf1
    add     x0, x0, :lo12:k_buf1
    mov     x1, #4096
    adrp    x5, k_layer_gold
    add     x5, x5, :lo12:k_layer_gold
    cbz     x26, .s8_tbl1
    adrp    x5, k_layer_gold2
    add     x5, x5, :lo12:k_layer_gold2
.s8_tbl1:
    ldr     w7, [x5, x20, lsl #2]
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    str     w20, [x4, #48]                /* counter for the fail print */
    bl      .s3_rotchk
    cbnz    x0, .s7_lfail
    adrp    x0, msg_dot
    add     x0, x0, :lo12:msg_dot
    bl      write_cstr_raw
    add     x20, x20, #1
    cmp     x20, #28
    b.lt    .s7_loop
    cbnz    x26, .s7_final
    /* token 0 complete: cache holds 28x(1) — reload embed for token index 1, reset
       layer counter, set x26=1 and run the whole stack again. */
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x5, [x4]                      /* off_embed */
    ldr     x6, =1088
    ldr     x9, [x4, #64]                 /* tok id */
    madd    x5, x9, x6, x5                /* row = tok * 1088 */
    add     x0, x5, x19
    adrp    x1, k_buf1                    /* dequant args: (row x0, OUT x1, K x2) —
                                             the first bounce pass swapped x1/x2 and
                                             the kernel read its scale stream from
                                             row+outptr — an external abort with a
                                             FAR that looked like nonsense because
                                             it WAS nonsense (0x88A24180). */
    add     x1, x1, :lo12:k_buf1
    ldr     w2, [x4, #16]
    bl      dequant_row_q8_0
    mov     x20, xzr
    mov     x26, #1
    b       .s7_loop
.s7_lfail:
    adrp    x0, msg_stg7_lerr
    add     x0, x0, :lo12:msg_stg7_lerr
    bl      write_cstr_raw
    mov     x0, x20
    bl      print_u64_raw                /* which layer diverged */
    adrp    x0, msg_sp
    add     x0, x0, :lo12:msg_sp
    bl      write_cstr_raw
    adrp    x0, g_dbg1
    add     x0, x0, :lo12:g_dbg1
    ldr     x0, [x0, #56]
    bl      print_u64_raw                /* actual rotsum */
    adrp    x0, msg_sp
    add     x0, x0, :lo12:msg_sp
    bl      write_cstr_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .repl_prompt
.s7_final:
    /* final RMSNorm (global off_final) -> logits over all vocab rows */
    adrp    x0, k_out
    add     x0, x0, :lo12:k_out
    adrp    x1, k_buf1
    add     x1, x1, :lo12:k_buf1
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x2, [x4, #8]
    mov     x19, #MODEL_RAM_BASE
    add     x2, x2, x19
    ldr     w3, [x4, #16]
    ldr     w4, [x19, #40]
    fmov    s0, w4
    bl      rmsnorm_avx2
    adrp    x0, k_out
    add     x0, x0, :lo12:k_out
    mov     x1, #4096
    ldr     w7, =0xF2852243               /* tok0 hf golden */
    cbz     x26, .s8_hfg
    ldr     w7, =0x1C1919B9               /* tok1 hf golden (prefill2.py) */
.s8_hfg:
    bl      .s3_rotchk
    cbnz    x0, .s7_final_err
    adrp    x0, msg_hfok
    add     x0, x0, :lo12:msg_hfok
    bl      write_cstr_raw
    cbnz    x26, .s8_tok1_done            /* logits/argmax: tok0 only for now */
    adrp    x0, k_out
    add     x0, x0, :lo12:k_out
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     w1, [x4, #16]
    bl      quantize_x_q8_0
    /* logits: embed matrix as weights, rows 0..151935, K=dim */
    adrp    x4, g_dbg1
    add     x4, x4, :lo12:g_dbg1
    ldr     x0, [x4, #0]
    mov     x19, #MODEL_RAM_BASE
    add     x0, x0, x19
    adrp    x2, k_logits
    add     x2, x2, :lo12:k_logits
    ldr     w3, [x4, #16]
    mov     x4, xzr
    ldr     x5, =151936
    bl      tp_matmul_q8_0_range
    adrp    x0, k_logits
    add     x0, x0, :lo12:k_logits
    ldr     x1, =607744
    ldr     w7, =0x88EADDC2
    bl      .s3_rotchk
    cbnz    x0, .s7_final_err
    /* argmax scan */
    adrp    x0, k_logits
    add     x0, x0, :lo12:k_logits
    mov     x1, xzr                       /* best idx */
    mov     x2, xzr                       /* i */
    ldr     s1, [x0]                      /* best val */
.s7_am:
    ldr     x3, =151936
    cmp     x2, x3
    b.ge    .s7_am_done
    ldr     s2, [x0, x2, lsl #2]
    fcmp    s2, s1
    b.le    .s7_am_next
    fmov    s1, s2
    mov     x1, x2
.s7_am_next:
    add     x2, x2, #1
    b       .s7_am
.s7_am_done:
    ldr     x3, =12478
    cmp     x1, x3
    b.ne    .s7_final_err
    mov     x9, x1                        /* park the token: write_cstr_raw clobbers x0-x4 */
    adrp    x0, msg_tok
    add     x0, x0, :lo12:msg_tok
    bl      write_cstr_raw
    mov     x0, x9
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .engine_smoke
.s8_tok1_done:
    adrp    x0, msg_t1ok
    add     x0, x0, :lo12:msg_t1ok
    bl      write_cstr_raw
    b       .engine_smoke

.s7_final_err:
    adrp    x0, msg_stg7_err
    add     x0, x0, :lo12:msg_stg7_err
    bl      write_cstr_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .repl_prompt

    /* round-94: engine smoke test — reached only from the stage-7 success
     * path.  Bind g_ctx to the resident .asmbin (engine_init_bare), run ONE
     * transformer_forward (token 0, pos 0, compute logits) through the
     * SHARED transformer.S path, then argmax the logits.  Printing the same
     * token the inline stage-7 just produced (12478) proves the g_ctx
     * binding + the tp_matmul/tp_gqa glue + transformer_forward +
     * gqa_attn_range all work bare-metal.  Falls through into the REPL. */
.engine_smoke:
    bl      engine_init_bare
    cbnz    x0, .smoke_init_err
    adrp    x0, msg_engine_ok
    add     x0, x0, :lo12:msg_engine_ok
    bl      write_cstr_raw
    mov     x0, xzr                       /* token_id = 0 */
    mov     x1, xzr                       /* pos = 0 */
    mov     x2, #1                        /* compute_logits */
    bl      transformer_forward
    adrp    x19, g_ctx
    add     x19, x19, :lo12:g_ctx
    ldr     x0, [x19, #CTX_BUF_LOGITS]
    ldr     x1, [x19, #CTX_VOCAB_SIZE]
    bl      argmax_f32
    mov     x20, x0                       /* predicted token */
    adrp    x0, msg_tok
    add     x0, x0, :lo12:msg_tok
    bl      write_cstr_raw
    mov     x0, x20
    bl      print_u64_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .chat_loop
.smoke_init_err:
    adrp    x0, msg_engine_err
    add     x0, x0, :lo12:msg_engine_err
    bl      write_cstr_raw
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr_raw
    b       .repl_prompt

/* ======================================================================
 * round-95: interactive multi-turn chat for the bare-metal kernel.
 * Reached from .engine_smoke on success (the echo REPL stays as the
 * fallback when engine_init_bare fails).  This is the 02 adaptation of
 * 01-qwen3's .m_chat_loop + run_tokens: read a line, tokenize it into the
 * Qwen3 chat template with the shared tok_build_chat_prompt, run greedy
 * inference (argmax replaces 01's pick_next_token top-p sampler) streaming
 * each token via tok_write_stdout, then close the assistant turn in the KV
 * cache and persist g_chat_pos for the next turn.  Bare-metal drops 01's
 * sys_clock_ns timing, token-CSV dumps and the opt_* flag machinery; UART
 * I/O replaces the Linux sys_write_all.
 * ====================================================================== */

    .macro adrl reg, sym
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
    .endm

/* int64 str_eq(const char *a x0, const char *b x1) -> 1 equal / 0 */
    .globl str_eq
str_eq:
    ldrb    w2, [x0]
    ldrb    w3, [x1]
    cmp     w2, w3
    b.ne    .seq_no
    cbz     w2, .seq_yes
    add     x0, x0, #1
    add     x1, x1, #1
    b       str_eq
.seq_yes:
    mov     x0, #1
    ret
.seq_no:
    mov     x0, #0
    ret

/* int64 read_line(void *buf x0, uint64 max x1)
 * Read one UART line into buf (echoing as we go), NUL-terminate, return the
 * length; -1 on Ctrl-A X.  Polls read_char and wfi-s when idle, mirroring
 * the echo REPL.  CR and LF both end the line. */
    .globl read_line
read_line:
    stp     x19, x20, [sp, #-48]!     /* round-95 fix: frame 48B — x30 slot @+32 */
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]            /* round-95 fix: bl read_char clobbers x30 */
    mov     x19, x0
    mov     x20, x1
    mov     x21, xzr                  /* len */
    mov     x22, xzr                  /* ctrl-a flag */
.rl_read:
    bl      read_char
    cbz     w0, .rl_wait
    mov     w1, w0
    mov     x9, #UART0                /* round-95 fix: x9 not x0 -- mov x0,#imm aliases w0! */
    str     w1, [x9]                  /* echo */
    cmp     w0, #1
    b.ne    .rl_no_ca
    mov     x22, #1                   /* Ctrl-A: set flag */
    b       .rl_read
.rl_no_ca:
    cmp     x22, #0
    b.eq    .rl_store
    cmp     w0, #0x58                 /* Ctrl-A X: quit */
    b.ne    .rl_ca_clr
    mov     x0, #-1
    b       .rl_ret
.rl_ca_clr:
    mov     x22, xzr                  /* flag set, not X: clear it */
.rl_store:
    cmp     w0, #10
    b.eq    .rl_eol
    cmp     w0, #13
    b.eq    .rl_eol
    cmp     x21, x20
    b.ge    .rl_eol                   /* buffer full */
    strb    w0, [x19, x21]
    add     x21, x21, #1
    b       .rl_read
.rl_eol:
    mov     w0, #10
    mov     x1, #UART0
    str     w0, [x1]                  /* echo newline */
    strb    wzr, [x19, x21]
    mov     x0, x21
.rl_ret:
    ldr     x30, [sp, #32]            /* round-95 fix: bl read_char clobbers LR */
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret
.rl_wait:
    wfi
    b       .rl_read

/* void run_chat_tokens(uint64 n_prompt x0)
 * Prefill the prompt tokens from g_chat_pos, greedy-decode to EOS / the
 * generation cap (streaming via tok_write_stdout), close the assistant turn
 * in KV (im_end + nl), persist g_chat_pos.  Mirrors 01 run_tokens minus the
 * Linux timing / opt_* / token-CSV machinery; argmax_f32 is greedy. */
    .equ CHAT_MAX_GEN, 128
    .globl run_chat_tokens
run_chat_tokens:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #48]
    mov     x19, x0                   /* n_prompt */
    adrl    x20, g_ctx

    /* KV room: reset g_chat_pos when the turn would not fit */
    adrl    x8, g_chat_pos
    ldr     x9, [x8]
    cbz     x9, .rct_room
    ldr     x10, [x20, #CTX_MAX_SEQ]
    add     x11, x9, x19
    add     x11, x11, #64
    cmp     x11, x10
    b.cc    .rct_room
    str     xzr, [x8]
    adrl    x0, msg_ctx_full
    bl      write_cstr_raw
.rct_room:
    ldr     x10, [x20, #CTX_MAX_SEQ]
    cmp     x19, x10
    b.ls    .rct_lenok
    mov     x19, x10
.rct_lenok:
    adrl    x8, g_chat_pos
    ldr     x22, [x8]                 /* pos */
    mov     x21, xzr                  /* i */
    ldr     x23, [x20, #CTX_BUF_PROMPT]
.rct_pf:
    cmp     x21, x19
    b.ge    .rct_pfd
    ldr     w0, [x23, x21, lsl #2]
    mov     x1, x22
    add     x9, x21, #1
    cmp     x9, x19
    cset    w2, eq                    /* logits on the last prompt token */
    bl      transformer_forward
    add     x21, x21, #1
    add     x22, x22, #1
    b       .rct_pf
.rct_pfd:
    ldr     x0, [x20, #CTX_BUF_LOGITS]
    ldr     x1, [x20, #CTX_VOCAB_SIZE]
    bl      argmax_f32
    mov     x23, x0                   /* next_tok */
    mov     x24, xzr                  /* unfed flag */
    mov     x21, xzr                  /* n_gen (reuse i) */
.rct_dec:
    ldr     x9, =CHAT_MAX_GEN
    cmp     x21, x9
    b.ge    .rct_dd
    ldr     x9, [x20, #CTX_EOS_1]
    cmp     x23, x9
    b.eq    .rct_dd
    ldr     x9, [x20, #CTX_EOS_2]
    cmp     x23, x9
    b.eq    .rct_dd
    ldr     x9, [x20, #CTX_BUF_GEN]
    str     w23, [x9, x21, lsl #2]
    add     x21, x21, #1
    mov     x0, x23
    bl      tok_write_stdout
    ldr     x9, =CHAT_MAX_GEN
    cmp     x21, x9
    b.ge    .rct_unfed
    ldr     x9, [x20, #CTX_MAX_SEQ]
    cmp     x22, x9
    b.hs    .rct_unfed
    mov     x0, x23
    mov     x1, x22
    mov     w2, #1
    bl      transformer_forward
    add     x22, x22, #1
    ldr     x0, [x20, #CTX_BUF_LOGITS]
    ldr     x1, [x20, #CTX_VOCAB_SIZE]
    bl      argmax_f32
    mov     x23, x0
    b       .rct_dec
.rct_unfed:
    mov     x24, #1                   /* last printed token not fed */
.rct_dd:
    adrl    x0, msg_nl
    bl      write_cstr_raw
    cmp     x24, #0
    b.eq    .rct_eot
    ldr     x9, [x20, #CTX_MAX_SEQ]
    cmp     x22, x9
    b.hs    .rct_eot
    mov     x0, x23
    mov     x1, x22
    mov     x2, xzr
    bl      transformer_forward
    add     x22, x22, #1
.rct_eot:
    ldr     x9, [x20, #CTX_MAX_SEQ]
    add     x10, x22, #2
    cmp     x10, x9
    b.hs    .rct_save
    ldr     w0, =TOK_IM_END
    mov     x1, x22
    mov     x2, xzr
    bl      transformer_forward
    add     x22, x22, #1
    ldr     w0, =TOK_NL
    mov     x1, x22
    mov     x2, xzr
    bl      transformer_forward
    add     x22, x22, #1
.rct_save:
    adrl    x8, g_chat_pos
    str     x22, [x8]
    ldp     x29, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* ---- chat REPL ---- */
.chat_loop:
    adrl    x0, msg_chat_help
    bl      write_cstr_raw
.chat_prompt:
    adrl    x0, msg_chat_prompt
    bl      write_cstr_raw
    adrl    x0, g_line_buf
    mov     x1, #4096
    bl      read_line
    cmp     x0, #0
    b.lt    .chat_quit                /* Ctrl-A X */
    adrl    x24, g_line_buf           /* trim leading whitespace */
.cl_trim:
    ldrb    w9, [x24]
    cmp     w9, #' '
    b.eq    .cl_adv
    cmp     w9, #9
    b.eq    .cl_adv
    b       .cl_tail
.cl_adv:
    add     x24, x24, #1
    b       .cl_trim
.cl_tail:
    mov     x0, x24
    bl      str_len
    cbz     x0, .chat_prompt          /* empty line */
    add     x10, x24, x0
    sub     x10, x10, #1
.cl_tt:
    cmp     x10, x24
    b.lo    .cl_cmds
    ldrb    w9, [x10]
    cmp     w9, #' '
    b.eq    .cl_chop
    cmp     w9, #9
    b.eq    .cl_chop
    b       .cl_cmds
.cl_chop:
    strb    wzr, [x10]
    sub     x10, x10, #1
    b       .cl_tt
.cl_cmds:
    mov     x0, x24
    adrl    x1, cmd_quit
    bl      str_eq
    cbnz    w0, .chat_quit
    mov     x0, x24
    adrl    x1, cmd_quit_bare
    bl      str_eq
    cbnz    w0, .chat_quit
    mov     x0, x24
    adrl    x1, cmd_exit
    bl      str_eq
    cbnz    w0, .chat_quit
    mov     x0, x24
    adrl    x1, cmd_clear
    bl      str_eq
    cbnz    w0, .chat_clear
    mov     x0, x24
    adrl    x1, cmd_clear_bare
    bl      str_eq
    cbnz    w0, .chat_clear
    b       .chat_infer
.chat_clear:
    adrl    x8, g_chat_pos
    str     xzr, [x8]
    adrl    x0, msg_chat_cleared
    bl      write_cstr_raw
    b       .chat_prompt
.chat_infer:
    mov     x0, x24
    adrl    x1, g_ctx
    ldr     x1, [x1, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    mov     x3, xzr                   /* raw = 0 */
    mov     x4, xzr                   /* think = 0 */
    bl      tok_build_chat_prompt
    cbz     x0, .chat_prompt          /* nothing tokenized */
    bl      run_chat_tokens
    b       .chat_prompt
.chat_quit:
    adrl    x0, msg_quit
    bl      write_cstr_raw
    wfe
    b       .chat_quit

    /* REPL: echo + Ctrl-A X quit */
.repl_prompt:
    adrp    x0, msg_echo_help
    add     x0, x0, :lo12:msg_echo_help
    bl      write_cstr_raw
.repl_loop:
    /* print prompt */
    adrp    x0, msg_prompt
    add     x0, x0, :lo12:msg_prompt
    bl      write_cstr_raw
    mov     x2, #0                     /* Ctrl-A flag */
    mov     x4, #256                   /* hard echo cap */
.repl_read:
    /* read char */
    bl      read_char
    cbz     w0, .repl_wait
    /* echo */
    mov     w1, w0
    mov     x0, #UART0
    str     w1, [x0]
    sub     x4, x4, #1
    cbnz    x4, .repl_echo_ok
    /* hard cap hit — quit */
    adrp    x0, msg_quit
    add     x0, x0, :lo12:msg_quit
    bl      write_cstr_raw
    b       .repl_done
.repl_echo_ok:
    /* Ctrl-A */
    cmp     w0, #1
    b.ne     .repl_not_ctrl_a
    mov     x2, #1
    b       .repl_loop_inner
.repl_not_ctrl_a:
    /* X → if Ctrl-A, quit */
    cmp     w0, #0x58
    b.ne     .repl_not_x
    cmp     x2, #0
    b.eq     .repl_loop_inner
    /* quit */
    adrp    x0, msg_quit
    add     x0, x0, :lo12:msg_quit
    bl      write_cstr_raw
    b       .repl_done
.repl_not_x:
    /* newline → reset flag + re-prompt */
    cmp     w0, #10
    b.eq     .repl_newline
    cmp     w0, #13
    b.eq     .repl_newline
    b       .repl_loop_inner
.repl_newline:
    mov     x2, #0
    b       .repl_loop

.repl_loop_inner:
    /* keep reading */
    b       .repl_read
.repl_wait:
    /* no input: sleep until the next interrupt (uart RX or 1 s tick) */
    wfi
    b       .repl_read

.repl_done:
    wfe
    b       .repl_done

    /* stop — idle (not reached) */
    wfe
    b       .idle
.idle:
    wfe
    b       .idle

.k_bad_header:
    adrp    x0, msg_bad_hdr
    add     x0, x0, :lo12:msg_bad_hdr
    bl      write_cstr_raw
    wfe
    b       .idle

.k_bad_version:
    adrp    x0, msg_bad_ver
    add     x0, x0, :lo12:msg_bad_ver
    bl      write_cstr_raw
    wfe
    b       .idle

.k_bad_dim_mul32:
    adrp    x0, msg_bad_mul32
    add     x0, x0, :lo12:msg_bad_mul32
    bl      write_cstr_raw
    wfe
    b       .idle

.k_bad_flags:
    adrp    x0, msg_bad_flags
    add     x0, x0, :lo12:msg_bad_flags
    bl      write_cstr_raw
    wfe
    b       .idle

.k_bad_ht:
    adrp    x0, msg_bad_ht
    add     x0, x0, :lo12:msg_bad_ht
    bl      write_cstr_raw
    wfe
    b       .idle

/* ----- secondary CPU (released by PSCI CPU_ON via HVC at EL1).  QEMU's
 * arm_set_cpu_on_async_work does cpu_reset + arm_emulate_firmware_reset
 * + cpu_set_pc, so the secondary enters with SP=0 and translation off
 * (flat).  Verified: it lands at EL1 — QEMU's PSCI target_el follows the
 * calling exception level (virtualization=off boots EL1, so the secondary
 * matches the primary's EL1 context, which the matmul pool needs).
 * write_cstr_raw / print_u64_raw both push to [sp,#-16], so a stack MUST
 * exist before the first call.  Report the EL it landed on, then join the
 * generation spin-barrier matmul worker loop (round-92). ----- */
secondary_entry:
    adrp    x0, sec_stack             /* 4 KiB secondary stack (.bss) */
    add     x0, x0, #4096
    mov     sp, x0
    /* wait for the primary to finish its CPU_ON status print, then banner */
    adrp    x0, sec_go
    add     x0, x0, :lo12:sec_go
.sec_wait_go:
    ldr     w1, [x0]
    cbz     w1, .sec_wait_go
    dmb     ish
    adrp    x0, msg_sec_online
    add     x0, x0, :lo12:msg_sec_online
    bl      write_cstr_raw
    mrs     x0, CurrentEL
    lsr     x0, x0, #2
    and     x0, x0, #3
    bl      print_u64_raw             /* 1 or 2 */
    adrp    x0, msg_sec_el_close
    add     x0, x0, :lo12:msg_sec_el_close
    bl      write_cstr_raw
    adrp    x0, sec_done
    add     x0, x0, :lo12:sec_done
    mov     w1, #1
    str     w1, [x0]
    dmb     ish

    /* per-CPU EL1 system regs the firmware reset left at defaults — the
     * BSP's boot.S set these for CPU0 only.  CPACR_EL1.FPEN reset traps
     * FP/NEON (EC=0x07) and VBAR_EL1=0; the worker's matmul is NEON, so
     * enable FP/NEON + point VBAR at the shared vector table BEFORE the
     * first matmul, else a trap vectors to garbage at 0 and hangs. */
    mov     x0, #(3 << 20 | 3 << 16)        /* Capy #7: FPEN + ZEN (worker
                                               SVE jobs must not trap) */
    msr     CPACR_EL1, x0
    isb
    adrp    x0, vector_table
    add     x0, x0, :lo12:vector_table
    msr     VBAR_EL1, x0
    isb

    /* --- SMP matmul worker loop (round-92).  Mirrors the x86 smp.asm
     * lock-free spin-barrier pool: the BSP broadcasts a job by bumping
     * smp_gen; this AP latches the new generation, runs its balanced row
     * slice of [smp_r0, smp_r1), stamps smp_done[tid], and waits for the
     * next generation.  Single-writer flags (BSP writes smp_gen/job; this
     * AP writes only smp_done[tid]) so dmb barriers suffice — no atomics.
     * tid = MPIDR Aff0 (secondary = 1).  matmul_q8_0_range preserves
     * x19-x30, so tid/my_gen survive the call. --- */
    mrs     x19, MPIDR_EL1
    uxtb    w19, w19                  /* x19 = tid (MPIDR Aff0, zero-extended) */
    mov     x20, #0                   /* x20 = my_gen */
.worker_wait:
    adrp    x0, smp_gen
    add     x0, x0, :lo12:smp_gen
.worker_spin:
    ldr     x1, [x0]
    cmp     x1, x20
    b.eq    .worker_spin              /* wait for the next generation */
    dmb     ish
    mov     x20, x1                   /* latch my_gen = smp_gen */
    adrp    x0, smp_stop
    add     x0, x0, :lo12:smp_stop
    ldr     x1, [x0]
    cbnz    x1, .worker_halt
    adrp    x0, smp_n_threads         /* participate only if tid < N */
    add     x0, x0, :lo12:smp_n_threads
    ldr     x1, [x0]
    cmp     x19, x1
    b.ge    .worker_done
    adrp    x0, smp_r0                /* span = smp_r1 - smp_r0 */
    add     x0, x0, :lo12:smp_r0
    ldr     x2, [x0]
    adrp    x0, smp_r1
    add     x0, x0, :lo12:smp_r1
    ldr     x3, [x0]
    sub     x4, x3, x2
    mul     x5, x4, x19               /* r_lo = r0 + (span*tid + N-1)/N */
    add     x5, x5, x1
    sub     x5, x5, #1
    udiv    x5, x5, x1
    add     x6, x2, x5
    add     x7, x19, #1               /* r_hi = r0 + (span*(tid+1) + N-1)/N */
    mul     x7, x4, x7
    add     x7, x7, x1
    sub     x7, x7, #1
    udiv    x7, x7, x1
    add     x7, x2, x7
    cmp     x7, x6
    b.le    .worker_done              /* empty slice */
    adrp    x0, smp_W
    add     x0, x0, :lo12:smp_W
    ldr     x0, [x0]
    adrp    x1, smp_x
    add     x1, x1, :lo12:smp_x
    ldr     x1, [x1]
    adrp    x2, smp_out
    add     x2, x2, :lo12:smp_out
    ldr     x2, [x2]
    adrp    x3, smp_K
    add     x3, x3, :lo12:smp_K
    ldr     x3, [x3]
    mov     x4, x6
    mov     x5, x7
    bl      matmul_q8_0_range
.worker_done:
    dmb     ishst                     /* Capy #8: RELEASE the matmul result
                                         writes BEFORE publishing completion
                                         (was after the store, so the BSP could
                                         observe done_gen before the result) */
    adrp    x0, smp_done
    add     x0, x0, :lo12:smp_done
    lsl     x1, x19, #3
    add     x0, x0, x1
    str     x20, [x0]                 /* smp_done[tid] = my_gen */
    b       .worker_wait
.worker_halt:
    b       .worker_halt

/* tp_matmul_q8_0_range(W, x, out, K, r0, r1) — DROP-IN for matmul_q8_0_range
 * (identical ABI): out[r0..r1) = W[r0..r1) . x (quantized x in the
 * q8_xq/q8_xs globals), splitting [r0, r1) across smp_n_threads cores via
 * the generation spin-barrier.  Single core: direct tail-call.  The x
 * argument is ignored (globals hold x), matching matmul_q8_0_range.  The
 * x86 tp_matmul_q8_0 uses (W,x,out,M,K); this arm64 version keeps the
 * matmul_q8_0_range (K,r0,r1) ABI so every call site is a one-word retarget. */
.globl tp_matmul_q8_0_range
tp_matmul_q8_0_range:
    adrp    x6, smp_n_threads
    add     x6, x6, :lo12:smp_n_threads
    ldr     x6, [x6]
    cmp     x6, #1
    b.le    matmul_q8_0_range         /* single core: x0-x5 already match */
    stp     x19, x20, [sp, #-48]!
    stp     x21, x30, [sp, #16]
    stp     x22, x23, [sp, #32]
    mov     x19, x0                   /* W */
    mov     x20, x2                   /* out */
    mov     x21, x3                   /* K */
    mov     x22, x6                   /* N */
    adrp    x6, smp_W
    add     x6, x6, :lo12:smp_W
    str     x19, [x6]
    adrp    x6, smp_x
    add     x6, x6, :lo12:smp_x
    str     x1, [x6]
    adrp    x6, smp_out
    add     x6, x6, :lo12:smp_out
    str     x20, [x6]
    adrp    x6, smp_K
    add     x6, x6, :lo12:smp_K
    str     x21, [x6]
    adrp    x6, smp_r0
    add     x6, x6, :lo12:smp_r0
    str     x4, [x6]
    adrp    x6, smp_r1
    add     x6, x6, :lo12:smp_r1
    str     x5, [x6]
    dmb     ishst
    adrp    x6, smp_gen               /* broadcast: smp_gen++ ; x23 = new_gen */
    add     x6, x6, :lo12:smp_gen
    ldr     x23, [x6]
    add     x23, x23, #1
    str     x23, [x6]
    dmb     ish
    sub     x6, x5, x4                /* BSP slice (tid 0): r_mid = r0+(span+N-1)/N */
    add     x6, x6, x22
    sub     x6, x6, #1
    udiv    x6, x6, x22
    add     x6, x4, x6
    cmp     x6, x4
    b.le    .Ltp_wait
    mov     x0, x19
    adrp    x1, smp_x
    add     x1, x1, :lo12:smp_x
    ldr     x1, [x1]
    mov     x2, x20
    mov     x3, x21
    mov     x5, x6
    bl      matmul_q8_0_range         /* x4 = r0 (live) */
.Ltp_wait:
    mov     x8, #1
.Ltp_wait_tid:
    cmp     x8, x22
    b.ge    .Ltp_all_done
    adrp    x6, smp_done
    add     x6, x6, :lo12:smp_done
    lsl     x9, x8, #3
    add     x6, x6, x9
.Ltp_spin:
    ldr     x10, [x6]
    cmp     x10, x23
    b.ne    .Ltp_spin
    dmb     ish
    add     x8, x8, #1
    b       .Ltp_wait_tid
.Ltp_all_done:
    dmb     ish
    ldp     x22, x23, [sp, #32]
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

/* =====================================================================
 * round-94: 02 chat foundation — bare-metal glue letting this kernel link
 * the SHARED transformer.S + tokenizer.S (the objects 01-qwen3 links for
 * its Linux chat).  02 already proves a full token-0 prefill inline
 * (stage 7 above); the missing piece was the interactive chat — an
 * arbitrary-prompt prefill + streaming decode + multi-turn KV — which
 * transformer_forward provides once g_ctx is bound to the model.
 *
 * transformer.S calls symbols a Linux build resolves from syscalls.S /
 * threads.S, neither of which 02 links:
 *   tp_matmul_q8_0(W,x,out,M,K)  5-arg threads.S ABI.  02's own SMP matmul
 *       keeps the (W,x,out,K,r0,r1) matmul_q8_0_range ABI and was renamed
 *       tp_matmul_q8_0_range; the 5-arg entry below quantizes x into
 *       q8_xq/q8_xs, then runs the full [0,M) range through it.
 *   tp_gqa_attn(base,pos,packed,n_heads)  single-core: gqa_attn_range takes
 *       (base,pos,packed,h0,h1), so run the whole head range [0,n_heads).
 *   str_len(s)                   tokenizer.S needs it; syscalls.S absent.
 *   sys_*                        model_init's open/fstat/mmap/close/munmap/
 *       mmap_anon/write_all.  02 binds the .asmbin already in RAM and never
 *       calls model_init, so these only have to resolve at link time.
 * ===================================================================== */

/* void tp_matmul_q8_0(W x0, x x1, out x2, M x3, K x4) — 5-arg ABI */
    .globl tp_matmul_q8_0
tp_matmul_q8_0:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0                   /* W */
    mov     x20, x2                   /* out */
    mov     x21, x3                   /* M */
    mov     x22, x4                   /* K */
    mov     x0, x1                    /* x */
    mov     x1, x22                   /* K */
    bl      quantize_x_q8_0           /* -> q8_xq / q8_xs globals */
    mov     x0, x19                   /* W */
    mov     x2, x20                   /* out */
    mov     x3, x22                   /* K */
    mov     x4, xzr                   /* r0 = 0 */
    mov     x5, x21                   /* r1 = M */
    bl      tp_matmul_q8_0_range      /* x argument ignored (globals hold x) */
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

/* void tp_gqa_attn(base x0, pos x1, packed x2, n_heads x3) — single core */
    .globl tp_gqa_attn
tp_gqa_attn:
    mov     x4, x3                    /* h1 = n_heads */
    mov     x3, xzr                   /* h0 = 0 */
    b       gqa_attn_range            /* whole head range in one call */

/* uint64 str_len(const char *s x0) — tokenizer.S dependency */
    .globl str_len
str_len:
    mov     x1, xzr
.Lsl_lp:
    ldrb    w2, [x0, x1]
    cbz     w2, .Lsl_done
    add     x1, x1, #1
    b       .Lsl_lp
.Lsl_done:
    mov     x0, x1
    ret

/* model_init syscall shims.  02 binds the .asmbin straight from RAM and never
 * calls model_init, so open/fstat/mmap/munmap/close only have to resolve at
 * link time; sys_write_all is REAL (round-95 chat) — the shared tok_write_stdout
 * detokenizes generated tokens then calls it, so it must reach the UART. */
    .globl sys_openat_ro
sys_openat_ro:
    mov     x0, #-1
    ret
    .globl sys_fstat
sys_fstat:
    mov     x0, #-1
    ret
    .globl sys_mmap_file
sys_mmap_file:
    mov     x0, #-1
    ret
    .globl sys_mmap_anon
sys_mmap_anon:
    mov     x0, #-1
    ret
    .globl sys_munmap
sys_munmap:
    mov     x0, #0
    ret
    .globl sys_close
sys_close:
    mov     x0, #0
    ret
    .globl sys_write_all
sys_write_all:
    stp     x19, x20, [sp, #-16]!
    mov     x19, x1                   /* buf */
    mov     x20, xzr                  /* i */
.swa_lp:
    cmp     x20, x2
    b.ge    .swa_done
    ldrb    w1, [x19, x20]
    mov     x0, #UART0
    add     x0, x0, #0x18
.swa_txff:
    ldr     w3, [x0]               /* round-95 fix: UARTFR — wait for TX space */
    tst     w3, #0x20              /* TXFF */
    b.ne    .swa_txff
    mov     x0, #UART0
    str     w1, [x0]
    add     x20, x20, #1
    b       .swa_lp
.swa_done:
    mov     x0, x2                    /* wrote len bytes */
    ldp     x19, x20, [sp], #16
    ret

/* abuf — arena buffer allocator, mirror of transformer.S:67.  x19 = g_ctx,
 * x24 = running byte offset; stores the RELATIVE offset into the slot, the
 * relocation pass in engine_init_bare adds the arena base. */
    .macro abuf slot, sz
    add     x24, x24, #63
    bic     x24, x24, #63
    str     x24, [x19, #\slot]
    add     x24, x24, \sz
    .endm

/* ======================================================================
 * int64 engine_init_bare(void)
 * round-94: the 02 counterpart of transformer.S model_init minus the Linux
 * file I/O.  The .asmbin is already resident at MODEL_RAM_BASE (qemu
 * -device loader); this reads its header, fills every g_ctx CTX_* field,
 * and carves the activation/KV arena from the free RAM directly above the
 * model image (no mmap).  max_seq is clamped to CTX_MAX_SEQ_CAP so the KV
 * cache fits the 1 GiB virt map.  Returns 0 on success, negative on error.
 * ====================================================================== */
    .equ CTX_MAX_SEQ_CAP, 512
    .globl engine_init_bare
engine_init_bare:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #48]
    adrp    x19, g_ctx
    add     x19, x19, :lo12:g_ctx
    mov     x20, #MODEL_RAM_BASE
    ldr     x21, [x20, #HDR_FILE_SIZE]        /* model size in RAM */

    /* ---- scalar dimensions straight from the header ---- */
    ldr     w8, [x20, #HDR_DIM]
    str     x8, [x19, #CTX_DIM]
    ldr     w8, [x20, #HDR_HIDDEN_DIM]
    str     x8, [x19, #CTX_HIDDEN_DIM]
    ldr     w8, [x20, #HDR_N_LAYERS]
    str     x8, [x19, #CTX_N_LAYERS]
    ldr     w8, [x20, #HDR_N_HEADS]
    str     x8, [x19, #CTX_N_HEADS]
    ldr     w8, [x20, #HDR_N_KV_HEADS]
    str     x8, [x19, #CTX_N_KV_HEADS]
    ldr     w8, [x20, #HDR_HEAD_DIM]
    str     x8, [x19, #CTX_HEAD_DIM]
    ldr     x8, [x19, #CTX_N_HEADS]
    ldr     x9, [x19, #CTX_HEAD_DIM]
    mul     x8, x8, x9
    str     x8, [x19, #CTX_Q_DIM]
    ldr     x8, [x19, #CTX_N_KV_HEADS]
    mul     x8, x8, x9
    str     x8, [x19, #CTX_KV_DIM]
    ldr     w8, [x20, #HDR_VOCAB_SIZE]
    str     x8, [x19, #CTX_VOCAB_SIZE]
    ldr     w8, [x20, #HDR_MAX_SEQ_LEN]       /* clamp to the cap */
    mov     x9, #CTX_MAX_SEQ_CAP
    cmp     x8, x9
    b.ls    .eib_ms_ok
    mov     x8, x9
.eib_ms_ok:
    str     x8, [x19, #CTX_MAX_SEQ]
    ldr     x8, [x20, #HDR_LAYER_STRIDE]
    str     x8, [x19, #CTX_LAYER_STRIDE]
    ldr     w8, [x20, #HDR_HT_MASK]
    str     x8, [x19, #CTX_HT_MASK]
    ldr     w8, [x20, #HDR_EOS_1]
    str     x8, [x19, #CTX_EOS_1]
    ldr     w8, [x20, #HDR_EOS_2]
    str     x8, [x19, #CTX_EOS_2]
    ldr     w8, [x20, #HDR_RMS_EPS]
    str     w8, [x19, #CTX_RMS_EPS]
    ldr     w8, [x20, #HDR_ROPE_THETA]
    str     w8, [x19, #CTX_ROPE_THETA]
    stp     x20, x21, [x19, #CTX_MMAP_BASE]   /* model base + size */

    /* ---- fp16 scales (v2 checkpoint) ---- */
    ldr     w10, [x20, #HDR_FLAGS]
    tst     w10, #HDR_FLAG_FP16_SCALES
    cset    w11, ne
    ldr     w9, [x20, #HDR_VERSION]
    cmp     w9, #ASMBIN_VERSION_V2
    b.lo    .eib_fp16_done
    mov     w11, #1                           /* v2 is always fp16 scales */
.eib_fp16_done:
    str     w11, [x19, #CTX_FP16_SCALES]
    add     w12, w11, #3                      /* scale shift: 3 fp32 / 4 fp16 */
    str     w12, [x19, #CTX_SCALE_SHIFT]
    mov     x0, x11
    bl      matmul_set_fp16

    /* ---- tokenizer pointers (relative to the tokenizer section) ---- */
    ldr     x10, [x20, #HDR_OFF_TOKENIZER]
    add     x10, x10, x20                     /* tok_base */
    ldr     x8, [x10, #TOKH_OFF_B2T]
    add     x8, x8, x10
    str     x8, [x19, #CTX_B2T_PTR]
    ldr     x8, [x10, #TOKH_OFF_OFFSETS]
    add     x8, x8, x10
    str     x8, [x19, #CTX_TOK_OFFS_PTR]
    ldr     x8, [x10, #TOKH_OFF_BYTES]
    add     x8, x8, x10
    str     x8, [x19, #CTX_TOK_BYTES_PTR]
    ldr     x8, [x10, #TOKH_OFF_HT]
    add     x8, x8, x10
    str     x8, [x19, #CTX_HT_PTR]

    /* ---- model tensor pointers ---- */
    ldr     x8, [x20, #HDR_OFF_EMBED]
    add     x8, x8, x20
    str     x8, [x19, #CTX_EMB_PTR]
    ldr     x8, [x20, #HDR_OFF_LAYERS]
    add     x8, x8, x20
    str     x8, [x19, #CTX_LAYERS_PTR]
    ldr     x8, [x20, #HDR_OFF_FINAL_NORM]
    add     x8, x8, x20
    str     x8, [x19, #CTX_FINAL_NORM_PTR]

    /* ---- arena layout: same buffer sequence/sizes as model_init ---- */
    mov     x24, xzr
    ldr     x8, [x19, #CTX_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_X, x8
    abuf    CTX_BUF_XB, x8
    ldr     x8, [x19, #CTX_Q_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_Q, x8
    ldr     x8, [x19, #CTX_KV_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_K, x8
    abuf    CTX_BUF_V, x8
    ldr     x8, [x19, #CTX_Q_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_ATT_OUT, x8
    ldr     x8, [x19, #CTX_N_HEADS]
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x8, x8, x9
    lsl     x8, x8, #2
    abuf    CTX_BUF_ATT_SCR, x8
    ldr     x8, [x19, #CTX_HIDDEN_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_GATE, x8
    abuf    CTX_BUF_UP, x8
    ldr     x8, [x19, #CTX_VOCAB_SIZE]
    lsl     x8, x8, #2
    abuf    CTX_BUF_LOGITS, x8
    abuf    CTX_BUF_PROBS, x8
    ldr     x9, [x19, #CTX_HIDDEN_DIM]
    ldr     x8, [x19, #CTX_Q_DIM]
    cmp     x8, x9
    csel    x8, x8, x9, hs
    abuf    CTX_BUF_XQ, x8
    lsr     x9, x8, #3
    abuf    CTX_BUF_XS, x9
    ldr     x8, [x19, #CTX_HEAD_DIM]
    lsl     x8, x8, #2
    abuf    CTX_BUF_INV_FREQ, x8
    /* round-95 fix: compute_rope_cs REPLICATES (sin[i]+sin[i+half]) so each
       table is head_dim floats, not head_dim/2; the old head_dim*2 size
       overflowed SIN into the adjacent CTX_BUF_PROMPT and ate the tokens */
    abuf    CTX_BUF_COS, x8
    abuf    CTX_BUF_SIN, x8
    ldr     x8, =MAX_PROMPT_TOKENS * 4
    abuf    CTX_BUF_PROMPT, x8
    ldr     x8, =MAX_GEN_TOKENS * 4
    abuf    CTX_BUF_GEN, x8
    ldr     x8, [x19, #CTX_N_LAYERS]
    ldr     x9, [x19, #CTX_MAX_SEQ]
    mul     x8, x8, x9
    ldr     x9, [x19, #CTX_KV_DIM]
    mul     x8, x8, x9
    lsl     x8, x8, #2
    abuf    CTX_BUF_K_CACHE, x8
    abuf    CTX_BUF_V_CACHE, x8
    add     x24, x24, #63
    bic     x24, x24, #63
    str     x24, [x19, #CTX_ARENA_SIZE]

    /* ---- arena base = page-aligned free RAM directly above the model ---- */
    add     x22, x20, x21
    add     x22, x22, #4095
    bic     x22, x22, #4095
    ldr     x9, =0x80000000                   /* virt 1 GiB RAM top */
    add     x23, x22, x24
    cmp     x23, x9
    b.hi    .eib_oom
    str     x22, [x19, #CTX_ARENA_BASE]

    /* ---- relocate the 20 CTX_BUF_* slots (relative -> absolute) ---- */
    add     x9, x19, #CTX_BUF_X
    add     x10, x19, #CTX_BUF_PROBS + 8
.eib_reloc:
    ldr     x11, [x9]
    add     x11, x11, x22
    str     x11, [x9]
    add     x9, x9, #8
    cmp     x9, x10
    b.ne    .eib_reloc

    /* ---- precompute RoPE inverse frequencies (forward needs them) ---- */
    ldr     s0, [x19, #CTX_ROPE_THETA]
    ldr     x0, [x19, #CTX_BUF_INV_FREQ]
    ldr     x1, [x19, #CTX_HEAD_DIM]
    bl      init_rope_freqs

    mov     x0, xzr
    b       .eib_ret
.eib_oom:
    mov     x0, #-4
.eib_ret:
    ldp     x29, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

.section .data
    .align 4
sec_go:     .quad 0                   /* primary->secondary: CPU_ON done, print now */
sec_done:   .quad 0                   /* secondary->primary: banner printed */
    .align 4
/* SMP matmul pool (round-92): generation-broadcast spin-barrier.  The BSP
 * (tp_matmul_q8_0_range) writes smp_gen + the job; each AP writes ONLY its own
 * smp_done[tid] slot — single-writer flags, so dmb barriers suffice and no
 * atomics are needed.  smp_done holds 8 slots (Pi 4 = 4 cores). */
smp_gen:      .quad 0                 /* generation counter (BSP increments) */
smp_n_threads:.quad 1                 /* online cores incl. BSP (BSP sets after CPU_ON) */
smp_stop:     .quad 0                 /* halt flag */
smp_W:        .quad 0                 /* job: weight base */
smp_x:        .quad 0                 /* job: x (ignored; quantized x lives in q8_xq/q8_xs) */
smp_out:      .quad 0                 /* job: output */
smp_K:        .quad 0                 /* job: K (cols) */
smp_r0:       .quad 0                 /* job: full row range [smp_r0, smp_r1) */
smp_r1:       .quad 0
smp_done:     .space 64               /* 8 x per-tid done-generation slots */
.align 6
.align 2
k_inv_sqrt_hd: .word 0x3DB504F3           /* f32(1/sqrt(128)) — phase-1 parity */
    .align 6                              /* the 4-byte insert above pushed every later
                                             .data object off its 64B alignment: k_ones
                                             reached ldr q with addr%16==4 — an
                                             alignment fault with FAR below the image
                                             (k_ones is .data, far from bss), which read
                                             as a mystery. Realign before the vectors. */

k_rope_gold:
    .byte 0,0,0,0,0,0,240,63,112,134,69,142,117,201,233,63
    .byte 15,198,199,252,187,199,228,63,20,166,242,200,221,190,224,63
    .byte 81,13,196,84,19,253,218,63,147,239,241,224,159,191,213,63
    .byte 27,24,76,113,160,134,209,63,206,101,226,180,6,63,204,63
    .byte 99,165,118,227,16,195,198,63,82,60,50,18,178,87,194,63
    .byte 9,59,211,173,250,143,189,63,188,140,60,208,152,210,183,63
    .byte 224,74,116,182,129,50,179,63,99,250,161,54,162,240,174,63
    .byte 160,213,245,222,199,238,168,63,141,16,133,149,131,23,164,63
    .byte 114,58,160,78,220,48,160,63,26,21,185,255,52,24,154,63
    .byte 177,190,52,81,49,7,149,63,23,52,1,245,0,242,144,63
    .byte 149,42,44,43,126,79,139,63,243,16,75,54,10,2,134,63
    .byte 172,226,221,163,37,188,129,63,75,98,107,182,72,149,124,63
    .byte 9,35,36,128,147,8,119,63,72,129,92,184,181,143,114,63
    .byte 170,124,217,170,65,234,109,63,30,171,115,159,88,27,104,63
    .byte 10,172,101,144,33,109,99,63,171,61,7,34,30,79,95,63
    .byte 0,174,84,132,235,58,89,63,159,189,82,198,222,84,84,63
    .byte 252,169,241,210,77,98,80,63,74,80,204,235,228,103,74,63
    .byte 129,30,100,111,104,71,69,63,31,215,178,74,192,37,65,63
    .byte 119,134,233,176,228,162,59,63,128,178,32,93,63,69,54,63
    .byte 62,219,245,70,78,242,49,63,105,112,172,33,146,236,44,63
    .byte 236,40,193,97,234,78,39,63,145,180,190,108,100,200,34,63
    .byte 71,138,226,87,156,69,30,63,206,79,203,151,246,100,24,63
    .byte 105,236,26,113,116,168,19,63,193,227,38,150,186,174,15,63
    .byte 11,237,3,173,247,135,9,63,184,53,134,85,245,146,4,63
    .byte 189,225,155,84,86,148,0,63,222,74,222,48,136,184,250,62
    .byte 42,123,31,167,99,136,245,62,77,180,234,166,29,90,241,62
    .byte 87,160,147,230,73,247,235,62,195,238,207,192,65,137,230,62
    .byte 188,2,176,77,28,41,226,62,127,180,13,27,230,68,221,62
    .byte 115,76,135,16,24,150,215,62,8,202,182,57,192,1,211,62
    .byte 45,107,210,254,13,162,206,62,152,213,177,95,117,175,200,62
    .byte 96,100,73,123,124,228,195,62,210,254,15,130,189,7,192,62
    .byte 28,8,15,31,239,213,185,62,249,148,78,127,201,209,180,62
    .align 6
k_ones:
    .rept 1024
    .word 0x3F800000                      /* 1.0f x 1024 */
    .endr
    .section .bss
.align 6
g_chat_pos:  .space 8                 /* round-95: chat KV position */
g_line_buf:  .space 4096              /* round-95: chat input line */
.align 6
k_out:
    .space 4096
k_buf1:
    .space 4096
k_buf2:
    .space 4096
k_buf3:
    .space 256
k_buf4:
    .space 8192
k_buf5:
    .space 4096
k_buf6:
    .space 4096
k_buf7:
    .space 12288
k_buf8:
    .space 12288
k_ramp:
    .space 8192
k_att:
    .space 8192
k_kc:
    .space 229376
k_vc:
    .space 229376
k_smh:
    .space 1024
k_att2:
    .space 8192
k_logits:
    .space 607744
k_buf9:
    .space 4096
k_sm:
    .space 8
k_invf:
    .space 512
    .align 4                            /* ldr q needs 16B — SCTLR.M enables the
                                           alignment check once the (correct)
                                           tables stop papering over faults */
k_cos:
    .space 4096
    .align 4
k_sin:
    .space 4096
    .align 4
sec_stack:
    .space 4096                        /* secondary CPU stack (PSCI CPU_ON) */
    .section .rodata
msg_banner:    .asciz "ARM64 bare-metal Qwen3 OS (Phase 2)\n"
msg_banner2:    .asciz "boot ok, MMU + GIC + timer IRQs on\n"
msg_psci_probe: .asciz "[dbg] PSCI HVC version="
msg_cpu_on:     .asciz "[dbg] PSCI CPU_ON status="
msg_sec_online: .asciz "SECONDARY ONLINE (EL"
msg_sec_el_close: .asciz ")\n"
msg_ok:        .asciz "[ok] model header parsed\n"
msg_nl:        .asciz "\n"
msg_prompt:    .asciz "> "
msg_echo_help: .asciz "(bare-metal REPL — echoing back; Ctrl-A then X to quit)\n"
msg_quit:     .asciz "bye\n"
msg_diag:     .asciz "\n"
msg_uptime:    .asciz "[info] uptime= "

msg_ms:        .asciz " ms\n"
msg_dim:       .asciz "[info] dim= "
msg_bad_hdr:    .asciz "[ERR] model header invalid/missing\n"
msg_bad_ver:    .asciz "[ERR] unsupported model version\n"
msg_bad_mul32: .asciz "[ERR] dim not multiple of 32\n"
msg_bad_flags: .asciz "[ERR] missing tied-emb or QK-norm flag\n"
msg_bad_ht:    .asciz "[ERR] HT_MASK mismatch\n"
msg_gic0:      .asciz "[dbg] gic init...\n"
msg_curlel:    .asciz "[dbg] running at EL"
msg_gic1:      .asciz "[dbg] gic init done, waiting...\n"
msg_gic:       .asciz "[info] gic timer irqs= "
msg_t1ok:      .asciz " tok1-hf [ok]\n"
msg_tp1:       .asciz " qw=0x"
msg_tp1b:      .asciz " q1=0x"
msg_tp2:       .asciz " att1=0x"
msg_tp3:       .asciz " k1=0x"
msg_tp4:       .asciz " v1=0x"
.globl msg_elr
msg_elr:       .asciz " ELR="
msg_kern:      .asciz "[test] shared kernels @EL1 (rmsnorm-eps, dot): "
msg_kern_err:  .asciz "[ERR]\n"
msg_rms_ok:    .asciz "rmsnorm+eps "
msg_dot_ok:    .asciz "dot [ok]"
msg_rms_lbl:   .asciz "  rms out0 bits: "
msg_tens:      .asciz "[test] model tensor walk @EL1: "
msg_dot_lbl:   .asciz "  dot bits: "
msg_tens_ok:   .asciz "sections-fit, embed-rotsum, norm0 [ok]\n"
msg_stg1:      .asciz "[test] prefill stage1 @EL1 (dequant embed, rmsnorm): "
msg_stg1_ok:   .asciz "h0+normed [ok]\n"
msg_stg2:      .asciz "[test] prefill stage2 @EL1 (quant x, q_proj x16): "
msg_stg2_ok:   .asciz "qkv [ok]"
msg_stg3:      .asciz "[test] prefill stage3 @EL1 (rope, cs@0, full qkv): "
msg_stg3_ok:   .asciz "rope cs q k v [ok]"
msg_stg3_err:  .asciz "[ERR] stage3 (actual/golden "
msg_stg4:      .asciz "[test] prefill stage4 @EL1 (rope-id@pos0, gate, up): "
msg_s4a:       .asciz "identity "
msg_stg4_ok:   .asciz "gate up [ok]"
msg_s5b:       .asciz "o_proj "
msg_s6b:       .asciz "silu "
msg_s6c:       .asciz "down "
msg_stg6_ok:   .asciz "h2 [ok]"
msg_stg7:      .asciz "[test] full prefill @EL1 (28 layers + logits): "
msg_dot:       .asciz "."
msg_stg7_lerr: .asciz "[ERR] stage7 layer "
msg_hfok:      .asciz " hf"
msg_tok:       .asciz " argmax="
msg_engine_ok: .asciz "ENGINE-OK"
msg_engine_err:.asciz "ENGINE-INIT-ERR"
cmd_quit:        .asciz "/quit"
cmd_quit_bare:   .asciz "quit"
cmd_exit:        .asciz "exit"
cmd_clear:       .asciz "/clear"
cmd_clear_bare:  .asciz "clear"
msg_chat_help:   .asciz "Interactive chat: /clear resets, /quit or Ctrl-A X exits\n"
msg_chat_prompt: .asciz "\nasm-llm chat> "
msg_chat_cleared:.asciz "[chat] history cleared\n"
msg_ctx_full:    .asciz "[chat] context full, resetting KV-cache\n"
    .globl msg_dbg_x19
msg_dbg_x19:     .asciz " x19="
    .globl msg_dbg_x20
msg_dbg_x20:     .asciz " x20="
    .globl msg_dbg_x21
msg_dbg_x21:     .asciz " x21="
    .globl msg_dbg_x0
msg_dbg_x0:      .asciz " x0="
    .globl msg_dbg_x22
msg_dbg_x22:     .asciz " x22="
    .globl msg_dbg_x30
msg_dbg_x30:     .asciz " x30="
    .globl msg_dbg_x29
msg_dbg_x29:     .asciz " x29="
    .globl msg_dbg_xsp
msg_dbg_xsp:     .asciz " xsp="
    .globl msg_dbg_cur
msg_dbg_cur:     .asciz " cur="
    .globl msg_dbg_spsel
msg_dbg_spsel:   .asciz " spsel="
    .globl msg_dbg_spsr
msg_dbg_spsr:    .asciz " spsr="
msg_stg7_err:  .asciz "[ERR] stage7 final/hf/logits"
.align 2
k_layer_gold2:                        /* position-1 per-layer h rotsums (prefill2.py tok1) */
    .word 0xd31806af
    .word 0x939e8873
    .word 0x9a487da3
    .word 0x67d3bc36
    .word 0x668ac4d8
    .word 0x25c83970
    .word 0x3bf643fd
    .word 0x6658ff86
    .word 0x727f4619
    .word 0x91118d0b
    .word 0x5fcf9207
    .word 0xfdbaa9f1
    .word 0xe2cf37c9
    .word 0xc0764923
    .word 0x33ce5197
    .word 0x0d3eae59
    .word 0xf9351e71
    .word 0x8f67a144
    .word 0x97f2c078
    .word 0xc5979973
    .word 0x718482f6
    .word 0x8f6fb75f
    .word 0xd359f6ea
    .word 0x3282ff89
    .word 0xc0682095
    .word 0x86f3a3a9
    .word 0xc974ff25
    .word 0x7b9a6ce0

k_layer_gold:
    .word 0xA376C071, 0xA2F2FC93, 0xABE06AF1, 0x050287DE
    .word 0x105FCAA2, 0xC971793C, 0xFAF64C76, 0xD110A106
    .word 0xB5770332, 0x5BCB35FB, 0xB9764CF1, 0x686B8B6A
    .word 0x5E3B716E, 0x62DD603B, 0x4852A52E, 0xC7EB5E28
    .word 0x2BF59A84, 0x5AE26EC9, 0x527B625E, 0x4AE85136
    .word 0xF3676616, 0xB71BBCDD, 0x891CD511, 0x5ED41660
    .word 0xCFDC1A0A, 0xFCEAA04F, 0x2EE6AB99, 0x81C11E15

msg_stg6_err:  .asciz "[ERR] stage6 (actual/golden "
msg_stg4_err:  .asciz "[ERR] stage4 (actual/golden "
msg_stg5_ok:   .asciz "resid [ok]"
msg_stg6:      .asciz "[test] mlp@0 @EL1 (postnorm, silu, down, resid): "
msg_s6a:       .asciz "pn "
msg_stg5_err:  .asciz "[ERR] stage5 (actual/golden "
msg_stg5:      .asciz "[test] attention@0 @EL1 (softmax1, gqa, o_proj, resid): "
msg_s5a:       .asciz "sm "
msg_stg2_err:  .asciz "[ERR] stage2"
msg_qkv_lbl:   .asciz " (actual "
msg_stg1_err:  .asciz "[ERR] stage1\n"
msg_s1f1:      .asciz "[ERR] h0\n"
msg_s1f2:      .asciz "[ERR] normed\n"
msg_s1a:       .asciz "  actual h0 rotsum: "
msg_tens_err:  .asciz "[ERR] tensor walk\n"
msg_sp:        .asciz " "
msg_panic:    .asciz "[PANIC] ESR= "
msg_far:      .asciz " FAR= "
