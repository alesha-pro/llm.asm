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
 *     carve-out) for the attention/FFN body
 * ========================================================================= */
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


/* ----- serial helpers (caller keeps x9-x12, x20-x23) ----- */
.globl write_cstr_raw
.globl msg_panic
.globl msg_far
.globl msg_nl
write_cstr_raw:
    mov     x19, x0
    mov     x20, #0
.w_loop:
    ldrb    w1, [x19, x20]
    cbz     w1, .w_done
    mov     x0, #UART0
    str     w1, [x0]
    add     x20, x20, #1
    b       .w_loop
.w_done:
    mov     x0, x19
    ret



/* ----- UART input ----- */
/* read_char: polls UART data register, returns next char in w0 (0 = no input) */
.globl read_char
read_char:
    mov     x0, #UART0
    ldr     w0, [x0]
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
.globl timer_ms
timer_ms:
    bl      timer_ns
    ldr     x1, =1000000
    udiv    x0, x0, x1
    ret

/* ----- decimal print of a 64-bit value (small values): MSB-first via stack buffer ----- */
.globl print_u64_raw
print_u64_raw:
    /* MSB-first decimal via stack buffer (16 bytes) */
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
    str     w3, [x0]
    b       .print_loop
.print_done:
    add     sp, sp, #32
    ret

.bss
    .align 3
g_timer_irqs: .space 8
g_dbg1:         .space 64
g_dbg2:         .space 8
    .text

/* ======================================================================
 * irq_handler — EL1 IRQ vector (see boot.S vector table @0x280).
 * Ack the GIC, count timer PPIs, re-arm +1 s, EOI. Minimal save/restore.
 * ====================================================================== */
.globl irq_handler
irq_handler:
    sub     sp, sp, #32
    stp     x0, x1, [sp]
    stp     x2, x30, [sp, #16]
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
    ldp     x2, x30, [sp, #16]
    add     sp, sp, #32
    eret

/* ======================================================================
 * gic_init — GICv2 dist+cpu for the single EL1-virt timer PPI (27),
 * arm CNTV_CTL_EL0, then unmask IRQ at DAIF.
 * ====================================================================== */
gic_init:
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
    ret

/* Wait up to ~5 s for the first timer IRQ; returns tick count in x0 */
gic_wait_ticks:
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
    bl      matmul_q8_0_range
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

    /* REPL: echo + Ctrl-A X quit */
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

.section .data
.align 6
k_ones:
    .rept 1024
    .word 0x3F800000                      /* 1.0f x 1024 */
    .endr
    .section .bss
.align 6
k_out:
    .space 4096
k_buf1:
    .space 4096
k_buf2:
    .space 4096
k_buf3:
    .space 256
    .section .rodata
msg_banner:    .asciz "ARM64 bare-metal Qwen3 OS (Phase 2)\n"
msg_banner2:    .asciz "boot ok, MMU + GIC + timer IRQs on, no SMP yet\n"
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
