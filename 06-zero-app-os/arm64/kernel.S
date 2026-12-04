/* ======================================================================
 * 06 Zero-App Ephemeral OS — arm64 kernel (MILESTONE 3).
 *
 * kernel_main: GIC-400 + ARM architected-timer interrupt — the FIRST real
 * IRQ.  gic_init arms the EL1 virtual timer (PPI 27) + unmasks DAIF.I; the
 * vector table (boot.S @0x280) routes IRQ to irq_handler, which counts timer
 * IRQs + re-arms (ENABLE pulse) + EOIs.  kernel_main waits for 100 IRQs
 * (~1 s) and prints count + elapsed ticks — proving the handler runs
 * repeatedly with NO IRQ storm.
 *
 * Lifted from 02-baremetal-os/arm64/kernel.S (lift-don't-derive, RETRO #50 /
 * FACTS #51): irq_handler (:162, full caller-saved GPR save — engine kernels
 * are leaf-hot so an IRQ can land between any two of their instructions), the
 * re-arm PULSE (:196), gic_init (:228).  Adapted: period freq/100 (~10 ms vs
 * 02's 1 s) for a snappy 100-IRQ demo; handler counts the timer PPI only
 * (uart RX SPI 33 deferred to the input milestone).
 * ====================================================================== */
.equ UART0,           0x09000000
.equ GICD,            0x08000000
.equ GICC,            0x08010000
.equ GICD_CTLR,       0x000
.equ GICD_IGROUPR,    0x080
.equ GICD_ISENABLER,  0x100
.equ GICD_IPRIORITYR, 0x400
.equ GICD_ITARGETSR,  0x800
.equ GICC_CTLR,       0x000
.equ GICC_PMR,        0x004
.equ GICC_IAR,        0x00C
.equ GICC_EOIR,       0x010
.equ IRQ_TIMER_EL1V,  27

.globl kernel_main
.section .text
kernel_main:
    bl      gic_init                       /* GIC + arm timer PPI27 + unmask IRQ */
    adrp    x0, msg_km3
    add     x0, x0, :lo12:msg_km3
    bl      write_cstr

    /* FB test (m4b): clear the app drawing FB (g_fb160_buf, 160x120x32) and
     * read back first+last pixel — verifies the framebuffer write path on
     * ARM64.  No Bochs VBE LFB here (that is x86); this is the RAM app FB. */
    ldr   w0, =0x13579BDF
    bl    fb_clear
    ldr   x1, =g_fb160_buf
    ldr   w2, [x1]                    /* pixel[0] */
    ldr   x4, =(g_fb160_buf + 76796)
    ldr   w3, [x4]                    /* pixel[19199] (last) */
    ldr   w5, =0x13579BDF
    cmp   w2, w5
    b.ne  .fb_fail
    cmp   w3, w5
    b.ne  .fb_fail
    adrp  x0, msg_fb_ok
    add   x0, x0, :lo12:msg_fb_ok
    bl    write_cstr
    b     .fb_done
.fb_fail:
    adrp  x0, msg_fb_fail
    add   x0, x0, :lo12:msg_fb_fail
    bl    write_cstr
.fb_done:
    mrs     x19, CNTPCT_EL0                /* baseline.  x19/x21 are callee-saved
                                            * and irq_handler saves only x0-x18
                                            * +x30, so they survive an IRQ. */
.km_wait:
    ldr     x0, =g_timer_irqs
    ldr     x1, [x0]
    cmp     x1, #100                       /* ~1 s of timer IRQs at 10 ms */
    b.lt    .km_wait
    mrs     x21, CNTPCT_EL0
    sub     x21, x21, x19                  /* elapsed ticks (no-storm proof) */
    adrp    x0, msg_irq
    add     x0, x0, :lo12:msg_irq
    bl      write_cstr
    ldr     x0, =g_timer_irqs
    ldr     x0, [x0]
    bl      print_u64
    adrp    x0, msg_fired
    add     x0, x0, :lo12:msg_fired
    bl      write_cstr
    mov     x0, x21
    bl      print_u64
    adrp    x0, msg_ticks
    add     x0, x0, :lo12:msg_ticks
    bl      write_cstr
    b       .                              /* halt */

/* irq_handler (02 :162) — EL1 IRQ vector (boot.S @0x280).  Save EVERY
 * caller-saved GPR, ack the GIC, count the timer PPI, re-arm with the ENABLE
 * pulse, EOI, restore, eret. */
.globl irq_handler
irq_handler:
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
    ldr     w0, [x0, #GICC_IAR]            /* acknowledge + fetch id */
    mov     w2, w0                         /* keep id for EOI */
    cmp     w0, #1020                      /* spurious? */
    b.eq    .irq_eoi
    cmp     w0, #IRQ_TIMER_EL1V            /* only the timer PPI (27) */
    b.ne    .irq_eoi
    ldr     x0, =g_timer_irqs
    ldr     x1, [x0]
    add     x1, x1, #1
    str     x1, [x0]
    /* re-arm PULSE: PPI is LEVEL = CTL.ENABLE AND CTL.ISTATUS; ISTATUS latches
     * at match and moving CVAL does NOT clear it, so pulse ENABLE off (clears
     * the line) then on with a fresh compare — else EOI re-pends = storm. */
    mov     w0, wzr
    msr     CNTV_CTL_EL0, x0               /* disable -> line low */
    mrs     x0, CNTVCT_EL0
    mrs     x1, CNTFRQ_EL0
    mov     w3, #100
    udiv    x1, x1, x3                     /* period = freq/100 (~10 ms) */
    add     x0, x0, x1
    msr     CNTV_CVAL_EL0, x0
    mov     w0, #1
    msr     CNTV_CTL_EL0, x0               /* enable, fresh compare */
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

/* gic_init (02 :228) — GIC-400 dist + CPU interface for the EL1-virt timer
 * PPI 27, arm CNTV, unmask DAIF.I.  (02's uart RX SPI 33 deferred.) */
gic_init:
    ldr     x19, =GICD
    mov     w0, #1
    str     w0, [x19, #GICD_CTLR]          /* enable distributor */
    ldr     w0, [x19, #GICD_IGROUPR]
    bic     w0, w0, #0x08000000            /* irq27 -> group 0 */
    str     w0, [x19, #GICD_IGROUPR]
    mov     w0, #0x20
    strb    w0, [x19, #GICD_IPRIORITYR + IRQ_TIMER_EL1V]
    mov     w0, #1
    strb    w0, [x19, #GICD_ITARGETSR + IRQ_TIMER_EL1V]
    mov     w0, #1
    lsl     w0, w0, #27
    str     w0, [x19, #GICD_ISENABLER]     /* enable IRQ27 */
    ldr     x19, =GICC
    mov     w0, #1
    str     w0, [x19, #GICC_CTLR]          /* enable CPU interface */
    mov     w0, #0x80
    str     w0, [x19, #GICC_PMR]           /* priority mask */
    mrs     x0, CNTVCT_EL0
    mrs     x1, CNTFRQ_EL0
    mov     w2, #100
    udiv    x1, x1, x2                     /* period = freq/100 */
    add     x0, x0, x1
    msr     CNTV_CVAL_EL0, x0
    mov     w0, #1
    msr     CNTV_CTL_EL0, x0               /* ENABLE, IMASK=0 */
    msr     DAIFClr, #2                    /* unmask IRQ */
    ret

/* fb_clear(x0=color) — clear the app drawing framebuffer (g_fb160_buf,
 * 160x120x32bpp) to a solid color.  ARM64 has no rep stosd: a 4-byte store
 * loop over 19200 px.  Generalizes to the 1024x736 LFB app region. */
.globl fb_clear
fb_clear:
    ldr   x1, =g_fb160_buf
    mov   w2, w0                          /* color */
    ldr   x3, =19200                      /* 160*120 */
.fb_clear_loop:
    str   w2, [x1], #4
    subs  x3, x3, #1
    b.ne  .fb_clear_loop
    ret

/* timer_ns (02 :100) — kept for later milestones (timestamping). */
.globl timer_ns
timer_ns:
    mrs     x0, CNTPCT_EL0
    mrs     x1, CNTFRQ_EL0
    ldr     x2, =1000000000
    mul     x0, x0, x2
    udiv    x0, x0, x1
    ret

/* print_u64 (02 :119 print_u64_raw) — decimal MSB-first via stack buffer. */
print_u64:
    sub     sp, sp, #32
    mov     x20, x0
    mov     x1, #10
    mov     w8, #0
1:  mov     x0, x20
    udiv    x2, x0, x1
    mul     x3, x2, x1
    sub     x3, x20, x3
    add     x4, sp, w8
    strb    w3, [x4]
    add     w8, w8, #1
    mov     x20, x2
    cmp     x20, #0
    b.ne    1b
2:  cmp     w8, #0
    b.eq    3f
    sub     w8, w8, #1
    add     x4, sp, w8
    ldrb    w3, [x4]
    add     w3, w3, #'0'
    mov     x0, #UART0
    str     w3, [x0]
    b       2b
3:  add     sp, sp, #32
    ret

.section .bss
.align 3
g_timer_irqs:
    .space 8                               /* timer IRQ counter (boot zeroes .bss) */

.align 4
g_fb160_buf:
    .space 76800                          /* app drawing FB 160x120x32bpp (m4b) */

.section .rodata
msg_km3:   .asciz "ZERO-APP-OS ARM64 kernel_main (milestone 3: GIC timer PPI 27 - first interrupts)\n"
msg_irq:   .asciz "timer IRQ count = "
msg_fired: .asciz ", elapsed = "
msg_ticks: .asciz " ticks\n"
msg_fb_ok:   .asciz "FB clear OK (g_fb160_buf 160x120, first+last px verified)\n"
msg_fb_fail: .asciz "FB FAIL (pixel mismatch)\n"
