/* ======================================================================
 * 06 Zero-App Ephemeral OS — arm64 kernel (MILESTONE 2).
 *
 * kernel_main: real init replacing the milestone-1 stub — GIC-400 init +
 * ARM architected timer read + boot banner over PL011 UART.
 *
 * Helpers LIFTED from 02-baremetal-os/arm64/kernel.S (lift-don't-derive,
 * RETRO #50 / FACTS #51): write_cstr lives in boot.S (globl); print_u64 /
 * timer_ns / gic_init adapted from 02 kernel.S:119 / :100 / :228.
 *
 * Deferred to milestone 3: GIC IRQ unmask (DAIFClr) + irq_handler + timer
 * IRQ arm (06 boot.S vectors all panic yet); framebuffer (Bochs VGA ->
 * virtio-gpu/pl111); PS/2; sandbox stage-1 page tables; zapp_ai (MiniCPM5
 * -2B + SMP).  x86 src/kernel.asm:1338 lines ports incrementally.
 * ====================================================================== */
.equ UART0,           0x09000000     /* qemu virt PL011 */
/* ----- GIC-400 (qemu virt): distributor + CPU interface ----- */
.equ GICD,            0x08000000
.equ GICC,            0x08010000
.equ GICD_CTLR,       0x000
.equ GICD_IGROUPR,    0x080
.equ GICD_ISENABLER,  0x100
.equ GICD_IPRIORITYR, 0x400
.equ GICD_ITARGETSR,  0x800
.equ GICC_CTLR,       0x000
.equ GICC_PMR,        0x004
.equ IRQ_TIMER_EL1V,  27             /* ARM NS-EL1 VIRT timer PPI (virt DT) */

.globl kernel_main
.section .text
kernel_main:
    /* 1. GIC-400 init (distributor + CPU interface).  IRQ unmask + timer
     *    arm deferred to milestone 3 (06 boot.S vectors all panic yet). */
    bl      gic_init

    /* 2. boot banner */
    adrp    x0, msg_km
    add     x0, x0, :lo12:msg_km
    bl      write_cstr

    /* 3. real hardware access: ARM architected timer frequency */
    adrp    x0, msg_freq
    add     x0, x0, :lo12:msg_freq
    bl      write_cstr
    mrs     x0, CNTFRQ_EL0
    bl      print_u64
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr

    /* 4. elapsed ns since counter reset (CNTPCT * 1e9 / CNTFRQ) */
    adrp    x0, msg_elapsed
    add     x0, x0, :lo12:msg_elapsed
    bl      write_cstr
    bl      timer_ns
    bl      print_u64
    adrp    x0, msg_nl
    add     x0, x0, :lo12:msg_nl
    bl      write_cstr

    b       .                        /* halt (apps/LLM come later) */

/* ======================================================================
 * Lifted from 02-baremetal-os/arm64/kernel.S
 * ====================================================================== */

/* gic_init (02 :228) — distributor + CPU interface; IRQ27/33 configured.
 * 02's CNTV arm + DAIFClr unmask deferred (milestone 3, with irq_handler). */
gic_init:
    ldr     x19, =GICD
    mov     w0, #1
    str     w0, [x19, #GICD_CTLR]         /* enable distributor */
    ldr     w0, [x19, #GICD_IGROUPR]
    bic     w0, w0, #0x08000000           /* irq27 -> group 0 */
    str     w0, [x19, #GICD_IGROUPR]
    mov     w0, #0x20
    strb    w0, [x19, #GICD_IPRIORITYR + IRQ_TIMER_EL1V]
    mov     w0, #1
    strb    w0, [x19, #GICD_ITARGETSR + IRQ_TIMER_EL1V]
    mov     w0, #1
    lsl     w0, w0, #27
    str     w0, [x19, #GICD_ISENABLER]    /* enable IRQ27 (timer) */
    mov     w0, #1
    lsl     w0, w0, #1
    str     w0, [x19, #GICD_ISENABLER + 4]/* enable IRQ33 (uart0 SPI) */
    ldr     w0, [x19, #GICD_IGROUPR + 4]
    bic     w0, w0, #2
    str     w0, [x19, #GICD_IGROUPR + 4]
    mov     w0, #0x20
    strb    w0, [x19, #GICD_IPRIORITYR + 33]
    mov     w0, #1
    strb    w0, [x19, #GICD_ITARGETSR + 33]
    ldr     x19, =GICC
    mov     w0, #1
    str     w0, [x19, #GICC_CTLR]         /* enable CPU interface */
    mov     w0, #0x80
    str     w0, [x19, #GICC_PMR]          /* priority mask */
    ret

/* timer_ns (02 :100): nanoseconds since counter reset */
timer_ns:
    mrs     x0, CNTPCT_EL0
    mrs     x1, CNTFRQ_EL0
    ldr     x2, =1000000000
    mul     x0, x0, x2
    udiv    x0, x0, x1
    ret

/* print_u64 (02 :119 print_u64_raw): decimal MSB-first via stack buffer */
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

.section .rodata
msg_km:      .asciz "ZERO-APP-OS ARM64 kernel_main (milestone 2: GIC-400 + architected timer)\n"
msg_freq:    .asciz "CNTFRQ = "
msg_elapsed: .asciz "elapsed ns = "
msg_nl:      .asciz "\n"
