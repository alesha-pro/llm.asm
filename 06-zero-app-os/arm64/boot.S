/* ======================================================================
 * 06 Zero-App Ephemeral OS — arm64 bare-metal boot (MILESTONE 1).
 *
 * qemu -M virt -kernel loads the flat image at 0x40080000 and enters at
 * _start (x0 = 0; ARM64 has no Multiboot magic).  Adapted from
 * 02-baremetal-os/arm64/boot.S.
 *
 * This milestone boots to a kernel_main STUB that prints a banner and
 * halts.  The real entry — src/kernel.asm (1338 lines: LLM inference,
 * runtime x86-64 app codegen, drivers, SMP) — ports in later milestones
 * and replaces the stub.  MMU is left OFF here (physical addressing);
 * 02's identity-mapped MMU-on boot lands with the kernel port.
 * ====================================================================== */
.globl _start
.equ    UART0, 0x09000000          /* qemu virt PL011 */
.section .text

/* ----- EL1 exception vectors (16 slots x 128B); all panic for now ----- */
.align 11
vector_table:
    .macro Vec off
    .org  vector_table + \off
    b     .panic
    .endm
    Vec   0x000
    Vec   0x080
    Vec   0x100
    Vec   0x180
    Vec   0x200
    Vec   0x280
    Vec   0x300
    Vec   0x380
    Vec   0x400
    Vec   0x480
    Vec   0x500
    Vec   0x580
    Vec   0x600
    Vec   0x680
    Vec   0x700
    Vec   0x780

.panic:
    adrp x0, msg_panic
    add  x0, x0, :lo12:msg_panic
    bl   write_cstr
    b    .panic

_start:
    /* stack (top of the .bss reserve below) */
    ldr  x1, =stack_end
    mov  sp, x1

    /* zero .bss */
    ldr  x0, =bss_start
    ldr  x1, =bss_end
    mov  x2, #0
.bss_loop:
    cmp  x0, x1
    b.ge .bss_done
    str  x2, [x0], #8
    b    .bss_loop
.bss_done:

    /* --- PL011 UART0 init: CR = UARTEN | UOE (04's pattern; qemu ignores
     * baud).  Without this TXFF stays set and the serial never emits. --- */
    ldr  x0, =UART0
    str  xzr, [x0, #0x30]            /* CR: disable first */
    mov  w1, #0x301                  /* UARTEN | UOE */
    str  w1, [x0, #0x30]

    /* EL1 vector base */
    adrp x0, vector_table
    add  x0, x0, :lo12:vector_table
    msr  VBAR_EL1, x0

    /* hand off to the kernel (milestone-1 stub) */
    bl   kernel_main
    b    .                          /* unreachable until the kernel halts */

/* ======================================================================
 * kernel_main — MILESTONE-1 STUB.  The real entry (port of src/kernel.asm)
 * replaces this later.  Prints a banner, then halts.
 * ====================================================================== */
.globl kernel_main
kernel_main:
    adrp x0, msg_boot
    add  x0, x0, :lo12:msg_boot
    bl   write_cstr
    b    .                          /* halt */

/* ----- PL011 UART0 @ 0x09000000 (qemu virt) -----
 * write_cstr: 02-baremetal's proven pattern — indexed load + callee-saved
 * x19/x20 (NO post-index writeback: that burned milestone-1 via the w0/x0
 * aliasing, RETRO R3), x0 hoisted to the UART base, no TXFF poll (qemu DR
 * absorbs at boot rates; 02 prints its whole golden suite this way). */
write_cstr:                          /* x0 = NUL-terminated string */
    stp  x19, x20, [sp, #-16]!
    mov  x19, x0                     /* x19 = string pointer */
    mov  x20, #0                     /* x20 = index */
    mov  x0, #UART0                  /* UART base (x0 free once ptr saved) */
.wcs_loop:
    ldrb w1, [x19, x20]
    cbz  w1, .wcs_done
    str  w1, [x0]
    add  x20, x20, #1
    b    .wcs_loop
.wcs_done:
    ldp  x19, x20, [sp], #16
    ret

.section .rodata
msg_boot:
    .asciz "ZERO-APP-OS ARM64 BOOT — milestone 1: kernel_main reached (MMU off)\n"
msg_panic:
    .asciz "PANIC (06 arm64 boot)\n"

.section .bss
.align 4
stack_start:
    .space 65536                     /* 64 KiB boot stack */
stack_end:
