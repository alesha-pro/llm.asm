/* ======================================================================
 * Hardware-boot trampoline: runs on reset, no MMU, no bootloader.
 * QEMU virt -kernel loads the image at 0x40080000 and enters at _start.
 * qemu-system-aarch64 -M virt passes no magic to a flat image (x0 = 0).
 * ====================================================================== */
.globl _start
.section .text

/* ----- stack: 64 KiB, top-down ----- */
.section .bss
    .align 16
stack_start:
    .fill   0x10000, 1, 0
stack_end:
    .section .text

_start:
    /* stack */
    ldr     x1, =stack_end
    mov     sp, x1

    /* zero .bss */
    ldr     x0, =bss_start
    ldr     x1, =bss_end
    mov     x2, #0
.bss_loop:
    cmp     x0, x1
    b.ge    1f
    str     x2, [x0], #8
    b       .bss_loop
1:

    /* kernel handoff */
    bl      kernel_main
    /* kernel never returns — idle forever */
    wfe
    b       .idle
.idle:
    wfe
    b       .idle
