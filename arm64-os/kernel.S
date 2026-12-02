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
 * Enabled: 4-level MMU (identity map, 1GB huge pages, SCTLR = bit 12 only).
 *
 * Remaining TODO (Phase 2 parity with 02-baremetal-os/):
 *   - GIC (interrupt controller)
 *   - SMP via PSCI (cpu-on)
 *   - VGA/framebuffer console (fbcon), PS/2 or USB HID keyboard
 *   - the REPL chat, threading, and zero-copy .asmbin binding
 * ========================================================================= */
.section .text
.globl kernel_main

/* ----- .asmbin passed via qemu -device loader, fixed RAM address ----- */
.equ  MODEL_RAM_BASE, 0x48000000
.equ  MODEL_MAGIC,     0x4c4d5341
.equ  MODEL_VERSION_MIN, 1
.equ  MODEL_VERSION_MAX, 2
.equ  UART0,           0x09000000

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
    /* no input — wait (wfe) and retry */
    wfe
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

.section .rodata
msg_banner:    .asciz "ARM64 bare-metal Qwen3 OS (Phase 2)\n"
msg_banner2:    .asciz "boot ok, MMU on, timer on, no SMP yet\n"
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
msg_panic:    .asciz "[PANIC] ESR= "
msg_far:      .asciz " FAR= "
