/* Qwen4-35B-A3B GGUF loader (AArch64 Linux, AAPCS64).
 *
 * Coordinates:
 *   q4_load(main_path, ple_path) -> w0 = 0 ok, nonzero rejected
 *   q4_tensor(layer, slot) -> x0 raw ptr, w1 type, w2 cols, w3 rows,
 *                             x4 expert byte stride
 *   q4_mm(layer, slot, input, dst, expert) -> void
 *
 * The layout descriptors, expected sizes and metadata hashes are generated
 * at build time by layout.py into layout.inc.  Weight data is never touched
 * here; files are mapped read-only and validated before publication.
 */
    .include "layout.inc"

    .text
    .globl q4_load, q4_tensor, q4_mm
.ifdef GB_RESIDENT
    .globl q4_main_span

/* q4_main_span() -> x0 main mapping base or null if not loaded,
 *                   x1 exact main file length. */
q4_main_span:
    adrp    x9, q4_loaded
    add     x9, x9, :lo12:q4_loaded
    ldr     w10, [x9]
    cmp     w10, #1
    b.ne    .Lqms_null
    adrp    x9, q4_main_base
    add     x9, x9, :lo12:q4_main_base
    ldr     x0, [x9]
    adrp    x10, q4_layout_meta
    add     x10, x10, :lo12:q4_layout_meta
    ldr     x1, [x10]
    ret
.Lqms_null:
    mov     x0, xzr
    mov     x1, xzr
    ret
.endif

/* Validate one mapped file against its layout.inc metadata record.
 * x0 = mmap base, x1 = 64-byte metadata record; returns w0 = 0 ok / 1 bad.
 * Clobbers x0-x8 only. */
q4_validate_mapped:
    ldr     w2, [x0, #0]                /* magic */
    ldr     w3, [x1, #48]
    cmp     w2, w3
    b.ne    .Lqv_fail
    ldr     w2, [x0, #4]                /* GGUF version */
    ldr     w3, [x1, #56]
    cmp     w2, w3
    b.ne    .Lqv_fail
    ldr     x2, [x0, #8]                /* tensor_count */
    ldr     x3, [x1, #32]
    cmp     x2, x3
    b.ne    .Lqv_fail
    ldr     x2, [x0, #16]               /* metadata_kv_count */
    ldr     x3, [x1, #40]
    cmp     x2, x3
    b.ne    .Lqv_fail
    ldr     x2, [x1, #8]                /* header_end */
    ldr     x3, [x1, #24]               /* expected FNV-1a 64 */
    movz    x4, #0x2325
    movk    x4, #0x8422, lsl #16
    movk    x4, #0x9ce4, lsl #32
    movk    x4, #0xcbf2, lsl #48        /* FNV offset basis */
    movz    x5, #0x01b3
    movk    x5, #0x0100, lsl #32        /* FNV prime 0x100000001b3 */
    add     x6, x0, x2
    mov     x7, x0
.Lqv_hash:
    cmp     x7, x6
    b.hs    .Lqv_hash_done
    ldrb    w8, [x7], #1
    eor     x4, x4, x8
    mul     x4, x4, x5
    b       .Lqv_hash
.Lqv_hash_done:
    cmp     x4, x3
    b.ne    .Lqv_fail
    mov     w0, wzr
    ret
.Lqv_fail:
    mov     w0, #1
    ret

/* q4_tensor(w0 = layer, w1 = slot) */
q4_tensor:
    cmp     w0, #40
    b.hi    .Lqt_fail
    cmp     w0, #40
    b.eq    .Lqt_global
    cmp     w1, #33
    b.hs    .Lqt_fail
    b       .Lqt_lookup
.Lqt_global:
    cmp     w1, #6
    b.hs    .Lqt_fail
.Lqt_lookup:
    adrp    x9, q4_loaded
    add     x9, x9, :lo12:q4_loaded
    ldr     w10, [x9]
    cbz     w10, .Lqt_fail
    mov     w11, #33
    madd    w11, w0, w11, w1
    lsl     x11, x11, #5
    adrp    x9, q4_layout_desc
    add     x9, x9, :lo12:q4_layout_desc
    add     x9, x9, x11
    ldr     x0, [x9, #0]
    cbz     x0, .Lqt_fail
    ldr     w1, [x9, #8]                /* ggml type */
    ldr     w2, [x9, #12]               /* cols */
    ldr     w3, [x9, #16]               /* rows */
    ldr     w5, [x9, #20]               /* flags */
    ldr     x4, [x9, #24]               /* expert stride */
    adrp    x6, q4_main_base
    add     x6, x6, :lo12:q4_main_base
    adrp    x7, q4_ple_base
    add     x7, x7, :lo12:q4_ple_base
    tst     w5, #1
    csel    x6, x7, x6, ne
    ldr     x6, [x6]
    add     x0, x6, x0
    ret
.Lqt_fail:
    mov     x0, xzr
    mov     w1, wzr
    mov     w2, wzr
    mov     w3, wzr
    mov     x4, xzr
    ret

/* q4_mm(w0 = layer, w1 = slot, x2 = input, x3 = dst, w4 = expert) */
q4_mm:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     w19, w0
    mov     w20, w1
    mov     x21, x2
    mov     x22, x3
    mov     w23, w4
    mov     w0, w19
    mov     w1, w20
    bl      q4_tensor
.ifdef GB10
    .set    .Lqm_invalid, q4_gpu_error
.else
    .set    .Lqm_invalid, .Lqm_done
.endif
    cbz     x0, .Lqm_invalid
    mov     x5, x4                      /* expert stride */
    mov     w9, w1                      /* type */
    mov     w10, w3                     /* rows */
    cbz     x5, .Lqm_nostride
    cmp     w23, #256
    b.hs    .Lqm_invalid
    mov     w11, w23
    mul     x11, x11, x5
    add     x0, x0, x11
    b       .Lqm_call
.Lqm_nostride:
    cbnz    w23, .Lqm_invalid
.Lqm_call:
    mov     x1, x21
    mov     w3, w9
    mov     x4, x22
    mov     w5, w10
.ifdef GB10
    bl      gb_gemv
    cbnz    w0, q4_gpu_error
.else
    bl      q4_gemv
.endif
.Lqm_done:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

/* q4_load(x0 = main path, x1 = ple path) -> w0 = 0 ok / 1 rejected */
q4_load:
    stp     x29, x30, [sp, #-256]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x23, x0                     /* main path */
    mov     x24, x1                     /* ple path */
    mov     x19, xzr
    mov     x21, xzr
    adrp    x27, q4_layout_meta
    add     x27, x27, :lo12:q4_layout_meta

    /* Fail closed: tear down any previous mapping and clear loaded state. */
    adrp    x9, q4_main_base
    add     x9, x9, :lo12:q4_main_base
    ldr     x0, [x9]
    cbz     x0, .Lld_reset_ple
    mov     x25, x9
    ldr     x1, [x27, #0]
    bl      sys_munmap
    mov     x9, x25
    str     xzr, [x9]
.Lld_reset_ple:
    adrp    x9, q4_ple_base
    add     x9, x9, :lo12:q4_ple_base
    ldr     x0, [x9]
    cbz     x0, .Lld_reset_flag
    mov     x25, x9
    ldr     x1, [x27, #64]
    bl      sys_munmap
    mov     x9, x25
    str     xzr, [x9]
.Lld_reset_flag:
    adrp    x9, q4_loaded
    add     x9, x9, :lo12:q4_loaded
    str     wzr, [x9]
.ifdef GB_RESIDENT
    bl      gb_cache_begin_load
    cbnz    w0, .Lld_fail
.endif
    cbz     x23, .Lld_fail
    cbz     x24, .Lld_fail

    /* Main split. */
    mov     x0, x23
    bl      sys_openat_ro
    cmp     x0, #0
    b.lt    .Lld_fail
    mov     x23, x0                     /* fd */
    mov     x0, x23
    add     x1, sp, #96
    bl      sys_fstat
    cmp     x0, #0
    b.lt    .Lld_close_fail
    ldr     x25, [sp, #144]             /* struct stat st_size */
    ldr     x26, [x27, #0]
    cmp     x25, x26
    b.ne    .Lld_close_fail
    mov     x0, x25
    mov     x1, x23
    bl      sys_mmap_file
    mov     x19, x0
    mov     x0, x23
    bl      sys_close
    cmp     x19, #0
    b.lt    .Lld_mmap_fail
    mov     x0, x19
    mov     x1, x27
    bl      q4_validate_mapped
    cbz     w0, .Lld_main_ok
    b       .Lld_unmap_main_fail
.Lld_main_ok:

    /* PLE split. */
    mov     x0, x24
    bl      sys_openat_ro
    cmp     x0, #0
    b.lt    .Lld_unmap_main_fail
    mov     x23, x0
    mov     x0, x23
    add     x1, sp, #96
    bl      sys_fstat
    cmp     x0, #0
    b.lt    .Lld_close_unmap_main
    ldr     x25, [sp, #144]
    ldr     x26, [x27, #64]
    cmp     x25, x26
    b.ne    .Lld_close_unmap_main
    mov     x0, x25
    mov     x1, x23
    bl      sys_mmap_file
    mov     x21, x0
    mov     x0, x23
    bl      sys_close
    cmp     x21, #0
    b.lt    .Lld_mmap_ple_fail
    mov     x0, x21
    add     x1, x27, #64
    bl      q4_validate_mapped
    cbz     w0, .Lld_install
    mov     x0, x21
    ldr     x1, [x27, #64]
    bl      sys_munmap
    mov     x21, xzr
    b       .Lld_unmap_main_fail

.Lld_install:
    adrp    x9, q4_main_base
    add     x9, x9, :lo12:q4_main_base
    str     x19, [x9]
    adrp    x9, q4_ple_base
    add     x9, x9, :lo12:q4_ple_base
    str     x21, [x9]
    adrp    x9, q4_loaded
    add     x9, x9, :lo12:q4_loaded
    mov     w10, #1
    str     w10, [x9]
    mov     w0, wzr
    b       .Lld_done

.Lld_mmap_fail:
    mov     x19, xzr
    b       .Lld_fail
.Lld_close_unmap_main:
    mov     x0, x23
    bl      sys_close
    b       .Lld_unmap_main_fail
.Lld_unmap_main_fail:
    mov     x0, x19
    ldr     x1, [x27, #0]
    bl      sys_munmap
    mov     x19, xzr
    b       .Lld_fail
.Lld_mmap_ple_fail:
    mov     x21, xzr
    b       .Lld_unmap_main_fail
.Lld_close_fail:
    mov     x0, x23
    bl      sys_close
.Lld_fail:
    mov     w0, #1
.Lld_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #256
    ret

    .bss
    .balign 8
q4_main_base:
    .space 8
q4_ple_base:
    .space 8
q4_loaded:
    .space 4
