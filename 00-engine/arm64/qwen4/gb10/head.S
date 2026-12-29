// ============================================================================
// head.S - GB10 (AArch64) QMD v05 compute dispatch for the Qwen4 backbone
//
// Exports:
//   gb_scratch() -> x0 = 2 MiB same-VA scratch (stage + 0x200000), or 0.
//   gb_launch(w0 = kernel ID, x1 = args[128], w2 = grid X, w3 = threads X)
//       -> w0 = 0 ok, nonzero error. Synchronous, grid Y = 1.
//   gb_launch_q8(w0 = 8, x1 = args[128], w2 = grid X, w3 = 128, w4 = batch 1..8)
//       -> w0 = 0 ok, nonzero error. Synchronous, grid Y = batch.
//   gb_start(w0 = kernel ID, x1 = args[128], w2 = grid X, w3 = threads X)
//       -> w0 = 0 one outstanding work item, nonzero error.
//   gb_finish() -> w0 wait status. Call after every successful gb_start.
//
// QMD v05 field positions follow 00-engine/kernels/sm86/dense/qmd_v5_table.inc
// (NVIDIA open-gpu-doc clc6c0qmd.h / clcec0qmd.h via nvrm.asm).
// Repository license: MITNC-1.0 (see LICENSE).
// ============================================================================

.equ GB10_SASS_VERSION, 0xA4        // QMD_SASS_SM120

.ifndef GB_HEAD_SPIN_LIMIT
.equ GB_HEAD_SPIN_LIMIT, 0x10000000
.endif
.if (GB_HEAD_SPIN_LIMIT <= 0)
.error "GB_HEAD_SPIN_LIMIT must be positive"
.endif

// Lower 2 MiB stage layout (upper 2 MiB is returned by gb_scratch).
.equ GB_CBUF_OFF,       0x00100    // constant bank 0: 0x300 bytes
.equ GB_QMD5_OFF,       0x00400    // QMD v05_00: 384 bytes
.equ GB_PB_OFF,         0x00600    // compute pushbuffer (<= 64 bytes)
.equ GB_SEM_OFF,        0x00700    // 64-bit completion semaphore
.equ GB_CODE_OFF,       0x01000    // packed SASS image (< 1 MiB)
.equ GB_CODE_AREA,      0x1FF000   // 0x1000 .. scratch start
.equ GB_SCRATCH_OFF,    0x200000

// QMD fixed fields: CTA(threads,1,1), REGISTER_COUNT=66 incl. reserve,
// BARRIER_COUNT=1, SHARED_MEMORY_SIZE=0x1400.
.equ GB_QMD88_BASE,     0x0002420100010000
.equ GB_QMD90_SHARED,   0x04b44828

.equ GB_ERR_ARGS,       1
.equ GB_ERR_OPEN,       2
.equ GB_ERR_CHANNEL,    3
.equ GB_ERR_STAGE_RANGE,4
.equ GB_ERR_INIT,       5
.equ GB_ERR_SUBMIT,     6
.equ GB_ERR_TIMEOUT,    7
.equ GB_ERR_BUSY,       8

.ifdef GB_RESIDENT
.equ GB_KERNEL_ID_MASK, 0x1E0E77107 // IDs 0,1,2,8,12,13,14,16,17,18,21,22,23,29,30,31,32
.else
.equ GB_KERNEL_ID_MASK, 0x1E0E77101 // IDs 0,8,12,13,14,16,17,18,21,22,23,29,30,31,32
.endif

.equ GB_CLASS_COMPUTE,      0x0000CEC0
.equ GB_SEM_EXEC_REL64,     0x01100001
.equ GB_INV_ALL_CACHES,     0x00001011
.equ GB_PCAS_PREFETCH,      9
.equ GB_LOCAL_MEM_WIN_HI,   0x00007293
.equ GB_SHARED_MEM_WIN_HI,  0x00007294

.equ GB_HDR_SET_OBJECT,     0x20012000
.equ GB_HDR_LOCAL_WIN,      0x200221EC
.equ GB_HDR_SHARED_WIN,     0x200220A8
.equ GB_HDR_SEM_ADDR,       0x20050017
.equ GB_HDR_NON_STALL,      0x20010008
.equ GB_HDR_INV_SHADER,     0x200125A6
.equ GB_HDR_INV_SKED,       0x200120A6
.equ GB_HDR_SEND_PCAS,      0x200120AD
.equ GB_HDR_SEND_SIG_PCAS2, 0x200120B0

.section .rodata
.balign 256
.include "gb_head_kernel.inc"

.if (gb_head_sass_size <= 0)
.error "empty packed SASS image"
.endif
.if (gb_head_sass_size > GB_CODE_AREA)
.error "packed SASS image exceeds code area"
.endif
.if (gb_head_sass_size & 255)
.error "packed SASS image size must be a multiple of 256"
.endif

.section .bss
.balign 8
gb_stage: .space 8
gb_ready: .space 1
gb_fatal: .space 1
.balign 8
gb_seq:   .space 8
gb_pend:  .space 8

.section .text
.balign 4

// ============================================================================
// gb_scratch() -> x0 = stage + 0x200000, or 0. One-time idempotent init.
// ============================================================================
.globl gb_scratch
.type gb_scratch, %function
gb_scratch:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    stp     x19, x20, [sp, #-16]!

    adrp    x9, gb_fatal
    ldrb    w10, [x9, :lo12:gb_fatal]
    cbz     w10, .Lscratch_state
    mov     x0, #0
    b       .Lscratch_epi

.Lscratch_state:
    adrp    x9, gb_stage
    ldr     x19, [x9, :lo12:gb_stage]
    cbz     x19, .Lscratch_open
    adrp    x9, gb_ready
    ldrb    w10, [x9, :lo12:gb_ready]
    cbnz    w10, .Lscratch_ready
    mov     w10, #GB_ERR_INIT
    b       .Lscratch_fatal

.Lscratch_ready:
    add     x0, x19, #GB_SCRATCH_OFF
    b       .Lscratch_epi

.Lscratch_open:
    bl      gb_open
    cbz     x0, .Lscratch_fatal_open
    adds    x9, x0, #255
    b.cs    .Lscratch_fatal_stage
    bic     x19, x9, #0xff
    cbz     x19, .Lscratch_fatal_stage
    lsr     x10, x19, #40
    cbnz    x10, .Lscratch_fatal_stage
    add     x10, x19, #0x400000
    lsr     x11, x10, #40
    cbnz    x11, .Lscratch_fatal_stage

    adrp    x9, gb_stage
    str     x19, [x9, :lo12:gb_stage]

    adrp    x9, gb_fifo
    ldr     x10, [x9, :lo12:gb_fifo]
    cbz     x10, .Lscratch_fatal_channel
    adrp    x9, gb_put
    ldr     x10, [x9, :lo12:gb_put]
    cbz     x10, .Lscratch_fatal_channel
    adrp    x9, gb_doorbell
    ldr     x10, [x9, :lo12:gb_doorbell]
    cbz     x10, .Lscratch_fatal_channel

    // Zero QMD/cbuf/pushbuffer/semaphore area (0x000..0xFFF).
    mov     x9, x19
    mov     x10, #0x1000
.Lscratch_zero:
    stp     xzr, xzr, [x9], #16
    subs    x10, x10, #16
    b.ne    .Lscratch_zero

    // Copy the packed SASS image once; per-kernel offsets come from the table.
    adrp    x0, gb_head_sass
    add     x0, x0, :lo12:gb_head_sass
    add     x1, x19, #GB_CODE_OFF
    ldr     x2, =gb_head_sass_size
    bl      copy_bytes32

    // cbuf0 driver window headers.
    add     x9, x19, #GB_CBUF_OFF
    movz    x10, #0x7294, lsl #32
    str     x10, [x9, #0x18]
    movz    x10, #0x7293, lsl #32
    str     x10, [x9, #0x20]
    movz    x10, #0xfdc0
    movk    x10, #0x00ff, lsl #16
    str     x10, [x9, #0x28]

    // QMD v05_00 static template fields.
    ldr     x9, =0x00000000013f0000
    str     x9, [x19, #(GB_QMD5_OFF + 0x10)]
    ldr     x9, =0x0000100d00000000
    str     x9, [x19, #(GB_QMD5_OFF + 0x20)]

    ldr     x9, =GB_QMD90_SHARED
    str     x9, [x19, #(GB_QMD5_OFF + 0x90)]   // shared (also patched per launch)

    // SASS_VERSION, API_CALL_LIMIT=1, SAMPLER_INDEX=1, MAJOR=5,
    // INVALIDATE_SHADER_DATA_CACHE=1, RELEASE0 address low 32 bits.
    add     x10, x19, #GB_SEM_OFF
    movz    w9, #(0x0300 | GB10_SASS_VERSION)
    movk    w9, #0x0850, lsl #16
    mov     w11, w10
    orr     x9, x9, x11, lsl #32
    str     x9, [x19, #(GB_QMD5_OFF + 0x38)]

    // CONSTANT_BUFFER_ADDR_SHIFTED6 with SIZE_SHIFTED4=0x30 (0x300 bytes).
    add     x10, x19, #GB_CBUF_OFF
    lsr     x10, x10, #6
    mov     x11, #0x30
    lsl     x11, x11, #(1395 - 1344)
    orr     x10, x10, x11
    str     x10, [x19, #(GB_QMD5_OFF + 0xA8)]
    mov     w9, #0x09                  // CBUF0_VALID | CBUF0_INVALIDATE
    str     w9, [x19, #(GB_QMD5_OFF + 0xE8)]

    // Monotonic release sequence for the init semaphore.
    adrp    x9, gb_seq
    ldr     x20, [x9, :lo12:gb_seq]
    add     x20, x20, #1
    str     x20, [x9, :lo12:gb_seq]

    // One-time compute subchannel init PB (SET_OBJECT + windows + sem).
    add     x10, x19, #GB_SEM_OFF
    add     x11, x19, #GB_PB_OFF
    ldr     w9, =GB_HDR_SET_OBJECT
    str     w9, [x11, #0]
    ldr     w9, =GB_CLASS_COMPUTE
    str     w9, [x11, #4]
    ldr     w9, =GB_HDR_LOCAL_WIN
    str     w9, [x11, #8]
    ldr     w9, =GB_LOCAL_MEM_WIN_HI
    str     w9, [x11, #12]
    str     wzr, [x11, #16]
    ldr     w9, =GB_HDR_SHARED_WIN
    str     w9, [x11, #20]
    ldr     w9, =GB_SHARED_MEM_WIN_HI
    str     w9, [x11, #24]
    str     wzr, [x11, #28]
    ldr     w9, =GB_HDR_SEM_ADDR
    str     w9, [x11, #32]
    mov     w12, w10
    str     w12, [x11, #36]            // sem_va low
    lsr     x12, x10, #32
    str     w12, [x11, #40]            // sem_va high
    mov     w12, w20
    str     w12, [x11, #44]            // payload low
    lsr     x12, x20, #32
    str     w12, [x11, #48]            // payload high
    ldr     w9, =GB_SEM_EXEC_REL64
    str     w9, [x11, #52]
    ldr     w9, =GB_HDR_NON_STALL
    str     w9, [x11, #56]
    str     wzr, [x11, #60]

    add     x0, x19, #GB_PB_OFF
    mov     w1, #16
    bl      gb_submit
    cbnz    w0, .Lscratch_fatal_init
    add     x0, x19, #GB_SEM_OFF
    mov     x1, x20
    bl      gb_wait_sem
    cbnz    w0, .Lscratch_fatal_init

    // One-time compute launch PB (INV_SHADER + INV_SKED + SEND_PCAS).
    add     x11, x19, #GB_PB_OFF
    ldr     w9, =GB_HDR_INV_SHADER
    str     w9, [x11, #0]
    ldr     w9, =GB_INV_ALL_CACHES
    str     w9, [x11, #4]
    ldr     w9, =GB_HDR_INV_SKED
    str     w9, [x11, #8]
    str     wzr, [x11, #12]
    ldr     w9, =GB_HDR_SEND_PCAS
    str     w9, [x11, #16]
    add     x10, x19, #GB_QMD5_OFF
    lsr     x10, x10, #8
    str     w10, [x11, #20]
    ldr     w9, =GB_HDR_SEND_SIG_PCAS2
    str     w9, [x11, #24]
    ldr     w9, =GB_PCAS_PREFETCH
    str     w9, [x11, #28]

    adrp    x9, gb_ready
    mov     w10, #1
    strb    w10, [x9, :lo12:gb_ready]
    add     x0, x19, #GB_SCRATCH_OFF
    b       .Lscratch_epi

.Lscratch_fatal_open:
    mov     w10, #GB_ERR_OPEN
    b       .Lscratch_fatal
.Lscratch_fatal_channel:
    mov     w10, #GB_ERR_CHANNEL
    b       .Lscratch_fatal
.Lscratch_fatal_stage:
    mov     w10, #GB_ERR_STAGE_RANGE
    b       .Lscratch_fatal
.Lscratch_fatal_init:
    mov     w10, #GB_ERR_INIT
.Lscratch_fatal:
    adrp    x9, gb_fatal
    strb    w10, [x9, :lo12:gb_fatal]
    mov     x0, #0
.Lscratch_epi:
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret
.size gb_scratch, .-gb_scratch

// ============================================================================
// launch_issue(w0 = kernel ID, x1 = args[128], w2 = grid X, w3 = threads X,
//              w4 = grid Y)
// -> w0 = 0 one work item submitted (sequence in gb_pend), nonzero error.
// ============================================================================
.type launch_issue, %function
launch_issue:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!

    mov     w19, w0                    // ID
    mov     x20, x1                    // args
    mov     w21, w2                    // grid X
    mov     w25, w4                    // grid Y

    cmp     w19, #32
    b.hi    .Lissue_err_args
    mov     x9, #1
    lsl     x9, x9, x19
    ldr     x10, =GB_KERNEL_ID_MASK
    tst     x9, x10
    b.eq    .Lissue_err_args
    cbz     x20, .Lissue_err_args
    cbz     w21, .Lissue_err_args
    sub     w9, w25, #1
    cmp     w9, #7
    b.hi    .Lissue_err_args

    // Expected CTA threads: 32 for IQ4_XS/BF16 (23,30), 128 otherwise.
    mov     w10, #128
    mov     w11, #32
    cmp     w19, #23
.ifdef GB_RESIDENT
    mov     w9, #128
.else
    csel    w9, w11, w10, eq
.endif
    cmp     w19, #30
    csel    w9, w11, w9, eq
    cmp     w3, w9
    b.ne    .Lissue_err_args
    ldr     x22, =GB_QMD88_BASE
    mov     w9, w3
    add     x22, x22, x9               // CTA(threads,1,1) + regs/barrier

    // Kernel table lookup and bounds check.
    adrp    x9, gb_kernel_table
    add     x9, x9, :lo12:gb_kernel_table
    add     x9, x9, x19, lsl #3
    ldr     w23, [x9]                  // offset from gb_head_sass
    ldr     w24, [x9, #4]              // bytes
    cbz     w24, .Lissue_err_args
    tst     w23, #15
    b.ne    .Lissue_err_args
    ldr     x10, =gb_head_sass_size
    cmp     x23, x10
    b.hi    .Lissue_err_args
    sub     x11, x10, x23
    cmp     x24, x11
    b.hi    .Lissue_err_args

    // Sticky fatal state.
    adrp    x9, gb_fatal
    ldrb    w10, [x9, :lo12:gb_fatal]
    cbz     w10, .Lissue_ready
    mov     w0, w10
    b       .Lissue_epi

.Lissue_ready:
    // One outstanding work item only.
    adrp    x9, gb_pend
    ldr     x10, [x9, :lo12:gb_pend]
    cbz     x10, .Lissue_init
    mov     w0, #GB_ERR_BUSY
    b       .Lissue_epi

.Lissue_init:
    bl      gb_scratch
    cbz     x0, .Lissue_initfail
    sub     x19, x0, #GB_SCRATCH_OFF    // stage base

    // Program address + prefetch size at QMD +0x80, prefetch addr at +0xEC.
    add     x9, x19, #GB_CODE_OFF
    add     x9, x9, x23                // code_va
    mov     x10, x9
    lsr     x10, x10, #8
    str     w10, [x19, #(GB_QMD5_OFF + 0xEC)]
    str     wzr, [x19, #(GB_QMD5_OFF + 0xF0)]
    lsr     x11, x9, #4
    lsr     x12, x24, #8
    cbnz    x12, 1f
    mov     x12, #1
1:  mov     x13, #0x1ff
    cmp     x12, x13
    csel    x12, x12, x13, ls
    lsl     x12, x12, #(1077 - 1024)
    orr     x11, x11, x12
    str     x11, [x19, #(GB_QMD5_OFF + 0x80)]

    // CTA threads/registers/barrier, shared memory, grid.
    str     x22, [x19, #(GB_QMD5_OFF + 0x88)]
    ldr     x9, =GB_QMD90_SHARED
    str     x9, [x19, #(GB_QMD5_OFF + 0x90)]
    str     w21, [x19, #(GB_QMD5_OFF + 0x9c)]
    mov     w9, w25
    movk    x9, #1, lsl #32              // grid Z = 1
    str     x9, [x19, #(GB_QMD5_OFF + 0xA0)]

    // Copy 128 bytes of kernel arguments to c0 + 0x160.
    mov     x0, x20
    add     x1, x19, #(GB_CBUF_OFF + 0x160)
    mov     x2, #128
    bl      copy_bytes32

    // Monotonic release sequence; patch RELEASE0 addr high byte / payload.
    adrp    x9, gb_seq
    ldr     x24, [x9, :lo12:gb_seq]
    add     x24, x24, #1
    str     x24, [x9, :lo12:gb_seq]
    add     x10, x19, #GB_SEM_OFF
    lsr     x11, x10, #32
    and     x11, x11, #0xff
    mov     w12, w24
    lsl     x12, x12, #32
    orr     x12, x12, x11
    str     x12, [x19, #(GB_QMD5_OFF + 0x40)]
    lsr     x11, x24, #32
    movz    x12, #1
    lsl     x12, x12, #48              // CWD_MEMBAR_TYPE=L1_SYSMEMBAR
    orr     x12, x12, x11
    str     x12, [x19, #(GB_QMD5_OFF + 0x48)]

    add     x0, x19, #GB_PB_OFF
    mov     w1, #8
    bl      gb_submit
    cbnz    w0, .Lissue_fatal_submit

    // Record pending completion sequence for launch_wait/gb_finish.
    adrp    x9, gb_pend
    str     x24, [x9, :lo12:gb_pend]
    mov     w0, #0
    b       .Lissue_epi

.Lissue_err_args:
    mov     w0, #GB_ERR_ARGS
    b       .Lissue_epi
.Lissue_initfail:
    adrp    x9, gb_fatal
    ldrb    w10, [x9, :lo12:gb_fatal]
    cbnz    w10, 2f
    mov     w10, #GB_ERR_INIT
    strb    w10, [x9, :lo12:gb_fatal]
2:  mov     w0, w10
    b       .Lissue_epi
.Lissue_fatal_submit:
    mov     w10, #GB_ERR_SUBMIT
.Lissue_fatal:
    adrp    x9, gb_fatal
    strb    w10, [x9, :lo12:gb_fatal]
    mov     w0, w10
.Lissue_epi:
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret
.size launch_issue, .-launch_issue

// ============================================================================
// launch_wait() -> w0 = 0 ok, nonzero error. Waits for pending item.
// ============================================================================
.type launch_wait, %function
launch_wait:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    stp     x19, x20, [sp, #-16]!

    adrp    x9, gb_pend
    ldr     x20, [x9, :lo12:gb_pend]
    cbz     x20, .Lwait_none
    str     xzr, [x9, :lo12:gb_pend]
    adrp    x9, gb_stage
    ldr     x19, [x9, :lo12:gb_stage]
    add     x0, x19, #GB_SEM_OFF
    mov     x1, x20
    bl      gb_wait_sem
    cbnz    w0, .Lwait_timeout
    mov     w0, #0
    b       .Lwait_epi

.Lwait_none:
    adrp    x9, gb_fatal
    ldrb    w10, [x9, :lo12:gb_fatal]
    cbz     w10, .Lwait_no_item
    mov     w0, w10
    b       .Lwait_epi
.Lwait_no_item:
    mov     w0, #GB_ERR_ARGS
    b       .Lwait_epi
.Lwait_timeout:
    mov     w10, #GB_ERR_TIMEOUT
    adrp    x9, gb_fatal
    strb    w10, [x9, :lo12:gb_fatal]
    mov     w0, w10
.Lwait_epi:
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret
.size launch_wait, .-launch_wait

// ============================================================================
// gb_launch(w0 = kernel ID, x1 = args[128], w2 = grid X, w3 = threads X)
// -> w0 = 0 ok, nonzero error. Synchronous, bounded launch, grid Y = 1.
// ============================================================================
.globl gb_launch
.type gb_launch, %function
gb_launch:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     w4, #1
    bl      launch_issue
    cbnz    w0, .Llaunch_ret
    bl      launch_wait
.Llaunch_ret:
    ldp     x29, x30, [sp], #16
    ret
.size gb_launch, .-gb_launch

// ============================================================================
// gb_launch_q8(w0 = 8, x1 = args[128], w2 = grid X, w3 = 128, w4 = batch 1..8)
// -> w0 = 0 ok, nonzero error. Synchronous, bounded launch, grid Y = batch.
// ============================================================================
.globl gb_launch_q8
.type gb_launch_q8, %function
gb_launch_q8:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    cmp     w0, #8
    b.ne    .Lq8_err_args
    cmp     w3, #128
    b.ne    .Lq8_err_args
    sub     w9, w4, #1
    cmp     w9, #7
    b.hi    .Lq8_err_args
    bl      launch_issue
    cbnz    w0, .Lq8_ret
    bl      launch_wait
.Lq8_ret:
    ldp     x29, x30, [sp], #16
    ret
.Lq8_err_args:
    mov     w0, #GB_ERR_ARGS
    b       .Lq8_ret
.size gb_launch_q8, .-gb_launch_q8

// ============================================================================
// gb_start(w0 = kernel ID, x1 = args[128], w2 = grid X, w3 = threads X)
// -> w0 = 0 one outstanding work item, nonzero error. Finish with gb_finish.
// ============================================================================
.globl gb_start
.type gb_start, %function
gb_start:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     w4, #1
    bl      launch_issue
    ldp     x29, x30, [sp], #16
    ret
.size gb_start, .-gb_start

// ============================================================================
// gb_finish() -> w0 = 0 ok, nonzero error. Waits for the outstanding item.
// Always call after a successful gb_start, even if CPU staging failed.
// ============================================================================
.globl gb_finish
.type gb_finish, %function
gb_finish:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    bl      launch_wait
    ldp     x29, x30, [sp], #16
    ret
.size gb_finish, .-gb_finish

// ============================================================================
// Local helpers (AAPCS64; preserve x19-x28)
// ============================================================================

// copy_bytes32(x0=src, x1=dst, x2=len multiple of 32)
.type copy_bytes32, %function
copy_bytes32:
    cbz     x2, .Lcb32_done
    orr     x3, x0, x1
    tst     x3, #7
    b.ne    .Lcb32_word_loop
.Lcb32_dword_loop:
    ldr     x3, [x0, #0]
    ldr     x4, [x0, #8]
    ldr     x5, [x0, #16]
    ldr     x6, [x0, #24]
    str     x3, [x1, #0]
    str     x4, [x1, #8]
    str     x5, [x1, #16]
    str     x6, [x1, #24]
    add     x0, x0, #32
    add     x1, x1, #32
    subs    x2, x2, #32
    b.ne    .Lcb32_dword_loop
    ret
.Lcb32_word_loop:
    ldr     w3, [x0, #0]
    ldr     w4, [x0, #4]
    ldr     w5, [x0, #8]
    ldr     w6, [x0, #12]
    ldr     w7, [x0, #16]
    ldr     w8, [x0, #20]
    ldr     w9, [x0, #24]
    ldr     w10, [x0, #28]
    str     w3, [x1, #0]
    str     w4, [x1, #4]
    str     w5, [x1, #8]
    str     w6, [x1, #12]
    str     w7, [x1, #16]
    str     w8, [x1, #20]
    str     w9, [x1, #24]
    str     w10, [x1, #28]
    add     x0, x0, #32
    add     x1, x1, #32
    subs    x2, x2, #32
    b.ne    .Lcb32_word_loop
.Lcb32_done:
    ret
.size copy_bytes32, .-copy_bytes32

// gb_submit(x0=pushbuf_va, w1=num_dwords) -> w0=0 ok, GB_ERR_CHANNEL fail
.type gb_submit, %function
gb_submit:
    adrp    x2, gb_fifo
    ldr     x3, [x2, :lo12:gb_fifo]
    cbz     x3, .Lsub_bad
    adrp    x2, gb_put
    ldr     x4, [x2, :lo12:gb_put]
    cbz     x4, .Lsub_bad
    adrp    x2, gb_doorbell
    ldr     x5, [x2, :lo12:gb_doorbell]
    cbz     x5, .Lsub_bad

    ldr     w6, [x4]
    uxth    x7, w6
    add     x8, x3, x7, lsl #3
    mov     w10, w1
    lsl     x10, x10, #42
    orr     x10, x10, x0
    mov     x9, #1
    lsl     x9, x9, #41
    orr     x10, x10, x9
    str     x10, [x8]

    add     w6, w6, #1
    uxth    w6, w6
    dsb     sy
    str     w6, [x4]
    dsb     st
    adrp    x2, gb_token
    ldr     w7, [x2, :lo12:gb_token]
    str     w7, [x5]
    dsb     st
    mov     w0, #0
    ret
.Lsub_bad:
    mov     w0, #GB_ERR_CHANNEL
    ret
.size gb_submit, .-gb_submit

// gb_wait_sem(x0=sem_va, x1=target) -> w0=0 ok, GB_ERR_TIMEOUT
.type gb_wait_sem, %function
gb_wait_sem:
    ldr     x3, =GB_HEAD_SPIN_LIMIT
.Lwait_loop:
    ldar    x2, [x0]
    cmp     x2, x1
    b.hs    .Lwait_ok
    subs    x3, x3, #1
    b.ne    .Lwait_loop
    mov     w0, #GB_ERR_TIMEOUT
    ret
.Lwait_ok:
    mov     w0, #0
    ret
.size gb_wait_sem, .-gb_wait_sem

.ltorg
