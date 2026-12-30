// ============================================================================
// head.S - GB10 (AArch64) QMD v05 compute dispatch for the Qwen4 backbone
//
// Exports:
//   gb_scratch() -> x0 = 2 MiB same-VA scratch (stage + 0x200000), or 0.
//   gb_launch(w0 = kernel ID, x1 = args[128], w2 = grid X, w3 = threads X)
//       -> w0 = 0 ok, nonzero error. Synchronous, grid Y = 1.
//   gb_launch_q8(w0 = 8, x1 = args[128], w2 = grid X, w3 = 128, w4 = batch 1..8)
//       -> w0 = 0 ok, nonzero error. Synchronous, grid Y = batch.
//   gb_launch_batch(x0 = nodes, w1 = count 1..5)       (GB_RESIDENT only)
//       -> w0 = 0 ok, nonzero error. Synchronous, up to five 144-byte nodes.
//   gb_launch_plan(x0 = nodes, w1 = count 1..1280, x2 = 32-byte cache)
//       (GB_RESIDENT only) -> w0 = 0 ok, nonzero error. Synchronous, grid Y = 1,
//       caches validated DEP0-chain records and the first PCAS packet in one
//       dedicated allocation.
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
.equ GB_PB_OFF,         0x00600    // compute pushbuffer (GB_RESIDENT: <= 160 bytes, 0x600..0x69f)
.equ GB_SEM_OFF,        0x00700    // 64-bit completion semaphore
.ifdef GB_RESIDENT
.equ GB_CODE_OFF,       0x03000    // packed SASS image (resident: 5 slots below)
.equ GB_CODE_AREA,      0x1FD000   // 0x3000 .. scratch start
.else
.equ GB_CODE_OFF,       0x01000    // packed SASS image (< 1 MiB)
.equ GB_CODE_AREA,      0x1FF000   // 0x1000 .. scratch start
.endif
.equ GB_SCRATCH_OFF,    0x200000

// QMD fixed fields: CTA(threads,1,1), REGISTER_COUNT=66 incl. reserve,
// BARRIER_COUNT=1, SHARED_MEMORY_SIZE=0x1400.
// GB_RESIDENT overrides REGISTER_COUNT to 64 (R0..R61 plus 2 reserved) or
// 48 (R0..R45 plus 2 reserved) for IDs 0,2,12,14,23,31. SHARED_MEMORY is
// 0x400 (1 KiB) for all IDs except ID 32 (0x1400) and ID 8 with K=8192
// (0x2000).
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
.equ GB_INV_GLOBAL_DATA, 0x00000010 // NVC7C0_INV_GLOBAL_DATA_VAL
.equ GB_HDR_WAIT_IDLE,      0x20012044  // NVM_HDR(1, 0x110, 1): wait for idle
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

.ifdef GB_RESIDENT
.equ GB_PLAN_MAX_NODES,       1280
.equ GB_PLAN_CAP_LEN,         0x480   // cbuf 0x300 + QMD 0x180
.equ GB_PLAN_TAG,             0x4742504C414E3031
.endif

// Patch the 64-bit release sequence in a QMD slot base and advance gb_seq.
// Caller supplies the slot base (GB_QMD5_OFF is added here), the register
// holding the root stage base (GB_SEM_OFF is added here), and both x/w names
// of the sequence output register. Clobbers x9..x12.
.macro GB_RELEASE_SEQ out, outw, base, sembase
    adrp    x9, gb_seq
    ldr     \out, [x9, :lo12:gb_seq]
    add     \out, \out, #1
    str     \out, [x9, :lo12:gb_seq]
    add     x10, \sembase, #GB_SEM_OFF
    lsr     x11, x10, #32
    and     x11, x11, #0xff
    mov     w12, \outw
    lsl     x12, x12, #32
    orr     x12, x12, x11
    str     x12, [\base, #(GB_QMD5_OFF + 0x40)]
    lsr     x11, \out, #32
    movz    x12, #1
    lsl     x12, x12, #48              // CWD_MEMBAR_TYPE=L1_SYSMEMBAR
    orr     x12, x12, x11
    str     x12, [\base, #(GB_QMD5_OFF + 0x48)]
.endm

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
.ifdef GB_RESIDENT
.balign 8
.globl gb_intermediate
.hidden gb_intermediate
gb_intermediate: .space 8
.endif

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

    // Zero QMD/cbuf/pushbuffer/semaphore area (0x000..0xFFF, resident 0x2FFF).
    mov     x9, x19
.ifdef GB_RESIDENT
    mov     x10, #0x3000
.else
    mov     x10, #0x1000
.endif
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

.ifdef GB_RESIDENT
    // Clone the static CBUF/QMD template into slots 1..4 before publication.
    // The completion semaphore always remains the root slot's +0x700.
    add     x20, x19, #0x800           // slot 1 base
.Lscratch_clone:
    add     x0, x19, #GB_CBUF_OFF
    add     x1, x20, #GB_CBUF_OFF
    mov     w2, #0x300
    bl      copy_bytes32
    add     x0, x19, #GB_QMD5_OFF
    add     x1, x20, #GB_QMD5_OFF
    mov     w2, #0x180
    bl      copy_bytes32
    add     x10, x20, #GB_CBUF_OFF
    lsr     x10, x10, #6
    mov     x12, #0x30
    lsl     x12, x12, #51
    orr     x10, x10, x12
    add     x9, x20, #GB_QMD5_OFF
    str     x10, [x9, #0xA8]
    add     x20, x20, #0x800
    add     x9, x19, #0x2000
    add     x9, x9, #0x800             // slot 5 base (end)
    cmp     x20, x9
    b.ne    .Lscratch_clone
.endif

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

.ifdef GB_RESIDENT
    // Fixed PCAS packets for all five slots (0x800 B per slot), built once.
    // Slot 0's 8-dword packet invalidates shader instructions, constants,
    // global data, and sked for all slots in this pushbuffer. Each later
    // 8-dword packet waits for idle (channel-local WFI, parameter 0), then
    // invalidates GLOBAL_DATA only (0x10), sends slot i's QMD VA>>8, and
    // requests prefetch 9. CBUF0_INVALIDATE stays in each QMD. Max
    // 8 + 4*8 = 40 dwords = 160 B, inside GB_PB_OFF 0x600..0x69f.
    add     x10, x11, #32              // after slot 0's 8 dwords
    add     x12, x19, #0x800
    mov     w13, #4
.Lscratch_pcas:
    ldr     w9, =GB_HDR_WAIT_IDLE
    str     w9, [x10, #0]
    str     wzr, [x10, #4]
    ldr     w9, =GB_HDR_INV_SHADER
    str     w9, [x10, #8]
    ldr     w9, =GB_INV_GLOBAL_DATA
    str     w9, [x10, #12]
    ldr     w9, =GB_HDR_SEND_PCAS
    str     w9, [x10, #16]
    add     x9, x12, #GB_QMD5_OFF
    lsr     x9, x9, #8
    str     w9, [x10, #20]             // SEND_PCAS pointer for slot i
    ldr     w9, =GB_HDR_SEND_SIG_PCAS2
    str     w9, [x10, #24]
    ldr     w9, =GB_PCAS_PREFETCH
    str     w9, [x10, #28]
    add     x10, x10, #32              // 8 dwords per packet
    add     x12, x12, #0x800
    subs    w13, w13, #1
    b.ne    .Lscratch_pcas
.endif

.ifdef GB_RESIDENT
    // 48 KiB GPU-only intermediate (gb_intermediate): reused sequentially
    // across HC, router and MoE; each GPU producer overwrites it before
    // any GPU consumer reads it. CPU never touches the payload (GPU-only
    // mapping, channel alloc mode 2).
    mov     x0, #0xc000
    bl      gb_alloc_intermediate
    cbz     x0, .Lscratch_fatal_init
    adrp    x9, gb_intermediate
    str     x0, [x9, :lo12:gb_intermediate]
.endif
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
.ifdef GB_RESIDENT
    mov     w5, #0                      // single launch: slot 0 of 1
    mov     w6, #1
.endif
.Lissue_slot:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!
.ifdef GB_RESIDENT
    stp     x27, x28, [sp, #-16]!
    mov     w26, w5                     // slot index
    mov     w27, w6                     // batch count
.endif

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

    // Expected CTA threads: 32 for ID 30. Resident IDs 5, 11, 24, and 25
    // require 256. ID 23 requires 32 in the default build and 128 in
    // GB_RESIDENT. All other IDs require 128.
    mov     w10, #128
    mov     w11, #32
.ifdef GB_RESIDENT
    mov     w9, w10
    mov     w12, #256
    cmp     w19, #5
    csel    w9, w12, w9, eq
    cmp     w19, #11
    csel    w9, w12, w9, eq
    cmp     w19, #24
    csel    w9, w12, w9, eq
    cmp     w19, #25
    csel    w9, w12, w9, eq
.else
    cmp     w19, #23
    csel    w9, w11, w10, eq
.endif
    cmp     w19, #30
    csel    w9, w11, w9, eq
    cmp     w3, w9
    b.ne    .Lissue_err_args
    ldr     x22, =GB_QMD88_BASE
.ifdef GB_RESIDENT
    movz    w10, #0x5005
    movk    w10, #0x8080, lsl #16       // IDs 0,2,12,14,23,31 use 48 regs
    lsr     x10, x10, x19               // 64-bit shift: ID32 yields 0
    tst     x10, #1
    mov     w9, #64                     // REGISTER_COUNT=64: R0..R61 + 2 reserved
    mov     w11, #48                    // REGISTER_COUNT=48: R0..R45 + 2 reserved
    csel    w9, w11, w9, ne
    bfi     x22, x9, #40, #9            // REGISTER_COUNT, 9 bits at bit 40
.endif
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

.ifdef GB_RESIDENT
    // Reject malformed IQ grouped launches before staging or submission:
    // tiled calls need a W table, marker 8, Y=1 and their exact shape/grid;
    // scalar table grids stay within their grouped sizes. Direct table-free
    // calls keep their arbitrary shapes and grids.
    movz    w9, #0x2067, lsl #16
    lsr     x9, x9, x19
    tbz     x9, #0, .Liq_guard_ok
    ldr     x9, [x20, #24]              // arg3: grouped W table
    ldr     w10, [x20, #36]             // arg4 high: tile marker
    cbnz    x9, .Liq_guard_table
    cbnz    w10, .Lissue_err_args
    b       .Liq_guard_ok
.Liq_guard_table:
    cmp     w10, #0
    b.eq    .Liq_guard_shape
    cmp     w10, #8
    b.ne    .Lissue_err_args
    cmp     w25, #1
    b.ne    .Lissue_err_args
.Liq_guard_shape:
    ldr     w9, [x20, #32]              // arg4 low: K
    ldr     w11, [x20, #48]             // arg6: M
    ldr     w12, [x20, #56]             // arg7: row shift
    ldr     w13, [x20, #64]             // arg8: input stride
    cmp     w9, #2048
    b.ne    .Liq_guard_down
    cmp     w11, #512
    b.ne    .Lissue_err_args
    cmp     w12, #9
    b.ne    .Lissue_err_args
    cmp     w13, #0
    b.ne    .Lissue_err_args
    cbnz    w10, .Liq_guard_tile_gu
    cmp     w21, #2048
    b.hi    .Lissue_err_args
    b       .Liq_guard_ok
.Liq_guard_tile_gu:
    cmp     w21, #16384
    b.ne    .Lissue_err_args
    b       .Liq_guard_ok
.Liq_guard_down:
    cmp     w9, #512
    b.ne    .Lissue_err_args
    cmp     w11, #2048
    b.ne    .Lissue_err_args
    cmp     w12, #11
    b.ne    .Lissue_err_args
    cmp     w13, #512
    b.ne    .Lissue_err_args
    cbnz    w10, .Liq_guard_tile_down
    cmp     w21, #4096
    b.hi    .Lissue_err_args
    b       .Liq_guard_ok
.Liq_guard_tile_down:
    cmp     w19, #29
    b.eq    .Lissue_err_args
    cmp     w21, #32768
    b.ne    .Lissue_err_args
.Liq_guard_ok:
.endif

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
.ifdef GB_RESIDENT
    cmp     w19, #32                    // ID survives gb_scratch
    mov     w14, #0x08                  // 0x04b44808: 1 KiB shared
    mov     w15, #0x28                  // 0x04b44828: ID32 needs 0x1400
    csel    w14, w15, w14, eq
    cmp     w19, #8                     // Q8 GEMV ID
    b.ne    .Lissue_shared_ok
    ldr     w9, [x20, #28]              // K
    cmp     w9, #8192
    b.ne    .Lissue_shared_ok
    mov     w14, #0x40                  // 8192 B shared for K8192 split
    lsr     w9, w21, #30
    cbnz    w9, .Lissue_err_args
    lsl     w21, w21, #2                // M/4 -> M CTAs
.Lissue_shared_ok:
    sub     x28, x0, #GB_SCRATCH_OFF    // root stage
    lsl     x9, x26, #11                // index * 0x800
    add     x19, x28, x9                // current slot base
.else
    sub     x19, x0, #GB_SCRATCH_OFF    // stage base
.endif

    // Program address + prefetch size at QMD +0x80, prefetch addr at +0xEC.
.ifdef GB_RESIDENT
    add     x9, x28, #GB_CODE_OFF
.else
    add     x9, x19, #GB_CODE_OFF
.endif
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
.ifdef GB_RESIDENT
    ldr     x9, =0x04b44800
    add     x9, x9, x14                 // x14 = 0x08, 0x28, or 0x40
.else
    ldr     x9, =GB_QMD90_SHARED
.endif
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

.ifdef GB_RESIDENT
    // Batch path: the ordered PCAS packets in GB_PB_OFF sequence the slots.
    // Each non-tail QMD is independent (DEP0 at +0x2a/+0x30 stays zero from
    // init), keeps its release disabled with clean payload, and does not touch
    // the user semaphore. Only the tail enables RELEASE0 and publishes the
    // sequence. gb_launch_plan restages slot 0 through this non-tail path,
    // then rewrites DEP0 chaining and the tail release in its cache.
    sub     w9, w27, #1
    cmp     w26, w9
    b.eq    .Lissue_tail
    mov     w9, #0x100c
    strh    w9, [x19, #(GB_QMD5_OFF + 0x24)]   // RELEASE0 enable off
    movz    x12, #1
    lsl     x12, x12, #48
    str     x12, [x19, #(GB_QMD5_OFF + 0x48)]  // CWD_MEMBAR_TYPE=L1_SYSMEMBAR, clean payload
    add     x10, x28, #GB_SEM_OFF              // root semaphore
    lsr     x11, x10, #32
    and     x11, x11, #0xff
    str     x11, [x19, #(GB_QMD5_OFF + 0x40)]  // clean release data
    str     w10, [x19, #(GB_QMD5_OFF + 0x3C)]
    mov     w0, #0
    b       .Lissue_epi
.Lissue_tail:
    mov     w9, #0x100d
    strh    w9, [x19, #(GB_QMD5_OFF + 0x24)]   // RELEASE0 enable on
.endif
    // Monotonic release sequence. Patch RELEASE0 addr high byte and payload.
.ifdef GB_RESIDENT
    GB_RELEASE_SEQ x24, w24, x19, x28
.else
    GB_RELEASE_SEQ x24, w24, x19, x19
.endif

.ifdef GB_RESIDENT
    add     x0, x28, #GB_PB_OFF
    lsl     w1, w27, #3                // 8 dwords per slot
.else
    add     x0, x19, #GB_PB_OFF
    mov     w1, #8
.endif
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
.ifdef GB_RESIDENT
    ldp     x27, x28, [sp], #16
.endif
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

.ifdef GB_RESIDENT
// ============================================================================
// gb_launch_batch(x0 = nodes, w1 = count 1..5)
// -> w0 = 0 ok, nonzero error. Each 144-byte node holds args[128], u32 ID at
// 128, grid X at 132, threads X at 136, grid Y at 140. Grid Y may be 1..8
// for ID8 and must be 1 for all other IDs. Each node validates before
// staging its own slot; submission occurs only after all nodes validate.
// ============================================================================
.globl gb_launch_batch
.type gb_launch_batch, %function
gb_launch_batch:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    stp     x19, x20, [sp, #-16]!
    stp     x21, xzr, [sp, #-16]!

    mov     x19, x0
    mov     w20, w1
    sub     w9, w20, #1
    cmp     w9, #4
    b.hi    .Lbatch_err_args
    cbz     x19, .Lbatch_err_args
    mov     w21, #0                    // slot index
.Lbatch_loop:
    ldr     w4, [x19, #140]
    ldr     w0, [x19, #128]
    cmp     w4, #1
    b.eq    .Lbatch_gy_ok
    cmp     w0, #8
    b.ne    .Lbatch_err_args
    sub     w9, w4, #2
    cmp     w9, #6
    b.hi    .Lbatch_err_args
.Lbatch_gy_ok:
    mov     x1, x19
    ldr     w2, [x19, #132]
    ldr     w3, [x19, #136]
    mov     w5, w21
    mov     w6, w20
    bl      .Lissue_slot
    cbnz    w0, .Lbatch_epi
    add     x19, x19, #144
    add     w21, w21, #1
    cmp     w21, w20
    b.ne    .Lbatch_loop
    bl      launch_wait
    b       .Lbatch_epi
.Lbatch_err_args:
    mov     w0, #GB_ERR_ARGS
.Lbatch_epi:
    ldp     x21, xzr, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret
.size gb_launch_batch, .-gb_launch_batch
.endif

// ============================================================================
// Local helpers (AAPCS64, preserve x19-x28)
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
.ifdef GB_RESIDENT
// ============================================================================
// gb_launch_plan(x0 = immutable nodes @144B, w1 = count 1..1280,
//                x2 = caller-owned 32-byte cache storage, initially zero)
// -> w0 = 0 ok, nonzero error. Synchronous, grid Y = 1 only.
// Nodes and cache must be 8-byte aligned; cache storage is unique per list
// pointer and count.
// First call validates all nodes and captures cbuf/QMD DEP0-chain records in
// one dedicated 4 KiB-rounded coherent allocation plus one 8-dword PCAS packet.
// Later calls with the same list pointer and count patch only the tail release
// sequence and submit only the first PCAS packet.
// ============================================================================
.globl gb_launch_plan
.hidden gb_launch_plan
.type gb_launch_plan, %function
gb_launch_plan:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]

    cbz     x0, .Lplan_err_args
    cbz     x2, .Lplan_err_args
    sub     w9, w1, #1
    cmp     w9, #(GB_PLAN_MAX_NODES - 1)
    b.hi    .Lplan_err_args
    tst     x0, #7
    b.ne    .Lplan_err_args
    tst     x2, #7
    b.ne    .Lplan_err_args

    mov     x19, x0                     // nodes base
    mov     w20, w1                     // count (zero-extended)
    mov     x21, x2                     // cache storage

    ldr     x9, [x21, #0]
    ldr     x10, [x21, #8]
    ldr     x11, [x21, #16]
    ldr     x12, [x21, #24]
    ldr     x13, =GB_PLAN_TAG
    cmp     x12, x13
    b.ne    .Lplan_not_init

    // Replay cache must match the same list pointer and count.
    cmp     x9, x19
    b.ne    .Lplan_err_args
    mov     w14, w20
    cmp     x10, x14
    b.ne    .Lplan_err_args
    cbz     x11, .Lplan_err_args
    tst     x11, #0xfff
    b.ne    .Lplan_err_args
    lsr     x15, x11, #40
    cbnz    x15, .Lplan_err_args
    lsl     x15, x20, #11              // 0x800 * count
    add     x15, x15, #32              // + first PCAS packet
    add     x15, x15, #0xfff
    lsr     x15, x15, #12
    lsl     x15, x15, #12              // rounded total
    add     x16, x11, x15
    lsr     x16, x16, #40
    cbnz    x16, .Lplan_err_args
    mov     x23, x11
    mov     w25, #1                     // replay path
    b       .Lplan_common

.Lplan_not_init:
    orr     x14, x9, x10
    orr     x14, x14, x11
    orr     x14, x14, x12
    cbnz    x14, .Lplan_err_args
    mov     w25, #0                     // init path

.Lplan_common:
    adrp    x9, gb_fatal
    ldrb    w10, [x9, :lo12:gb_fatal]
    cbz     w10, .Lplan_not_fatal
    mov     w0, w10
    b       .Lplan_ret
.Lplan_not_fatal:
    adrp    x9, gb_pend
    ldr     x10, [x9, :lo12:gb_pend]
    cbz     x10, .Lplan_not_busy
    mov     w0, #GB_ERR_BUSY
    b       .Lplan_ret
.Lplan_not_busy:
    bl      gb_scratch
    cbz     x0, .Lplan_scratch_fail
    sub     x22, x0, #GB_SCRATCH_OFF    // root stage base
    cbnz    w25, .Lplan_launch

    // First call validates every node before allocating (grid Y must be 1).
    // w5=0 and w6=2 select .Lissue_slot's non-tail path: validation never
    // enables RELEASE0 or advances gb_seq.
    mov     x24, x19
    mov     w26, w20
.Lplan_val_loop:
    ldr     w4, [x24, #140]
    cmp     w4, #1
    b.ne    .Lplan_err_args
    ldr     w0, [x24, #128]
    ldr     w2, [x24, #132]
    ldr     w3, [x24, #136]
    mov     x1, x24
    mov     w5, #0
    mov     w6, #2
    bl      .Lissue_slot
    cbnz    w0, .Lplan_ret
    add     x24, x24, #144
    subs    w26, w26, #1
    b.ne    .Lplan_val_loop

    // Dedicated area: count * 0x800 slots + one 32-byte PCAS packet, 4K rounded.
    lsl     x27, x20, #11
    add     x27, x27, #32
    add     x27, x27, #0xfff
    lsr     x27, x27, #12
    lsl     x27, x27, #12
    mov     x0, x27
    bl      gb_alloc
    cbz     x0, .Lplan_alloc_fail
    mov     x23, x0
    tst     x23, #0xfff
    b.ne    .Lplan_range_fail
    lsr     x9, x23, #40
    cbnz    x9, .Lplan_range_fail
    add     x10, x23, x27
    lsr     x11, x10, #40
    cbnz    x11, .Lplan_range_fail

    // Zero the whole coherent allocation before capturing any slot.
    mov     x9, x23
    mov     x10, x27
.Lplan_zero:
    stp     xzr, xzr, [x9], #16
    subs    x10, x10, #16
    b.ne    .Lplan_zero

    // Capture each validated node into its 0x800-byte dedicated slot.
    mov     x24, x19
    mov     x27, x23
    mov     w25, #0
.Lplan_cap_loop:
    ldr     w0, [x24, #128]
    ldr     w2, [x24, #132]
    ldr     w3, [x24, #136]
    mov     w4, #1                     // validated grid Y = 1
    mov     x1, x24
    mov     w5, #0
    mov     w6, #2                     // non-tail staging, no release/seq side effects
    bl      .Lissue_slot
    cbnz    w0, .Lplan_ret
    add     x0, x22, #GB_CBUF_OFF
    add     x1, x27, #GB_CBUF_OFF
    mov     x2, #GB_PLAN_CAP_LEN
    bl      copy_bytes32
    // QMD CBUF0 points at this dedicated slot's own cbuf.
    add     x9, x27, #GB_CBUF_OFF
    lsr     x10, x9, #6
    mov     x11, #0x30
    lsl     x11, x11, #51
    orr     x10, x10, x11
    add     x9, x27, #GB_QMD5_OFF
    str     x10, [x9, #0xA8]
    mov     w10, #0x09
    str     w10, [x9, #0xE8]
    // Only the tail enables RELEASE0; non-tail slots chain to the next slot
    // through DEP0. Every slot keeps its copied QMD cache-invalidation fields
    // and CWD_MEMBAR_TYPE.
    sub     w10, w20, #1
    cmp     w25, w10
    b.eq    .Lplan_cap_tail
    mov     w10, #0x100c
    strh    w10, [x9, #0x24]           // RELEASE0 enable off
    mov     w10, #0x13
    strb    w10, [x9, #0x2A]           // DEP0 enable|action|prefetch
    add     x11, x27, #(0x800 + GB_QMD5_OFF)
    lsr     x11, x11, #8
    str     w11, [x9, #0x30]           // DEP0 pointer = next QMD VA >> 8
    movz    x12, #1
    lsl     x12, x12, #48
    str     x12, [x9, #0x48]           // CWD_MEMBAR_TYPE=L1_SYSMEMBAR, clean payload
    add     x10, x22, #GB_SEM_OFF      // root semaphore
    lsr     x11, x10, #32
    and     x11, x11, #0xff
    str     x11, [x9, #0x40]           // clean release data
    str     w10, [x9, #0x3C]
    b       .Lplan_cap_next
.Lplan_cap_tail:
    mov     w10, #0x100d
    strh    w10, [x9, #0x24]           // RELEASE0 enable on
    strb    wzr, [x9, #0x2A]           // clear DEP0 control incl force
    str     wzr, [x9, #0x30]           // clear DEP0 pointer
.Lplan_cap_next:
    add     x24, x24, #144
    add     x27, x27, #0x800
    add     w25, w25, #1
    cmp     w25, w20
    b.lo    .Lplan_cap_loop

    // Capture the first PCAS packet once after full capture; retarget it to
    // dedicated slot 0.
    lsl     x28, x20, #11
    add     x28, x23, x28              // dedicated packet after slots
    add     x0, x22, #GB_PB_OFF
    mov     x1, x28
    mov     x2, #32
    bl      copy_bytes32
    add     x9, x23, #GB_QMD5_OFF
    lsr     x9, x9, #8
    str     w9, [x28, #20]

    // Publish the cache after all records and packet are captured.
    str     x19, [x21, #0]
    mov     x9, x20
    str     x9, [x21, #8]
    str     x23, [x21, #16]
    ldr     x9, =GB_PLAN_TAG
    str     x9, [x21, #24]

.Lplan_launch:
    // Tail slot base = base + (count - 1) * 0x800; patch sequence only.
    sub     x24, x20, #1
    lsl     x24, x24, #11
    add     x24, x23, x24
    GB_RELEASE_SEQ x25, w25, x24, x22
    dsb     sy
    lsl     x0, x20, #11
    add     x0, x23, x0                // first PCAS packet after slots
    mov     w1, #8                     // one 8-dword PCAS packet
    bl      gb_submit
    cbnz    w0, .Lplan_fatal_submit
    adrp    x9, gb_pend
    str     x25, [x9, :lo12:gb_pend]
    bl      launch_wait
    b       .Lplan_ret

.Lplan_err_args:
    mov     w0, #GB_ERR_ARGS
    b       .Lplan_ret
.Lplan_scratch_fail:
    adrp    x9, gb_fatal
    ldrb    w10, [x9, :lo12:gb_fatal]
    cbnz    w10, 1f
    mov     w10, #GB_ERR_INIT
    strb    w10, [x9, :lo12:gb_fatal]
1:  mov     w0, w10
    b       .Lplan_ret
.Lplan_alloc_fail:
    mov     w10, #GB_ERR_INIT
    b       .Lplan_fatal
.Lplan_range_fail:
    mov     w10, #GB_ERR_STAGE_RANGE
    b       .Lplan_fatal
.Lplan_fatal_submit:
    mov     w10, #GB_ERR_SUBMIT
.Lplan_fatal:
    adrp    x9, gb_fatal
    strb    w10, [x9, :lo12:gb_fatal]
    mov     w0, w10
.Lplan_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret
.size gb_launch_plan, .-gb_launch_plan
.ltorg
.endif
