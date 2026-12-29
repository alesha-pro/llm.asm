// ============================================================================
// head.S - GB10 (AArch64) QMD v05 single-launch LM head kernel dispatch
//
// Calls the existing hand-assembled SM120 kernel k_gemv_q6k_1w (4 rows/CTA,
// 128 threads, 48 user registers + SM120's 2-register reserve, 1 KiB shared
// memory) with one QMD v05_00 dispatch per 1024-row chunk.
//
//   gb_head(x0 = raw Q6_K output.weight base, x1 = f32 activations[2048],
//           x2 = f32 dst logits, w3 = rows) -> w0 = 0 ok, nonzero error
//
// rows must be a nonzero multiple of 4, at most 248320.  Raw GGUF Q6_K rows
// are copied unchanged (row stride 1680 bytes = 8 * 210) into the 4 MiB
// CPU/GPU-same-VA SYS staging buffer returned by channel.S gb_open().
// Channel state provided by channel.S (.bss):
//   gb_fifo (u64 CPU ptr to the zeroed GPFIFO ring: nvrm.asm defines
//            GPFIFO_NUM_ENTRIES=0x10000, GPFIFO_MASK=0xffff, 0x80000 bytes)
//   gb_put (u64 CPU ptr to USERD GPPut, u32)
//   gb_doorbell (u64 CPU ptr to BAR usermode doorbell incl. +0x90)
//   gb_token (u32 work submit token)
//
// No libc, libcuda, CUDA, ioctl, power/perf control or global cache flush is
// used here.  Offline assembly only; see the Makefile fragment and
// extract_kernel.py in this directory.
//
// QMD v05 field positions follow 00-engine/kernels/sm86/dense/qmd_v5_table.inc
// (generated from NVIDIA open-gpu-doc clc6c0qmd.h / clcec0qmd.h) and the
// translation in gpu_qmd_to_v5 (00-engine/kernels/sm86/dense/nvrm.asm).
// ============================================================================

// Fixed to k_gemv_q6k_1w's SM120 image: the QMD fields and register count
// below are specific to this kernel.
.equ GB_HEAD_SASS_VERSION, 0xA4        // QMD_SASS_SM120 (nvrm_consts.inc)

.ifndef GB_HEAD_SPIN_LIMIT
.equ GB_HEAD_SPIN_LIMIT, 0x10000000    // bounded completion poll (~268M iterations)
.endif
.if (GB_HEAD_SPIN_LIMIT <= 0)
.error "GB_HEAD_SPIN_LIMIT must be positive"
.endif

// ---- Staging layout inside the 4 MiB SYS buffer (256-byte aligned) --------
.equ GB_HEAD_CBUF_OFF,      0x00100    // constant bank 0: 0x300 bytes (768)
.equ GB_HEAD_QMD5_OFF,      0x00400    // QMD v05_00 shadow: 384 bytes
.equ GB_HEAD_PB_OFF,        0x00600    // compute pushbuffer (<= 64 bytes)
.equ GB_HEAD_SEM_OFF,       0x00700    // 64-bit completion semaphore
.equ GB_HEAD_CODE_OFF,      0x01000    // SASS image (<= 4 KiB used)
.equ GB_HEAD_CODE_AREA,     0x01000
.equ GB_HEAD_X_OFF,         0x02000    // 2048 f32 activations (8 KiB)
.equ GB_HEAD_Y_OFF,         0x04000    // 1024 f32 logits (4 KiB)
.equ GB_HEAD_W_OFF,         0x05000    // 1024 Q6_K rows (0x1A4000 bytes)
.equ GB_HEAD_STAGE_USED,    0x01A9000  // W_OFF + 1024 * 1680

.equ GB_HEAD_CHUNK_ROWS,    1024
.equ GB_HEAD_K,             2048
.equ GB_HEAD_ROW_BYTES,     1680       // (2048/256) * 210 bytes
.equ GB_HEAD_ACT_BYTES,     8192       // 2048 * 4
.equ GB_HEAD_MAX_ROWS,      248320

// ---- Error codes ----------------------------------------------------------
.equ GB_ERR_ARGS,           1
.equ GB_ERR_OPEN,           2
.equ GB_ERR_CHANNEL,        3
.equ GB_ERR_STAGE_RANGE,    4
.equ GB_ERR_INIT,           5
.equ GB_ERR_SUBMIT,         6
.equ GB_ERR_TIMEOUT,        7

// ---- Pushbuffer method constants ------------------------------------------
.equ GB_CLASS_COMPUTE,      0x0000CEC0 // BLACKWELL_COMPUTE_B
.equ GB_SEM_EXEC_REL64,     0x01100001
.equ GB_INV_ALL_CACHES,     0x00001011 // INSTRUCTION | GLOBAL_DATA | CONSTANT
.equ GB_PCAS_PREFETCH,      9
.equ GB_LOCAL_MEM_WIN_HI,   0x00007293 // GPU_LOCAL_MEM_WINDOW = 0x729300000000
.equ GB_SHARED_MEM_WIN_HI,  0x00007294 // GPU_SHARED_MEM_WINDOW = 0x729400000000

// NVM_HDR(subc, mthd, cnt): (2 << 28) | (cnt << 16) | (subc << 13) | (mthd >> 2)
.equ GB_HDR_SET_OBJECT,     0x20012000 // subc 1, mthd 0x0000, cnt 1
.equ GB_HDR_LOCAL_WIN,      0x200221EC // subc 1, mthd 0x07b0, cnt 2
.equ GB_HDR_SHARED_WIN,     0x200220A8 // subc 1, mthd 0x02a0, cnt 2
.equ GB_HDR_SEM_ADDR,       0x20050017 // subc 0, mthd 0x005c, cnt 5
.equ GB_HDR_NON_STALL,      0x20010008 // subc 0, mthd 0x0020, cnt 1
.equ GB_HDR_INV_SHADER,     0x200125A6 // subc 1, mthd 0x1698, cnt 1
.equ GB_HDR_INV_SKED,       0x200120A6 // subc 1, mthd 0x0298, cnt 1
.equ GB_HDR_SEND_PCAS,      0x200120AD // subc 1, mthd 0x02b4, cnt 1
.equ GB_HDR_SEND_SIG_PCAS2, 0x200120B0 // subc 1, mthd 0x02c0, cnt 1

.section .rodata
.balign 256
.include "gb_head_kernel.inc"

.if (gb_head_sass_size <= 0)
.error "empty k_gemv_q6k_1w extraction"
.endif
.if (gb_head_sass_size > GB_HEAD_CODE_AREA)
.error "k_gemv_q6k_1w exceeds GB_HEAD_CODE_AREA"
.endif
.if (gb_head_sass_size & 31)
.error "k_gemv_q6k_1w size must be a multiple of 32 bytes"
.endif

.section .bss
.balign 8
gb_head_stage:   .space 8              // 256-byte aligned staging arena
gb_head_ready:   .space 1              // one-time init complete
gb_head_fatal:   .space 1              // sticky fatal error (0 = none)
.balign 8
gb_head_seq:     .space 8              // monotonic GPFIFO/QMD release value

.section .text
.balign 4

// ============================================================================
// gb_head(x0=weights, x1=activations, x2=dst logits, w3=rows) -> w0=0/error
// ============================================================================
.globl gb_head
.type gb_head, %function
gb_head:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!
    stp     x27, x28, [sp, #-16]!

    // Validate rows and pointers before touching gb_open or staging.
    mov     w22, w3
    cbz     x22, .Lerr_args
    tst     x22, #3
    b.ne    .Lerr_args
    ldr     x9, =GB_HEAD_MAX_ROWS
    cmp     x22, x9
    b.hi    .Lerr_args
    cbz     x0, .Lerr_args
    cbz     x1, .Lerr_args
    cbz     x2, .Lerr_args
    mov     x19, x0                // raw Q6_K output.weight base
    mov     x20, x1                // f32 activations[2048]
    mov     x21, x2                // f32 dst logits

    // Any failure after the one-time gb_open()/init is sticky: the channel or
    // staging may still be referenced by the GPU, so later calls must not
    // reuse it.  Argument errors remain non-fatal.
    adrp    x9, gb_head_fatal
    ldrb    w10, [x9, :lo12:gb_head_fatal]
    cbz     w10, .Lcheck_stage
    mov     w0, w10
    b       .Lepilogue

.Lcheck_stage:
    adrp    x9, gb_head_stage
    ldr     x24, [x9, :lo12:gb_head_stage]
    cbz     x24, .Lfirst_call
    adrp    x9, gb_head_ready
    ldrb    w10, [x9, :lo12:gb_head_ready]
    cbnz    w10, .Lhave_stage
    b       .Lfatal_init

.Lfirst_call:
    // One-time gb_open() attempt.  A failed attempt sets the sticky fatal
    // state, so gb_open is never retried.
    bl      gb_open
    cbz     x0, .Lfatal_open
    adds    x9, x0, #255
    b.cs    .Lfatal_stage
    bic     x24, x9, #0xff         // align arena up to 256 bytes
    cbz     x24, .Lfatal_stage
    lsr     x10, x24, #40
    cbnz    x10, .Lfatal_stage     // QMD RELEASE0/PCAS need VA < 2^40
    ldr     x10, =GB_HEAD_STAGE_USED
    add     x10, x24, x10
    lsr     x11, x10, #40
    cbnz    x11, .Lfatal_stage

    adrp    x9, gb_head_stage
    str     x24, [x9, :lo12:gb_head_stage]

    // Channel state must exist before any submission.
    adrp    x9, gb_fifo
    ldr     x10, [x9, :lo12:gb_fifo]
    cbz     x10, .Lfatal_channel
    adrp    x9, gb_put
    ldr     x10, [x9, :lo12:gb_put]
    cbz     x10, .Lfatal_channel
    adrp    x9, gb_doorbell
    ldr     x10, [x9, :lo12:gb_doorbell]
    cbz     x10, .Lfatal_channel

    // ---- One-time scratch, QMD v05, compute init PB -----------------------
    // Zero QMD/cbuf/pushbuffer/semaphore area (0x000..0xFFF).
    mov     x9, x24
    mov     x10, #0x1000
.Lzero:
    stp     xzr, xzr, [x9], #16
    subs    x10, x10, #16
    b.ne    .Lzero

    // Copy the extracted k_gemv_q6k_1w SASS image into staging.
    adrp    x0, gb_head_sass
    add     x0, x0, :lo12:gb_head_sass
    add     x1, x24, #GB_HEAD_CODE_OFF
    mov     x2, #gb_head_sass_size
    bl      copy_bytes32

    // cbuf0 driver window headers (gpu_fill_qmd_base / nvrm.asm).
    add     x9, x24, #GB_HEAD_CBUF_OFF
    movz    x10, #0x7294, lsl #32
    str     x10, [x9, #0x18]
    movz    x10, #0x7293, lsl #32
    str     x10, [x9, #0x20]
    movz    x10, #0xfdc0
    movk    x10, #0x00ff, lsl #16
    str     x10, [x9, #0x28]

    // ---- QMD v05_00 template (384 bytes, zeroed above) -------------------
    // Byte 0x10: GROUP_ID=0x3f (bits 144..149), TYPE=GRID_CTA=2 (bit 151).
    ldr     x9, =0x00000000013f0000
    str     x9, [x24, #(GB_HEAD_QMD5_OFF + 0x10)]
    // Byte 0x20: RELEASE0 ENABLE=1, SIZE=2 (bits 288..290), MEMBAR=1 (291),
    //            PAYLOAD64B=1 (300).
    ldr     x9, =0x0000100d00000000
    str     x9, [x24, #(GB_HEAD_QMD5_OFF + 0x20)]

    // QMD PROGRAM_ADDRESS_SHIFTED4 (bit 1024) and PREFETCH_SIZE (bit 1077).
    add     x10, x24, #GB_HEAD_CODE_OFF
    lsr     x10, x10, #4
    mov     x11, #gb_head_sass_size
    lsr     x11, x11, #8
    cbnz    x11, 1f
    mov     x11, #1
1:  mov     x12, #0x1ff
    cmp     x11, x12
    b.ls    2f
    mov     x11, x12
2:  lsl     x11, x11, #(1077 - 1024)
    orr     x10, x10, x11
    str     x10, [x24, #(GB_HEAD_QMD5_OFF + 0x80)]

    // Byte 0x88: CTA(128,1,1), REGISTER_COUNT=50 (bits 1128..1136),
    //            BARRIER_COUNT=1 (bit 1137).
    ldr     x9, =0x0002320100010080
    str     x9, [x24, #(GB_HEAD_QMD5_OFF + 0x88)]
    // Byte 0x90: SHARED_MEMORY_SIZE_SHIFTED7=8, MIN=9, MAX=0x1a, TARGET=9.
    ldr     x9, =0x0000000004b44808
    str     x9, [x24, #(GB_HEAD_QMD5_OFF + 0x90)]
    // GRID_HEIGHT=1 (bit 1280), GRID_DEPTH=1 (bit 1312).
    ldr     x9, =0x0000000100000001
    str     x9, [x24, #(GB_HEAD_QMD5_OFF + 0xA0)]

    // CONSTANT_BUFFER_ADDR_SHIFTED6 (bit 1344) with SIZE_SHIFTED4=0x30
    // (bit 1395), VALID=1 (bit 1856), INVALIDATE=1 (bit 1859), and
    // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED (bit 1888).
    add     x10, x24, #GB_HEAD_CBUF_OFF
    lsr     x10, x10, #6
    mov     x11, #0x30
    lsl     x11, x11, #(1395 - 1344)
    orr     x10, x10, x11
    str     x10, [x24, #(GB_HEAD_QMD5_OFF + 0xA8)]
    add     x10, x24, #GB_HEAD_CODE_OFF
    lsr     x10, x10, #8
    movz    x11, #0x09             // CBUF0_VALID | CBUF0_INVALIDATE
    orr     x11, x11, x10, lsl #32 // prefetch addr lower at byte 236
    str     x11, [x24, #(GB_HEAD_QMD5_OFF + 0xE8)]

    // Byte 0x38..0x3F: SASS_VERSION, API_CALL_LIMIT=1, SAMPLER_INDEX=1,
    // QMD_MAJOR_VERSION=5, INVALIDATE_SHADER_DATA_CACHE=1, plus the low
    // 32 bits of RELEASE0_ADDRESS (bit 480 starts at byte 60).
    add     x10, x24, #GB_HEAD_SEM_OFF
    movz    w9, #(0x0300 | GB_HEAD_SASS_VERSION)
    movk    w9, #0x0850, lsl #16
    mov     w11, w10
    orr     x9, x9, x11, lsl #32
    str     x9, [x24, #(GB_HEAD_QMD5_OFF + 0x38)]

    // ---- One-time compute subchannel init PB (SET_OBJECT + windows + sem) -
    // Mirrors nvrm.asm gpu_init step 14 and bmb_m2 m2_compute_init.  No
    // SET_SHADER_LOCAL_MEM_A/NT: this kernel's QMD requests 0 local memory
    // and channel.S exposes no LMEM arena.  The host semaphore lives in the
    // SYS staging semaphore slot.
    adrp    x9, gb_head_seq
    ldr     x27, [x9, :lo12:gb_head_seq]
    add     x27, x27, #1
    str     x27, [x9, :lo12:gb_head_seq]

    add     x10, x24, #GB_HEAD_SEM_OFF
    add     x26, x24, #GB_HEAD_PB_OFF
    ldr     w9, =GB_HDR_SET_OBJECT
    str     w9, [x26, #0]
    ldr     w9, =GB_CLASS_COMPUTE
    str     w9, [x26, #4]
    ldr     w9, =GB_HDR_LOCAL_WIN
    str     w9, [x26, #8]
    ldr     w9, =GB_LOCAL_MEM_WIN_HI
    str     w9, [x26, #12]
    str     wzr, [x26, #16]
    ldr     w9, =GB_HDR_SHARED_WIN
    str     w9, [x26, #20]
    ldr     w9, =GB_SHARED_MEM_WIN_HI
    str     w9, [x26, #24]
    str     wzr, [x26, #28]
    ldr     w9, =GB_HDR_SEM_ADDR
    str     w9, [x26, #32]
    mov     w11, w10
    str     w11, [x26, #36]        // sem_va low
    lsr     x11, x10, #32
    str     w11, [x26, #40]        // sem_va high
    mov     w11, w27
    str     w11, [x26, #44]        // payload low
    lsr     x11, x27, #32
    str     w11, [x26, #48]        // payload high
    ldr     w9, =GB_SEM_EXEC_REL64
    str     w9, [x26, #52]
    ldr     w9, =GB_HDR_NON_STALL
    str     w9, [x26, #56]
    str     wzr, [x26, #60]

    add     x0, x24, #GB_HEAD_PB_OFF
    mov     w1, #16
    bl      gb_submit
    cbnz    w0, .Lfatal_init
    add     x0, x24, #GB_HEAD_SEM_OFF
    mov     x1, x27
    bl      gb_wait_sem
    cbnz    w0, .Lfatal_init

    // ---- One-time compute launch PB (INV_SHADER + INV_SKED + SEND_PCAS) --
    add     x26, x24, #GB_HEAD_PB_OFF
    ldr     w9, =GB_HDR_INV_SHADER
    str     w9, [x26, #0]
    ldr     w9, =GB_INV_ALL_CACHES
    str     w9, [x26, #4]
    ldr     w9, =GB_HDR_INV_SKED
    str     w9, [x26, #8]
    str     wzr, [x26, #12]
    ldr     w9, =GB_HDR_SEND_PCAS
    str     w9, [x26, #16]
    add     x10, x24, #GB_HEAD_QMD5_OFF
    lsr     x10, x10, #8
    str     w10, [x26, #20]        // qmd5 VA >> 8 (VA < 2^40)
    ldr     w9, =GB_HDR_SEND_SIG_PCAS2
    str     w9, [x26, #24]
    ldr     w9, =GB_PCAS_PREFETCH
    str     w9, [x26, #28]

    adrp    x9, gb_head_ready
    mov     w10, #1
    strb    w10, [x9, :lo12:gb_head_ready]

.Lhave_stage:
    // Copy this call's activations into the staging x buffer.
    mov     x0, x20
    add     x1, x24, #GB_HEAD_X_OFF
    mov     x2, #GB_HEAD_ACT_BYTES
    bl      copy_bytes32

    // ---- Chunked Q6_K raw weight copy + single QMD v05 launch per chunk --
    mov     x23, #0                // row_start
.Lchunk_loop:
    sub     x25, x22, x23          // remaining rows
    mov     x9, #GB_HEAD_CHUNK_ROWS
    cmp     x25, x9
    b.ls    3f
    mov     x25, x9                // chunk_rows = min(1024, remaining)
3:
    // Copy raw GGUF Q6_K rows unchanged: row_start * 1680 bytes.
    mov     x9, #GB_HEAD_ROW_BYTES
    mul     x10, x23, x9
    add     x0, x19, x10
    add     x1, x24, #GB_HEAD_W_OFF
    mul     x2, x25, x9
    bl      copy_bytes32

    // Constant bank 0 kernel arguments (k_gemv_q6k_1w layout).
    add     x26, x24, #GB_HEAD_CBUF_OFF
    add     x9, x24, #GB_HEAD_W_OFF
    str     x9, [x26, #0x160]      // w_va
    add     x9, x24, #GB_HEAD_X_OFF
    str     x9, [x26, #0x168]      // x_va
    add     x9, x24, #GB_HEAD_Y_OFF
    str     x9, [x26, #0x170]      // y_va
    str     w25, [x26, #0x178]     // M = chunk_rows
    mov     w9, #GB_HEAD_K
    str     w9, [x26, #0x17C]      // K = 2048
    mov     w9, #GB_HEAD_ROW_BYTES
    str     w9, [x26, #0x180]      // row_stride = 1680
    str     wzr, [x26, #0x184]     // add_res = 0

    // GRID_WIDTH = chunk_rows / 4 at QMD bit 1248 (qword byte 0x98 high).
    lsr     x9, x25, #2
    lsl     x9, x9, #32
    str     x9, [x24, #(GB_HEAD_QMD5_OFF + 0x98)]

    // Monotonic release sequence; patch QMD RELEASE0 address high byte /
    // 64-bit payload in qwords at byte 0x40 and 0x48.
    adrp    x9, gb_head_seq
    ldr     x27, [x9, :lo12:gb_head_seq]
    add     x27, x27, #1
    str     x27, [x9, :lo12:gb_head_seq]
    add     x10, x24, #GB_HEAD_SEM_OFF
    lsr     x11, x10, #32
    and     x11, x11, #0xff        // RELEASE0_ADDRESS byte 4
    mov     w9, w27
    lsl     x9, x9, #32            // payload lower
    orr     x9, x9, x11
    str     x9, [x24, #(GB_HEAD_QMD5_OFF + 0x40)]
    lsr     x11, x27, #32          // payload upper
    movz    x9, #1
    lsl     x9, x9, #48            // CWD_MEMBAR_TYPE=L1_SYSMEMBAR (byte 78)
    orr     x9, x9, x11
    str     x9, [x24, #(GB_HEAD_QMD5_OFF + 0x48)]

    // Submit one QMD v05 dispatch and wait (bounded) for its release.
    add     x0, x24, #GB_HEAD_PB_OFF
    mov     w1, #8
    bl      gb_submit
    cbnz    w0, .Lfatal_submit
    add     x0, x24, #GB_HEAD_SEM_OFF
    mov     x1, x27
    bl      gb_wait_sem
    cbnz    w0, .Lfatal_timeout

    // Copy this chunk's f32 logits back to the caller's dst buffer.
    add     x0, x24, #GB_HEAD_Y_OFF
    add     x1, x21, x23, lsl #2
    lsl     x2, x25, #2
    bl      copy_f32

    add     x23, x23, x25
    cmp     x23, x22
    b.lo    .Lchunk_loop

    mov     w0, #0
    b       .Lepilogue

.Lerr_args:
    mov     w0, #GB_ERR_ARGS
    b       .Lepilogue
.Lfatal_open:
    mov     w10, #GB_ERR_OPEN
    b       .Lset_fatal
.Lfatal_channel:
    mov     w10, #GB_ERR_CHANNEL
    b       .Lset_fatal
.Lfatal_stage:
    mov     w10, #GB_ERR_STAGE_RANGE
    b       .Lset_fatal
.Lfatal_init:
    mov     w10, #GB_ERR_INIT
    b       .Lset_fatal
.Lfatal_submit:
    mov     w10, #GB_ERR_SUBMIT
    b       .Lset_fatal
.Lfatal_timeout:
    mov     w10, #GB_ERR_TIMEOUT
.Lset_fatal:
    adrp    x9, gb_head_fatal
    strb    w10, [x9, :lo12:gb_head_fatal]
    mov     w0, w10
.Lepilogue:
    ldp     x27, x28, [sp], #16
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret
.size gb_head, .-gb_head

// ============================================================================
// Local helpers (AAPCS64; preserve x19-x28)
// ============================================================================

// copy_bytes32(x0=src, x1=dst, x2=len multiple of 32; normal memory)
// Uses 8-byte accesses only when both pointers are 8-byte aligned so callers
// may pass 4-byte-aligned f32 pointers or a SYS mapping with 4-byte alignment.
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

// copy_f32(x0=src, x1=dst, x2=byte count multiple of 4)
.type copy_f32, %function
copy_f32:
    cbz     x2, .Lcf32_done
.Lcf32_loop:
    ldr     w3, [x0], #4
    str     w3, [x1], #4
    subs    x2, x2, #4
    b.ne    .Lcf32_loop
.Lcf32_done:
    ret
.size copy_f32, .-copy_f32

// gb_submit(x0=pushbuf_va, w1=num_dwords) -> w0=0 ok, GB_ERR_CHANNEL fail
// GPFIFO entry = pushbuf_va | (1 << 41) | (num_dwords << 42); ring slot uses
// GPFIFO_MASK=0xffff (0x10000 entries, nvrm.asm).  Ordering:
//   DSB SY before USERD GPPut, then DSB ST before the MMIO doorbell.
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
// Acquire reads (ldar) and a bounded poll.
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
