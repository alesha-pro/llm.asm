// ============================================================================
// cache.S - Immutable raw-weight cache for GB10 (pure AArch64 GAS)
//
// Repository license: MITNC-1.0 (see LICENSE).
//
// Lazy mode: gb_weights(raw_ptr, size) copies an immutable CPU weight tensor
// to a coherent CPU/GPU-same VA allocated through gb_alloc(). Keys are
// (raw_ptr, size) in an open-addressed static hash table. Small tensors
// bump-allocate in 64 MiB slabs; tensors larger than one slab get one
// dedicated allocation rounded up to 4 KiB. Copy is exact (32-byte units,
// no overread) and leaves the source bytes untouched.
//
// Resident mode (GB_RESIDENT): gb_resident() registers the already validated
// read-only main mapping once through gb_map_readonly(); gb_weights() then
// aliases tensors fully inside that mapping to the GPU VA without copying or
// writing. Total allocated bytes are bounded at 16 GiB. No environment, no
// runtime, one lifetime.
//
// Resident lifetime: gb_preload_gpu is 0 before a preload, the GPU VA after a
// successful preload, or -1 once invalidated or left incomplete. gb_resident
// stores -1 before gb_map_readonly and publishes the GPU VA last; a failure
// keeps -1 so gb_weights() and gb_resident() fail closed without aliasing
// stale CPU pages. q4_load calls gb_cache_begin_load() after it unmaps and
// resets its mapping; if any weight addresses were already cached, the sticky
// -1 makes reloading fail closed and require a fresh process, with no stale
// reuse or retry.
//
// Exports:
//   gb_weights(x0=raw immutable ptr, x1=byte size multiple 32) -> x0 GPU ptr or 0
//   gb_cache_bytes (u64 allocated bytes including slab/page slack; resident
//                   mode: rounded main mapping length)
//   gb_cache_used  (u64 raw payload bytes copied lazily; resident mode:
//                   exact main file length)
//   gb_resident()  (GB_RESIDENT only) -> w0 = 0 ok / 1 rejected
// ============================================================================

.equ GB_SLAB_SIZE,   0x4000000          // 64 MiB
.equ GB_LIMIT_SIZE,  0x400000000        // 16 GiB
.equ GB_SLOTS,       0x20000            // 131072 hash slots
.equ GB_SLOT_BYTES,  32                 // ptr, size, cached ptr, pad

.macro LEA reg, sym
    adrp \reg, \sym
    add  \reg, \reg, :lo12:\sym
.endm

.bss
.balign 8
.globl gb_cache_bytes
.type gb_cache_bytes, %object
.size gb_cache_bytes, 8
gb_cache_bytes:         .space 8
.globl gb_cache_used
.type gb_cache_used, %object
.size gb_cache_used, 8
gb_cache_used:          .space 8
gb_cache_slab_next:     .space 8
gb_cache_slab_end:      .space 8
.ifdef GB_RESIDENT
gb_preload_cpu:         .space 8
// 0 lazy, GPU VA preloaded, -1 invalidated/incomplete (sticky).
gb_preload_gpu:         .space 8
.endif

.balign 32
gb_cache_slots:
    .space GB_SLOTS * GB_SLOT_BYTES
.Lgb_slots_end:

.text
.balign 4

// Copy x2 bytes (nonzero multiple of 32) from x1 (32-byte aligned) to x0.
copy_bytes:
    cmp x2, #64
    b.lo .Lcopy_tail
.Lcopy_64:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x1, x1, #64
    add x0, x0, #64
    sub x2, x2, #64
    cmp x2, #64
    b.hs .Lcopy_64
.Lcopy_tail:
    cbz x2, .Lcopy_done
    ldp q0, q1, [x1]
    stp q0, q1, [x0]
.Lcopy_done:
    ret

.globl gb_weights
.type gb_weights, %function
gb_weights:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]

    mov x19, x0                    // raw ptr (key part 1)
    mov x20, x1                    // size (key part 2)
    cbz x19, .Lfail
    cbz x20, .Lfail
    tst x20, #31
    b.ne .Lfail
    ldr x12, =GB_LIMIT_SIZE
    cmp x20, x12
    b.hi .Lfail

.ifdef GB_RESIDENT
    // Preloaded: alias into the single read-only main mapping when fully inside.
    LEA x9, gb_preload_gpu
    ldr x10, [x9]
    cmn x10, #1
    b.eq .Lfail
    cbz x10, .Lnot_preloaded
    tst x19, #31
    b.ne .Lfail
    LEA x9, gb_preload_cpu
    ldr x11, [x9]
    LEA x9, gb_cache_used
    ldr x12, [x9]
    cbz x12, .Lfail
    sub x13, x19, x11
    cmp x13, x12
    b.hi .Lfail
    sub x12, x12, x13
    cmp x20, x12
    b.hi .Lfail
    add x0, x10, x13
    b .Lret
.Lnot_preloaded:
.endif

    // Static open-addressed (ptr, size) hash table lookup.
    ldr x9, =0x9e3779b97f4a7c15
    ldr x10, =0xbf58476d1ce4e5b9
    mul x11, x20, x9
    eor x11, x11, x19
    eor x11, x11, x11, lsr #32
    mul x11, x11, x10
    eor x11, x11, x11, lsr #29
    ldr x12, =GB_SLOTS - 1
    and x11, x11, x12
    LEA x12, gb_cache_slots
    add x21, x12, x11, lsl #5
    LEA x13, .Lgb_slots_end
    movz w14, #2, lsl #16         // GB_SLOTS probes max

.Lprobe:
    ldr x9, [x21]
    cbz x9, .Lslot_empty
    cmp x9, x19
    b.ne .Lprobe_next
    ldr x9, [x21, #8]
    cmp x9, x20
    b.eq .Lhit
.Lprobe_next:
    add x21, x21, #32
    cmp x21, x13
    csel x21, x12, x21, eq
    subs w14, w14, #1
    b.ne .Lprobe
    b .Lfail                       // table full

.Lhit:
    ldr x0, [x21, #16]
    b .Lret

.Lslot_empty:
    movz x23, #0x400, lsl #16      // x23 = 64 MiB slab size
    cmp x20, x23
    b.hi .Ldedicated

    // Slab path: reuse remaining space in the current slab when it fits.
    LEA x9, gb_cache_slab_next
    ldr x10, [x9]
    LEA x11, gb_cache_slab_end
    ldr x11, [x11]
    sub x12, x11, x10
    cmp x12, x20
    b.hs .Lslab_fit

    // Need a new 64 MiB slab; check 16 GiB bound before allocating.
    LEA x9, gb_cache_bytes
    ldr x10, [x9]
    add x12, x10, x23
    movz x13, #4, lsl #32          // 16 GiB
    cmp x12, x13
    b.hi .Lfail
    mov x0, x23
    bl gb_alloc
    cbz x0, .Lfail
    mov x22, x0                    // destination
    LEA x9, gb_cache_bytes
    ldr x10, [x9]
    add x10, x10, x23
    str x10, [x9]
    add x12, x22, x20
    LEA x9, gb_cache_slab_next
    str x12, [x9]
    add x13, x22, x23
    LEA x9, gb_cache_slab_end
    str x13, [x9]
    b .Lcopy_finish

.Lslab_fit:
    mov x22, x10
    add x12, x10, x20
    LEA x9, gb_cache_slab_next
    str x12, [x9]
    b .Lcopy_finish

.Ldedicated:
    // One dedicated allocation, rounded up to the gb_alloc page granularity.
    add x23, x20, #4095
    lsr x23, x23, #12
    lsl x23, x23, #12
    LEA x9, gb_cache_bytes
    ldr x10, [x9]
    add x12, x10, x23
    movz x13, #4, lsl #32
    cmp x12, x13
    b.hi .Lfail
    mov x0, x23
    bl gb_alloc
    cbz x0, .Lfail
    mov x22, x0
    LEA x9, gb_cache_bytes
    ldr x10, [x9]
    add x10, x10, x23
    str x10, [x9]

.Lcopy_finish:
    mov x0, x22
    mov x1, x19
    mov x2, x20
    bl copy_bytes
    LEA x9, gb_cache_used
    ldr x10, [x9]
    add x10, x10, x20
    str x10, [x9]
    str x19, [x21]
    str x20, [x21, #8]
    str x22, [x21, #16]
    mov x0, x22
    b .Lret

.Lfail:
    mov x0, #0
.Lret:
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
.size gb_weights, .-gb_weights

.ifdef GB_RESIDENT

// Hidden helper for q4_load, called after it unmaps and resets its mapping.
// w0 = 0 only when no weight addresses have been cached yet; otherwise sets
// the sticky -1 sentinel and returns 1, so reloading fails closed and needs a
// fresh process with no stale reuse or retry.
.globl gb_cache_begin_load
.hidden gb_cache_begin_load
.type gb_cache_begin_load, %function
gb_cache_begin_load:
    LEA x9, gb_cache_bytes
    ldr x10, [x9]
    LEA x9, gb_preload_gpu
    ldr x11, [x9]
    orr x12, x10, x11
    cbz x12, .Lgcbl_clean
    mov x10, #-1
    str x10, [x9]
    mov w0, #1
    ret
.Lgcbl_clean:
    mov w0, wzr
    ret
.size gb_cache_begin_load, .-gb_cache_begin_load

.globl gb_resident
.type gb_resident, %function
gb_resident:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #32]
    str x21, [sp, #48]

    bl gb_iq_scratch
    cbz x0, .Lgr_fail

    bl q4_main_span
    cbz x0, .Lgr_fail
    mov x19, x0                    // CPU mapping base
    mov x20, x1                    // exact main length
    tst x19, #4095
    b.ne .Lgr_fail
    cbz x20, .Lgr_fail
    ldr x12, =GB_LIMIT_SIZE        // 16 GiB
    cmp x20, x12
    b.hi .Lgr_fail

    // Round mapping length up to 4 KiB; overflow-free below 16 GiB.
    add x21, x20, #4095
    lsr x21, x21, #12
    lsl x21, x21, #12

    // Reject occupied cache unless this is the same preloaded instance.
    LEA x9, gb_preload_gpu
    ldr x10, [x9]
    cmn x10, #1
    b.eq .Lgr_fail
    cbz x10, .Lgr_check_empty
    LEA x9, gb_preload_cpu
    ldr x11, [x9]
    cmp x11, x19
    b.ne .Lgr_fail
    LEA x9, gb_cache_bytes
    ldr x11, [x9]
    cmp x11, x21
    b.ne .Lgr_fail
    LEA x9, gb_cache_used
    ldr x11, [x9]
    cmp x11, x20
    b.ne .Lgr_fail
    mov w0, wzr
    b .Lgr_ret

.Lgr_check_empty:
    LEA x9, gb_cache_bytes
    ldr x11, [x9]
    cbnz x11, .Lgr_fail
    LEA x9, gb_cache_used
    ldr x11, [x9]
    cbnz x11, .Lgr_fail

    // Incomplete until the map succeeds. Failure leaves the sticky sentinel so
    // no retry or fallback can alias stale CPU pages; publish the VA last.
    LEA x9, gb_preload_gpu
    mov x10, #-1
    str x10, [x9]

    // Map the validated main file read-only into the GPU address space.
    mov x0, x19
    mov x1, x21
    bl gb_map_readonly
    cbz x0, .Lgr_fail
    mov x11, x0                    // GPU alias

    LEA x9, gb_preload_cpu
    str x19, [x9]
    LEA x9, gb_cache_bytes
    str x21, [x9]
    LEA x9, gb_cache_used
    str x20, [x9]
    LEA x9, gb_preload_gpu
    str x11, [x9]                  // publish last

    mov w0, wzr
    b .Lgr_ret

.Lgr_fail:
    mov w0, #1
.Lgr_ret:
    ldr x21, [sp, #48]
    ldp x19, x20, [sp, #32]
    ldp x29, x30, [sp], #64
    ret
.size gb_resident, .-gb_resident
.endif

.section .note.GNU-stack,"",%progbits
