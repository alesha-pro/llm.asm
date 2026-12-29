// ============================================================================
// cache.S - Immutable raw-weight cache for GB10 (pure AArch64 GAS)
//
// Repository license: MITNC-1.0 (see LICENSE).
//
// gb_weights(raw_ptr, size) maps an immutable CPU weight tensor to a
// coherent CPU/GPU-same VA allocated through gb_alloc(). Keys are
// (raw_ptr, size) in an open-addressed static hash table. Small tensors
// bump-allocate in 64 MiB slabs; tensors larger than one slab get one
// dedicated allocation rounded up to 4 KiB. Copy is exact (32-byte units,
// no overread) and leaves the source bytes untouched. Total allocated
// bytes are bounded at 16 GiB. No environment, no runtime, one lifetime.
//
// Exports:
//   gb_weights(x0=raw immutable ptr, x1=byte size multiple 32) -> x0 GPU ptr or 0
//   gb_cache_bytes (u64 allocated bytes including slab/page slack)
//   gb_cache_used  (u64 raw payload bytes copied)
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
.equ GB_RESIDENT_LAYERS, 40
.equ GB_RESIDENT_EXPERTS, 256
.equ GB_RESIDENT_SLOT_FIRST, 7
.equ GB_RESIDENT_SLOT_LAST, 9

.globl gb_resident
.type gb_resident, %function
gb_resident:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    str x23, [sp, #48]

    bl gb_iq_scratch
    cbz x0, .Lgr_fail

    mov w19, wzr
.Lgr_layer:
    mov w20, #GB_RESIDENT_SLOT_FIRST
.Lgr_slot:
    mov w0, w19
    mov w1, w20
    bl q4_tensor
    cbz x0, .Lgr_fail
    mov x21, x0
    mov x22, x4
    cbz x22, .Lgr_fail

    mov x23, xzr
.Lgr_expert:
    mul x1, x23, x22
    add x0, x21, x1
    mov x1, x22
    bl gb_weights
    cbz x0, .Lgr_fail
    add x23, x23, #1
    cmp x23, #GB_RESIDENT_EXPERTS
    b.lo .Lgr_expert

    add w20, w20, #1
    cmp w20, #GB_RESIDENT_SLOT_LAST
    b.le .Lgr_slot

    add w19, w19, #1
    cmp w19, #GB_RESIDENT_LAYERS
    b.lo .Lgr_layer

    mov w0, wzr
    b .Lgr_ret

.Lgr_fail:
    mov w0, #1
.Lgr_ret:
    ldr x23, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
.size gb_resident, .-gb_resident
.endif

.section .note.GNU-stack,"",%progbits
