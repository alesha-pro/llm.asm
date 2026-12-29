/* The static AArch64 harness reads (layer, slot, type, K, rows) records
 * from gb10_cases.inc. Layer 99 ends the list. Each case writes N floats
 * for q4_gemv and each of two GB10 runs. The last three 32-byte records
 * cover experts, gate/up and HC. DP_TYPES adds HC pair and tile records.
 * Any failed comparison or unexpected return code exits with status 1.
 */
.equ N, 64

.bss
.balign 64
xvec: .skip 32768
dst: .skip N * 4 * 3
neg: .skip 16
.balign 64
gdst: .skip 65536
refdst: .skip 65536
.balign 64
gatebuf: .skip 16384
comb: .skip 32768
.balign 64
hc_in_down: .skip 8 * 8192 * 4
hc_in_up: .skip 8 * 256 * 4
hc_out: .skip 8 * 8192 * 4
hc_ref: .skip 8192 * 4

.section .rodata
.balign 4
cases:
.include "gb10_cases.inc"
.balign 4
selected:
    .word 0, 7, 31, 73, 128, 163, 211, 255
bad_ids:
    .word 0, 1, 2, 3, 4, 5, 6, 256
.ifdef DP_TYPES
proj_bad:
    .word 0, 15, 0, 21, 40, 14
.pushsection .bss
.balign 16
batch_nodes: .skip 720
.popsection
batch_reject: .word 0, 6, 5, 5
.endif
summary:
    .word 0x47425831            /* magic */
    .word 40                    /* layers */
    .word 3                     /* slots per layer */
    .word 120                   /* grouped calls */
    .word 960                   /* rank comparisons */
    .word 3932160               /* bytes compared */
    .word 1                     /* invalid index=256 checks */
    .word 0                     /* failures */
.balign 4
extra_gu:
    .word 0x47425832            /* magic */
    .word 40                    /* layers */
    .word 80                    /* combined gate/up comparisons */
    .word 1310720               /* exact bytes */
    .word 1                     /* invalid ID=256 checks */
    .word 0                     /* failures */
    .word 0
    .word 0
extra_hc:
    .word 0x47425833            /* magic */
    .word 7                     /* batches 2..8 */
    .word 2                     /* down/up shapes */
    .word 14                    /* batch calls */
    .word 70                    /* scalar comparisons */
    .word 1183280               /* exact bytes */
    .word 6                     /* negative checks */
    .word 0                     /* failures */
.ifdef DP_TYPES
extra_hp:
    .word 0x47425834            /* magic */
    .word 2                     /* layers 0,39 */
    .word 2                     /* slots 1,4 */
    .word 4                     /* pair calls */
    .word 32832                 /* exact bytes */
    .word 1                     /* invalid slot checks */
    .word 0                     /* failures */
    .word 0
extra_ht:
    .word 0x47425835            /* magic */
    .word 2                     /* layers 0,39 */
    .word 2                     /* slots 1,4 */
    .word 144                   /* rows compared */
    .word 1181952               /* exact bytes */
    .word 2                     /* batch rejection checks */
    .word 0                     /* failures */
    .word 0
.balign 8
ffn_cmp:
    .quad g_x, hc_ref, 8192
    .quad g_inj, neg, 16
    .quad g_moe_log, gdst, 1024
    .quad g_shared, refdst, 8192
.endif

.text
.global _start, q4_gpu_error

/* w0=0 iff the 16 bytes at x0 all equal w1. */
sentinel16:
    ldp w9, w10, [x0]
    ldp w11, w12, [x0, #8]
    cmp w9, w1
    ccmp w10, w1, #0, eq
    ccmp w11, w1, #0, eq
    ccmp w12, w1, #0, eq
    cset w0, ne
    ret

/* w0=0 iff x2 bytes at x0 and x1 match; x3 ORs the words from x0. */
cmp_mem:
    mov x3, #0
.Lcm_loop:
    ldr x9, [x0], #8
    ldr x10, [x1], #8
    cmp x9, x10
    b.ne .Lcm_diff
    orr x3, x3, x9
    subs x2, x2, #8
    b.ne .Lcm_loop
    mov w0, #0
    ret
.Lcm_diff:
    mov w0, #1
    ret

/* w0=layer, w1=slot, x2=packed input, x3=packed output, w4=batch,
 * w5=K, w6=M. Compare gb_hc_mm bytes against per-token q4_mm calls.
 * Returns w0=0 when every token is bit-exact and nonzero. */
hc_check_shape:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    mov w19, w0
    mov w20, w1
    mov x21, x2
    mov x22, x3
    mov w23, w4
    mov w24, w5
    mov w25, w6
    mov w0, w19
    mov w1, w20
    mov x2, x21
    mov x3, x22
    mov w4, w23
    bl gb_hc_mm
    cbnz w0, .Lhcs_fail
    mov w26, #0
.Lhcs_tok:
    mul w9, w26, w24
    add x2, x21, x9, lsl #2
    adrp x3, hc_ref
    add x3, x3, :lo12:hc_ref
    mov w0, w19
    mov w1, w20
    mov w4, #0
    bl q4_mm
    mul w10, w26, w25
    add x1, x22, x10, lsl #2
    adrp x0, hc_ref
    add x0, x0, :lo12:hc_ref
    lsl x2, x25, #2
    bl cmp_mem
    cbnz w0, .Lhcs_fail
    cbz x3, .Lhcs_fail
    add w26, w26, #1
    cmp w26, w23
    b.ne .Lhcs_tok
    mov w0, #0
    b .Lhcs_done
.Lhcs_fail:
    mov w0, #1
.Lhcs_done:
    ldp x19, x20, [sp, #16]
    ldp x21, x22, [sp, #32]
    ldp x23, x24, [sp, #48]
    ldp x25, x26, [sp, #64]
    ldp x27, x28, [sp, #80]
    ldp x29, x30, [sp], #96
    ret

/* w0=layer, w1=slot, w4=batch. Require gb_hc_mm rejection with hc_out
 * sentinel bytes untouched. Returns w0=0 on rejection. */
hc_neg_check:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    mov w19, w0
    mov w20, w1
    mov w21, w4
    adrp x9, hc_out
    add x9, x9, :lo12:hc_out
    movz w10, #0x4180, lsl #16
    stp w10, w10, [x9]
    stp w10, w10, [x9, #8]
    mov w0, w19
    mov w1, w20
    adrp x2, hc_in_down
    add x2, x2, :lo12:hc_in_down
    mov x3, x9
    mov w4, w21
    bl gb_hc_mm
    cbz w0, .Lhcn_fail
    adrp x0, hc_out
    add x0, x0, :lo12:hc_out
    movz w1, #0x4180, lsl #16
    bl sentinel16
    b .Lhcn_done
.Lhcn_fail:
    mov w0, #1
.Lhcn_done:
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

.ifdef DP_TYPES
/* Rejecting batch call must fail and leave the 80-byte output sentinel zero;
 * x0=nodes, w1=count, x2=scratch. Returns w0=0 on rejection. */
batch_reject_check:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    mov x19, x0
    mov w20, w1
    mov x21, x2
    add x9, x21, #0x10000
    movi v0.16b, #0
    stp q0, q0, [x9]
    stp q0, q0, [x9, #32]
    str q0, [x9, #64]
    mov x0, x19
    mov w1, w20
    bl gb_launch_batch
    cbz w0, .Lbrc_fail
    add x9, x21, #0x10000
    mov w10, #5
.Lbrc_chk:
    ldp x11, x12, [x9], #16
    orr x11, x11, x12
    cbnz x11, .Lbrc_fail
    subs w10, w10, #1
    b.ne .Lbrc_chk
    mov w0, #0
    b .Lbrc_done
.Lbrc_fail:
    mov w0, #1
.Lbrc_done:
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

/* Resident-only batch regression: layer 0 slot 6 with distinct X/Y nodes;
 * counts 5..1 and post-reject 1 match fresh serial gb_launch bytes over five
 * 16-byte slots and keep unselected slots zero; reject 0/6, null, tail 33,
 * bad tail gridY=2 and absent ID 4. Fifth X starts at scratch+4096. */
batch_check:
    stp x30, xzr, [sp, #-80]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    bl gb_scratch
    cbz x0, .Lbc_fail
    mov x19, x0
    mov w0, #0
    mov w1, #6
    bl q4_tensor
    cbz x0, .Lbc_fail
    mov w9, #2048
    cmp w1, #0
    ccmp w2, w9, #0, eq
    ccmp x4, #0, #0, eq
    b.ne .Lbc_fail
    cmp w3, #4
    b.lo .Lbc_fail
    mov x1, #32768
    bl gb_weights
    cbz x0, .Lbc_fail
    mov x20, x0
    adrp x0, xvec
    add x0, x0, :lo12:xvec
    mov x1, x19
    mov x2, #32768
    bl gb_copy16
    adrp x21, batch_nodes
    add x21, x21, :lo12:batch_nodes
    mov x9, x21
    mov x11, x19
    add x12, x19, #0x10000
    mov w10, #5
    mov w14, #4
    mov w15, #2048
    mov w16, #8192
    mov w17, #128
    mov w13, #1
.Lbc_node:
    str x20, [x9, #0]
    stp x11, x12, [x9, #8]
    stp w14, w15, [x9, #24]
    str w16, [x9, #32]
    stp w14, w17, [x9, #132]
    str w13, [x9, #140]
    add x11, x11, x16
    add x12, x12, #16
    add x9, x9, #144
    subs w10, w10, #1
    b.ne .Lbc_node
    add x9, x19, #1, lsl #12
    str x9, [x21, #584]           /* node 4 X: scratch+4096 overlaps 0/1 */
    mov w20, #5
.Lbc_pos:
    add x9, x19, #0x10000
    movi v0.16b, #0
    stp q0, q0, [x9]
    stp q0, q0, [x9, #32]
    str q0, [x9, #64]
    mov x0, x21
    mov w1, w20
    bl gb_launch_batch
    cbnz w0, .Lbc_fail
    mov w24, #0
    mov x22, x21
    add x23, x19, #0x10000
.Lbc_loop:
    cmp w24, w20
    b.hs .Lbc_unsel
    ldp x11, x12, [x23]
    stp xzr, xzr, [x23]
    stp x11, x12, [sp, #64]
    mov w0, #0
    mov x1, x22
    mov w2, #4
    mov w3, #128
    bl gb_launch
    cbnz w0, .Lbc_fail
    ldp x11, x12, [sp, #64]
    ldp x13, x14, [x23]
    cmp x11, x13
    ccmp x12, x14, #0, eq
    b.ne .Lbc_fail
    orr x13, x11, x12
    cbz x13, .Lbc_fail
    b .Lbc_next
.Lbc_unsel:
    ldp x11, x12, [x23]
    orr x13, x11, x12
    cbnz x13, .Lbc_fail
.Lbc_next:
    add x22, x22, #144
    add x23, x23, #16
    add w24, w24, #1
    cmp w24, #5
    b.ne .Lbc_loop
    subs w20, w20, #1
    b.ne .Lbc_pos
    ldr w9, [sp, #8]
    cbnz w9, .Lbc_ret             /* w0=0 from last gb_launch */
    mov w9, #1
    str w9, [sp, #8]
    mov w9, #33
    str w9, [x21, #704]
    adrp x22, batch_reject
    add x22, x22, :lo12:batch_reject
    mov w20, #0
.Lbc_bad:
    ldr w1, [x22, x20, lsl #2]
    cmp w20, #2
    csel x0, xzr, x21, eq
    mov x2, x19
    bl batch_reject_check
    cbnz w0, .Lbc_fail
    add w20, w20, #1
    cmp w20, #4
    b.ne .Lbc_bad
    /* Clear trailing ID=33, then reject gridY=2 and absent ID=4. */
    str wzr, [x21, #704]
    mov w9, #2
    str w9, [x21, #716]
    mov x0, x21
    mov w1, #5
    mov x2, x19
    bl batch_reject_check
    cbnz w0, .Lbc_fail
    mov w9, #1
    str w9, [x21, #716]
    mov w9, #4
    str w9, [x21, #704]
    mov x0, x21
    mov w1, #5
    mov x2, x19
    bl batch_reject_check
    cbnz w0, .Lbc_fail
    str wzr, [x21, #704]
    mov w20, #1
    b .Lbc_pos
.Lbc_fail:
    mov w0, #1
.Lbc_ret:
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldr x30, [sp], #80
    ret

/* Resident-only gb_hc_pair parity: layers 0/39 slots 1/4 byte-exact against
 * q4_mm + silu_mul + sigmoid and 4-stream mean; reject slot 3 with output
 * sentinels intact, then verify valid calls still pass. */
hc_pair_check:
    stp x29, x30, [sp, #-96]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    adrp x21, xvec
    add x21, x21, :lo12:xvec
    adrp x22, gdst
    add x22, x22, :lo12:gdst
    adrp x23, refdst
    add x23, x23, :lo12:refdst
    adrp x24, comb
    add x24, x24, :lo12:comb
    adrp x25, gatebuf
    add x25, x25, :lo12:gatebuf
    add x26, x25, #8192
    add x27, x25, #4096
    movz w28, #0x4180, lsl #16
    stp w28, w28, [x23]
    stp w28, w28, [x23, #8]
    add x9, x23, #8192
    sub x10, x9, #16
    stp w28, w28, [x10]
    stp w28, w28, [x10, #8]
    stp w28, w28, [x9]
    stp w28, w28, [x9, #8]
    mov w0, #0
    mov w1, #3
    mov x2, x21
    mov x3, x23
    add x4, x23, #8192
    bl gb_hc_pair
    cbz w0, .Lhp_fail
    mov x0, x23
    mov w1, w28
    bl sentinel16
    cbnz w0, .Lhp_fail
    add x0, x23, #8192
    sub x0, x0, #16
    mov w1, w28
    bl sentinel16
    cbnz w0, .Lhp_fail
    add x0, x23, #8192
    mov w1, w28
    bl sentinel16
    cbnz w0, .Lhp_fail
    add x9, x25, #2048
    movz w10, #0x3f80, lsl #16
    mov w11, #256
.Lhp_ones:
    str w10, [x9], #4
    subs w11, w11, #1
    b.ne .Lhp_ones
    mov w19, #0
.Lhp_layer:
    mov w20, #1
.Lhp_slot:
    mov w0, w19
    mov w1, w20
    mov x2, x21
    mov x3, x25
    mov w4, #0
    bl q4_mm
    mov x9, x25
    mov w10, #65
    fmov v1.4s, #0.25
.Lhp_scale:
    ldr q0, [x9]
    fmul v0.4s, v0.4s, v1.4s
    str q0, [x9], #16
    subs w10, w10, #1
    b.ne .Lhp_scale
    ldr q0, [x25, #1024]
    str q0, [x27]
    mov x0, x25
    add x1, x25, #2048
    mov w2, #256
    bl silu_mul
    mov w0, w19
    add w1, w20, #1
    mov x2, x25
    mov x3, x24
    mov w4, #0
    bl q4_mm
    mov x28, x24
    mov w23, #2048
.Lhp_sig:
    ldr q16, [x28]
    fabs v0.4s, v16.4s
    fneg v0.4s, v0.4s
    bl fast_expf
    fmov v17.4s, #1.0
    fcmlt v1.4s, v16.4s, #0.0
    bsl v1.16b, v0.16b, v17.16b
    fadd v0.4s, v0.4s, v17.4s
    fdiv v1.4s, v1.4s, v0.4s
    str q1, [x28], #16
    subs w23, w23, #1
    b.ne .Lhp_sig
    mov x0, x21
    mov x1, x24
    mov x2, x26
    mov w3, #512
    fmov v17.4s, #0.25
.Lhp_mean:
    ldr q0, [x0]
    ldr q1, [x1]
    fmul v16.4s, v0.4s, v1.4s
    ldr q0, [x0, #8192]
    ldr q1, [x1, #8192]
    fmla v16.4s, v0.4s, v1.4s
    ldr q0, [x0, #16384]
    ldr q1, [x1, #16384]
    fmla v16.4s, v0.4s, v1.4s
    ldr q0, [x0, #24576]
    ldr q1, [x1, #24576]
    fmla v16.4s, v0.4s, v1.4s
    fmul v16.4s, v16.4s, v17.4s
    str q16, [x2], #16
    add x0, x0, #16
    add x1, x1, #16
    subs w3, w3, #1
    b.ne .Lhp_mean
    mov w0, w19
    mov w1, w20
    mov x2, x21
    mov x3, x22
    add x4, x22, #8192
    bl gb_hc_pair
    cbnz w0, .Lhp_fail
    mov x0, x22
    mov x1, x26
    mov x2, #8192
    bl cmp_mem
    cbnz w0, .Lhp_fail
    cbz x3, .Lhp_fail
    add x0, x22, #8192
    mov x1, x27
    mov x2, #16
    bl cmp_mem
    cbnz w0, .Lhp_fail
    cbz x3, .Lhp_fail
    cmp w20, #1
    b.ne .Lhp_layer_next
    mov w20, #4
    b .Lhp_slot
.Lhp_layer_next:
    cbnz w19, .Lhp_done
    mov w19, #39
    b .Lhp_layer
.Lhp_done:
    mov w0, #0
    b .Lhp_end
.Lhp_fail:
    mov w0, #1
.Lhp_end:
    ldp x19, x20, [sp, #16]
    ldp x21, x22, [sp, #32]
    ldp x23, x24, [sp, #48]
    ldp x25, x26, [sp, #64]
    ldp x27, x28, [sp, #80]
    ldp x29, x30, [sp], #96
    ret

/* Resident-only gb_hc_tile parity: layers 0/39 slots 1/4, batches 1..8.
 * Fused tile mean (2048 f32) and injection (4 f32) per row byte-match
 * gb_hc_pair on distinct hc_in_down rows; reject batch 0 and 9 with output
 * sentinels intact. */
hc_tile_check:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    adrp    x21, hc_in_down
    add     x21, x21, :lo12:hc_in_down
    adrp    x22, hc_out
    add     x22, x22, :lo12:hc_out
    adrp    x23, hc_ref
    add     x23, x23, :lo12:hc_ref
    add     x24, x22, #65536        /* tile injection bytes */
    add     x25, x23, #8192         /* pair injection bytes */
    mov     w19, #0
.Lht_layer:
    mov     w20, #1
.Lht_slot:
    mov     w26, #1
.Lht_batch:
    mov     w0, w19
    mov     w1, w20
    mov     x2, x21
    mov     x3, x22
    mov     x4, x24
    mov     w5, w26
    bl      gb_hc_tile
    cbnz    w0, .Lht_fail
    mov     w27, #0
.Lht_row:
    mov     w0, w19
    mov     w1, w20
    add     x2, x21, x27, lsl #15   /* row * 8192 f32 */
    mov     x3, x23
    mov     x4, x25
    bl      gb_hc_pair
    cbnz    w0, .Lht_fail
    add     x0, x22, x27, lsl #13   /* row * 2048 f32 */
    mov     x1, x23
    mov     x2, #8192
    bl      cmp_mem
    cbnz    w0, .Lht_fail
    cbz     x3, .Lht_fail
    add     x0, x24, x27, lsl #4    /* row * 16 injection bytes */
    mov     x1, x25
    mov     x2, #16
    bl      cmp_mem
    cbnz    w0, .Lht_fail
    cbz     x3, .Lht_fail
    add     w27, w27, #1
    cmp     w27, w26
    b.lo    .Lht_row
    add     w26, w26, #1
    cmp     w26, #8
    b.ls    .Lht_batch
    cmp     w20, #1
    b.ne    .Lht_next
    mov     w20, #4
    b       .Lht_slot
.Lht_next:
    cbnz    w19, .Lht_neg
    mov     w19, #39
    b       .Lht_layer
.Lht_neg:
    movz    w28, #0x4180, lsl #16
    mov     w26, #0
.Lht_bad:
    stp     w28, w28, [x22]
    stp     w28, w28, [x22, #8]
    stp     w28, w28, [x24]
    stp     w28, w28, [x24, #8]
    mov     w0, #0
    mov     w1, #1
    mov     x2, x21
    mov     x3, x22
    mov     x4, x24
    mov     w5, w26
    bl      gb_hc_tile
    cbz     w0, .Lht_fail
    mov     x0, x22
    mov     w1, w28
    bl      sentinel16
    cbnz    w0, .Lht_fail
    mov     x0, x24
    mov     w1, w28
    bl      sentinel16
    cbnz    w0, .Lht_fail
    cbnz    w26, .Lht_done
    mov     w26, #9
    b       .Lht_bad
.Lht_done:
    mov     w0, #0
    b       .Lht_end
.Lht_fail:
    mov     w0, #1
.Lht_end:
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
.endif

.ifdef DP_TYPES
/* Resident-only gb_project/gb_project_many parity: all 40 layers, GDN
 * qkvz+BA slots 14/15 or attention q/K/V slots 21/22/23, 4-row q4_mm
 * oracle against batches 1..4 on hc_in_down/hc_out, guarding 16 bytes
 * after each output; reject wrong slot/layer via gb_project and batch 0/5
 * via gb_project_many with sentinel intact. */
project_check:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    str     x27, [sp, #80]
    adrp    x21, xvec
    add     x21, x21, :lo12:xvec
    adrp    x22, hc_in_down
    add     x22, x22, :lo12:hc_in_down
    adrp    x24, hc_out
    add     x24, x24, :lo12:hc_out
    movz    w25, #0x4180, lsl #16
    mov     w19, #0
.Lpj_layer:
    and     w9, w19, #3
    cmp     w9, #3
    b.ne    .Lpj_gdn
    mov     x20, #36864
    mov     w23, #21
    b       .Lpj_rows
.Lpj_gdn:
    mov     x20, #49408
    mov     w23, #14
.Lpj_rows:
    mov     w26, #0
.Lpj_row:
    mov     w0, w19
    mov     w1, w23
    mov     x2, x21
    mov     x3, x22
    mov     w4, #0
    bl      q4_mm
    cmp     w23, #14
    b.ne    .Lpj_row_attn
    mov     w0, w19
    mov     w1, #15
    mov     x2, x21
    add     x3, x22, #49152
    mov     w4, #0
    bl      q4_mm
    b       .Lpj_row_next
.Lpj_row_attn:
    mov     w0, w19
    mov     w1, #22
    mov     x2, x21
    add     x3, x22, #32768
    mov     w4, #0
    bl      q4_mm
    mov     w0, w19
    mov     w1, #23
    mov     x2, x21
    add     x3, x22, #32768
    add     x3, x3, #2048
    mov     w4, #0
    bl      q4_mm
.Lpj_row_next:
    add     x21, x21, #8192
    add     x22, x22, x20
    add     w26, w26, #1
    cmp     w26, #4
    b.ne    .Lpj_row
    sub     x21, x21, #32768
    lsl     x9, x20, #2
    sub     x22, x22, x9
    mov     w27, #1
.Lpj_batch:
    mul     x9, x20, x27
    add     x9, x24, x9
    stp     w25, w25, [x9]
    stp     w25, w25, [x9, #8]
    mov     w0, w19
    mov     w1, w23
    mov     x2, x21
    mov     x3, x24
    mov     w4, w27
    bl      gb_project_many
    cbnz    w0, .Lpj_fail
    mov     x0, x24
    mov     x1, x22
    mul     x2, x20, x27
    bl      cmp_mem
    cbnz    w0, .Lpj_fail
    cbz     x3, .Lpj_fail
    mul     x9, x20, x27
    add     x0, x24, x9
    mov     w1, w25
    bl      sentinel16
    cbnz    w0, .Lpj_fail
    add     w27, w27, #1
    cmp     w27, #4
    b.ls    .Lpj_batch
    add     w19, w19, #1
    cmp     w19, #40
    b.ne    .Lpj_layer
    adrp    x22, proj_bad
    add     x22, x22, :lo12:proj_bad
    mov     w20, #3
.Lpj_bad:
    ldr     w0, [x22], #4
    ldr     w1, [x22], #4
    stp     w25, w25, [x24]
    stp     w25, w25, [x24, #8]
    mov     x2, x21
    mov     x3, x24
    bl      gb_project
    cbz     w0, .Lpj_fail
    mov     x0, x24
    mov     w1, w25
    bl      sentinel16
    cbnz    w0, .Lpj_fail
    subs    w20, w20, #1
    b.ne    .Lpj_bad
    mov     w20, #0
.Lpj_many_bad:
    stp     w25, w25, [x24]
    stp     w25, w25, [x24, #8]
    mov     w0, #0
    mov     w1, #14
    mov     x2, x21
    mov     x3, x24
    mov     w4, w20
    bl      gb_project_many
    cbz     w0, .Lpj_fail
    mov     x0, x24
    mov     w1, w25
    bl      sentinel16
    cbnz    w0, .Lpj_fail
    cbnz    w20, .Lpj_neg_done
    mov     w20, #5
    b       .Lpj_many_bad
.Lpj_neg_done:
    mov     w0, #0
    b       .Lpj_end
.Lpj_fail:
    mov     w0, #1
.Lpj_end:
    ldr     x27, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
/* Resident-only slot-4 graph_hc_mix five-node HC/FFN parity:
 * g_x/g_inj/g_moe_log/g_shared byte-exact vs gb_hc_pair + gb_shared_router
 * on all 40 layers, poisoning g_moe_log before the second writer. */
hc_ffn_check:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    str x21, [sp, #32]
    adrp x0, xvec
    add x0, x0, :lo12:xvec
    adrp x1, g_res
    add x1, x1, :lo12:g_res
    mov x2, #32768
    bl gb_copy16
    mov w19, #0
.Lffn_layer:
    mov w0, w19
    mov w1, #3
    mov w2, #4
    mov w3, #5
    mov w4, #1
    bl graph_hc_mix
    adrp x0, g_moe_log
    add x0, x0, :lo12:g_moe_log
    adrp x1, gdst
    add x1, x1, :lo12:gdst
    mov x2, #1024
    bl gb_copy16
    movz w10, #0x7fc0, lsl #16     /* NaN sentinel for g_moe_log */
    adrp x9, g_moe_log
    add x9, x9, :lo12:g_moe_log
    mov w11, #128
.Lffn_poison:
    stp w10, w10, [x9], #8
    subs w11, w11, #1
    b.ne .Lffn_poison
    mov w0, w19
    mov w1, #4
    adrp x2, g_xn
    add x2, x2, :lo12:g_xn
    adrp x3, hc_ref
    add x3, x3, :lo12:hc_ref
    adrp x4, neg
    add x4, x4, :lo12:neg
    bl gb_hc_pair
    cbnz w0, .Lffn_fail
    mov w0, w19
    adrp x1, hc_ref
    add x1, x1, :lo12:hc_ref
    adrp x2, refdst
    add x2, x2, :lo12:refdst
    bl gb_shared_router
    cbnz w0, .Lffn_fail
    adrp x20, ffn_cmp
    add x20, x20, :lo12:ffn_cmp
    mov w21, #4
.Lffn_cmp:
    ldp x0, x1, [x20]
    ldr x2, [x20, #16]
    bl cmp_mem
    cbnz w0, .Lffn_fail
    cbz x3, .Lffn_fail
    add x20, x20, #24
    subs w21, w21, #1
    b.ne .Lffn_cmp
    add w19, w19, #1
    cmp w19, #40
    b.ne .Lffn_layer
    mov w0, #0
    b .Lffn_done
.Lffn_fail:
    mov w0, #1
.Lffn_done:
    ldr x21, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret
.endif

_start:
    ldp x0, x1, [sp, #16]          /* argv[1], argv[2] */
    bl q4_load
    cbnz w0, .Lfail

    adrp x21, xvec
    add x21, x21, :lo12:xvec
    adrp x22, dst
    add x22, x22, :lo12:dst

    /* 8192 distinct deterministic non-zero f32 values in +/-0.03125. */
    mov w9, #0
    mov w11, #40503
    mov w13, #32767
.Lfill:
    mul w12, w9, w11
    ubfx w12, w12, #0, #15
    lsl w12, w12, #1
    sub w12, w12, w13
    scvtf s0, w12, #20
    str s0, [x21, x9, lsl #2]
    add w9, w9, #1
    cmp w9, #8192
    b.lo .Lfill

.ifdef DP_TYPES
    bl project_check
    cbnz w0, .Lfail
    bl batch_check
    cbnz w0, .Lfail
    bl hc_pair_check
    cbnz w0, .Lfail
    bl hc_ffn_check
    cbnz w0, .Lfail
.endif

    adrp x19, cases
    add x19, x19, :lo12:cases
.Lcase:
    ldp w0, w1, [x19]              /* layer, slot */
    cmp w0, #99
    b.eq .Lnegative
    ldr w23, [x19, #8]             /* expected type */
    ldr w24, [x19, #12]            /* K */
    ldr w25, [x19, #16]            /* full rows */
    bl q4_tensor
    cbz x0, .Lfail
    cmp w1, w23
    b.ne .Lfail
    cmp w2, w24
    b.ne .Lfail
    cmp w3, w25
    b.ne .Lfail
    mov x20, x0
    mov w9, #37
    madd x20, x4, x9, x20          /* expert stripe 37 when stride x4 != 0 */

    mov x0, x20
.ifdef DP_TYPES
    movz w9, #(DP_TYPES & 0xffff)
    movk w9, #(DP_TYPES >> 16), lsl #16
    lsr w9, w9, w23
    tst w9, #1
    adrp x1, refx
    add x1, x1, :lo12:refx
    b.ne .Luse_refx
.endif
    mov x1, x21
.ifdef DP_TYPES
.Luse_refx:
.endif
    mov w2, w24
    mov w3, w23
    mov x4, x22
    mov w5, #N
    bl q4_gemv

    mov x25, x22
    mov w26, #2
.Lgb:
    add x25, x25, #(N * 4)
    mov x0, x20
    mov x1, x21
    mov w2, w24
    mov w3, w23
    mov x4, x25
    mov w5, #N
    bl gb_gemv
    cbnz w0, .Lfail
    subs w26, w26, #1
    b.ne .Lgb

    mov x0, #1
    mov x1, x22
    mov x2, #(N * 12)
    bl sys_write_all
    cbnz x0, .Lfail
    add x19, x19, #20
    b .Lcase

.Lnegative:
    adrp x19, cases
    add x19, x19, :lo12:cases
    ldp w0, w1, [x19]
    bl q4_tensor
    cbz x0, .Lfail
    mov x20, x0
    adrp x22, neg
    add x22, x22, :lo12:neg
    movz w27, #0x4180, lsl #16     /* 16.0f sentinel */
    stp w27, w27, [x22]
    stp w27, w27, [x22, #8]

    mov x0, x20
    mov x1, x21
    mov w2, #256
    mov w3, #7                     /* unsupported type */
    mov x4, x22
    mov w5, #4
    bl gb_gemv
    cbz w0, .Lfail
    mov x0, x22
    mov w1, w27
    bl sentinel16
    cbnz w0, .Lfail

    mov x0, x20
    mov x1, x21
    mov w2, #128                   /* unaligned Q4_K K */
    mov w3, #12
    mov x4, x22
    mov w5, #4
    bl gb_gemv
    cbz w0, .Lfail
    mov x0, x22
    mov w1, w27
    bl sentinel16
    cbnz w0, .Lfail

    /* Grouped expert parity over all 40 layers: gate 7, up 8, down 9. */
    adrp x21, xvec
    add x21, x21, :lo12:xvec
    adrp x22, gdst
    add x22, x22, :lo12:gdst
    adrp x23, refdst
    add x23, x23, :lo12:refdst
    adrp x24, selected
    add x24, x24, :lo12:selected

    adrp x9, bad_ids
    add x9, x9, :lo12:bad_ids
    mov w0, #0
    mov w1, #7
    mov x2, x21
    mov x3, x22
    mov x4, x9
    bl gb_experts
    cbz w0, .Lfail

    /* gb_gate_up must reject selected expert ID 256 before launching. */
    adrp x19, comb
    add x19, x19, :lo12:comb
    movz w27, #0x4180, lsl #16
    stp w27, w27, [x19]
    stp w27, w27, [x19, #8]
    adrp x9, bad_ids
    add x9, x9, :lo12:bad_ids
    mov w0, #0
    mov w1, #7
    mov x2, x21
    mov x3, x19
    mov x4, x9
    bl gb_gate_up
    cbz w0, .Lfail
    mov x0, x19
    mov w1, w27
    bl sentinel16
    cbnz w0, .Lfail

.ifdef DP_TYPES
    /* Resident gb_routed must reject selected ID 256 before writing gdst;
     * guard the first and last 16 bytes of the full 65536-byte output. */
    movz w27, #0x4180, lsl #16
    stp w27, w27, [x22]
    stp w27, w27, [x22, #8]
    add x13, x22, #65536
    sub x13, x13, #16
    stp w27, w27, [x13]
    stp w27, w27, [x13, #8]
    adrp x9, bad_ids
    add x9, x9, :lo12:bad_ids
    mov w0, #0
    mov w1, #7
    mov x2, x21
    mov x3, x22
    mov x4, x9
    bl gb_routed
    cbz w0, .Lfail
    mov x0, x22
    mov w1, w27
    bl sentinel16
    cbnz w0, .Lfail
    add x0, x22, #65536
    sub x0, x0, #16
    mov w1, w27
    bl sentinel16
    cbnz w0, .Lfail
.endif

    mov w25, #0                    /* layer */
.Llayer:
    mov w26, #7                    /* slot */
.Lslot:
    mov w0, w25
    mov w1, w26
    bl q4_tensor
    cbz x0, .Lfail
    cmp w26, #9
    b.eq .Lshape9
    cmp w2, #2048
    b.ne .Lfail
    cmp w3, #512
    b.ne .Lfail
    mov w28, #512
    b .Lshape_ok
.Lshape9:
    cmp w2, #512
    b.ne .Lfail
    cmp w3, #2048
    b.ne .Lfail
    mov w28, #2048
.Lshape_ok:
    mov w0, w25
    mov w1, w26
    mov x2, x21
    mov x3, x22
    mov x4, x24
    bl gb_experts
    cbnz w0, .Lfail

    mov x20, x23
    mov w19, #0
.Lrank:
    ldr w4, [x24, x19, lsl #2]
    mov w0, w25
    mov w1, w26
    cmp w26, #9
    b.eq .Lrank9
    mov x2, x21
    b .Lrank_call
.Lrank9:
    add x2, x21, x19, lsl #11      /* 512 f32 per rank slice */
.Lrank_call:
    mov x3, x20
    bl q4_mm
    add x20, x20, x28, lsl #2      /* M f32 per rank */
    add w19, w19, #1
    cmp w19, #8
    b.ne .Lrank

    mov x0, x22
    mov x1, x23
    lsl x2, x28, #5                /* M*8*4 bytes */
    bl cmp_mem
    cbnz w0, .Lfail

    cmp w26, #7
    b.ne .Lnot_l7
    adrp x9, gatebuf
    add x9, x9, :lo12:gatebuf
    mov x10, x22
    mov x11, #2048
.Lcp_gate:
    ldr x12, [x10], #8
    str x12, [x9], #8
    subs x11, x11, #1
    b.ne .Lcp_gate
    b .Lslot_next
.Lnot_l7:
    cmp w26, #8
    b.ne .Lslot_next
    mov w0, w25
    mov w1, #7
    mov x2, x21
    adrp x3, comb
    add x3, x3, :lo12:comb
    mov x4, x24
    bl gb_gate_up
    cbnz w0, .Lfail
    adrp x0, comb
    add x0, x0, :lo12:comb
    adrp x1, gatebuf
    add x1, x1, :lo12:gatebuf
    mov x2, #16384
    bl cmp_mem
    cbnz w0, .Lfail
    adrp x0, comb
    add x0, x0, :lo12:comb
    add x0, x0, #16384
    mov x1, x22
    mov x2, #16384
    bl cmp_mem
    cbnz w0, .Lfail
.ifdef DP_TYPES
    /* comb already holds contiguous gate then up; fuse silu_mul and compare
     * gb_routed 65536-byte down output with gb_experts slot 9 reference. */
    adrp x0, comb
    add x0, x0, :lo12:comb
    add x1, x0, #16384
    mov x2, #4096
    bl silu_mul
    mov w0, w25
    mov w1, #9
    adrp x2, comb
    add x2, x2, :lo12:comb
    mov x3, x23
    mov x4, x24
    bl gb_experts
    cbnz w0, .Lfail
    mov w0, w25
    mov w1, #7
    mov x2, x21
    mov x3, x22
    mov x4, x24
    bl gb_routed
    cbnz w0, .Lfail
    mov x0, x22
    mov x1, x23
    mov x2, #65536
    bl cmp_mem
    cbnz w0, .Lfail
.endif
.Lslot_next:
    add w26, w26, #1
    cmp w26, #10
    b.ne .Lslot
    add w25, w25, #1
    cmp w25, #40
    b.ne .Llayer

    /* Build token-major packed distinct nonzero inputs for batches 0..7. */
    adrp x19, xvec
    add x19, x19, :lo12:xvec
    adrp x20, hc_in_down
    add x20, x20, :lo12:hc_in_down
    mov x15, x20
    mov w9, #0
.Lhc_fd_t:
    mov w10, #0
    mov w12, #37
    mul w12, w9, w12
.Lhc_fd_j:
    add w11, w10, w12
    and w11, w11, #8191
    ldr w14, [x19, x11, lsl #2]
    str w14, [x15], #4
    add w10, w10, #1
    cmp w10, #8192
    b.ne .Lhc_fd_j
    add w9, w9, #1
    cmp w9, #8
    b.ne .Lhc_fd_t
.ifdef DP_TYPES
    bl hc_tile_check
    cbnz w0, .Lfail
.endif

    adrp x20, hc_in_up
    add x20, x20, :lo12:hc_in_up
    mov x15, x20
    mov w9, #0
.Lhc_fu_t:
    mov w10, #0
    mov w12, #37
    mul w12, w9, w12
.Lhc_fu_j:
    add w11, w10, w12
    and w11, w11, #8191
    ldr w14, [x19, x11, lsl #2]
    str w14, [x15], #4
    add w10, w10, #1
    cmp w10, #256
    b.ne .Lhc_fu_j
    add w9, w9, #1
    cmp w9, #8
    b.ne .Lhc_fu_t

    mov w25, #2                    /* batch 2..8; layer=batch */
.Lhc_batch:
    mov w26, w25
    mov w27, #1                    /* down slot 1 (even) or 4 (odd) */
    mov w9, #4
    tst w25, #1
    csel w27, w9, w27, ne
    mov w28, #2                    /* up slot 2 (even) or 5 (odd) */
    mov w9, #5
    tst w25, #1
    csel w28, w9, w28, ne
    mov w0, w26
    mov w1, w27
    adrp x2, hc_in_down
    add x2, x2, :lo12:hc_in_down
    adrp x3, hc_out
    add x3, x3, :lo12:hc_out
    mov w4, w25
    mov w5, #8192
    mov w6, #260
    bl hc_check_shape
    cbnz w0, .Lfail
    mov w0, w26
    mov w1, w28
    adrp x2, hc_in_up
    add x2, x2, :lo12:hc_in_up
    adrp x3, hc_out
    add x3, x3, :lo12:hc_out
    mov w4, w25
    mov w5, #256
    mov w6, #8192
    bl hc_check_shape
    cbnz w0, .Lfail
    add w25, w25, #1
    cmp w25, #9
    b.ne .Lhc_batch

    mov w0, #0
    mov w1, #1
    mov w4, #0
    bl hc_neg_check
    cbnz w0, .Lfail
    mov w0, #0
    mov w1, #1
    mov w4, #9
    bl hc_neg_check
    cbnz w0, .Lfail
    mov w0, #0
    mov w1, #0
    mov w4, #2
    bl hc_neg_check
    cbnz w0, .Lfail
    mov w0, #0
    mov w1, #3
    mov w4, #2
    bl hc_neg_check
    cbnz w0, .Lfail
    mov w0, #0
    mov w1, #7
    mov w4, #2
    bl hc_neg_check
    cbnz w0, .Lfail
    mov w0, #0
    mov w1, #9
    mov w4, #2
    bl hc_neg_check
    cbnz w0, .Lfail

    mov x0, #1
    adrp x1, summary
    add x1, x1, :lo12:summary
    mov x2, #32
    bl sys_write_all
    cbnz x0, .Lfail
    mov x0, #1
    adrp x1, extra_gu
    add x1, x1, :lo12:extra_gu
    mov x2, #32
    bl sys_write_all
    cbnz x0, .Lfail
    mov x0, #1
    adrp x1, extra_hc
    add x1, x1, :lo12:extra_hc
    mov x2, #32
    bl sys_write_all
    cbnz x0, .Lfail
.ifdef DP_TYPES
    mov x0, #1
    adrp x1, extra_hp
    add x1, x1, :lo12:extra_hp
    mov x2, #32
    bl sys_write_all
    cbnz x0, .Lfail
    mov x0, #1
    adrp x1, extra_ht
    add x1, x1, :lo12:extra_ht
    mov x2, #32
    bl sys_write_all
    cbnz x0, .Lfail
.endif
    mov x0, #0
    b .Lexit
.Lfail:
    mov x0, #1
    b .Lexit
q4_gpu_error:
    mov x0, #1
.Lexit:
    mov x8, #93
    svc #0
