/*
 * GB_RESIDENT whole-layer handoff: plan binding, convolution-history
 * initialisation, PLE staging and single-plan replay of the whole layer.
 * Resident tile prefill expands the bound plan operator-major for 8 positions
 * into ten 4-layer groups using generated per-node tile metadata and
 * per-token arena slices, R, PLE embed and position slots. Each token owns
 * its residual; residuals are not copied back, and only shared history (GDN
 * state/conv and attention K/V) crosses token boundaries.
 */
    .text

/* H layout: 30 GDN states then 10 attention blocks of 0x800080 bytes:
 * K 0x000000..0x3fffff, V 0x400000..0x7fffff, state 0x800000..0x80007f.
 * start_pos is the u32 at state+4; no other state field is touched. */
    .equ GB_ATTN_BASE,      30 * 0x200000
    .equ GB_ATTN_BLOCK,     0x800080
    .equ GB_ATTN_STATE_OFF, 0x800000
    .equ GB_ATTN_POS_OFF,   0x4
    .equ GB_ATTN_POS_FIRST, GB_ATTN_BASE + GB_ATTN_STATE_OFF + GB_ATTN_POS_OFF
    .equ GB_ATTN_LAYERS,    10
    .equ GB_LAYER_UNINIT,   0
    .equ GB_LAYER_READY,    1
    .equ GB_LAYER_FATAL,    2
/* C = GDN conv history [0,0x2d0000) + PLE conv history [0x2d0000,...),
 * followed by the PLE embedding slot at GB_C_EMBED. */
    .equ GB_C_EMBED,        0x318000
    .equ GB_C_SIZE,         0x31a000

    .equ GB_NODE_BYTES,     144
    .equ GB_TILE_TOKENS,    8
    .equ GB_ARENA_SLICE,    0x80000
    .equ GB_ARENA_ALLOC,    (GB_TILE_TOKENS * GB_ARENA_SLICE)
    .equ GB_TILE_RES_STRIDE, 0x8000
    .equ GB_TILE_EMB_STRIDE, 0x2000
    .equ GB_TILE_POS_STRIDE, 0x80
    .equ GB_TILE_RES_BYTES, (GB_TILE_TOKENS * GB_TILE_RES_STRIDE)
    .equ GB_TILE_EMB_OFF,   GB_TILE_RES_BYTES
    .equ GB_TILE_POS_OFF,   (GB_TILE_EMB_OFF + GB_TILE_TOKENS * GB_TILE_EMB_STRIDE)
    .equ GB_TILE_R_BYTES,   (GB_TILE_POS_OFF + GB_TILE_TOKENS * GB_TILE_POS_STRIDE)
    .equ GB_TILE_R_ALLOC,   ((GB_TILE_R_BYTES + 0xfff) & ~0xfff)
    .equ GB_TILE_LAYERS,    40
    .equ GB_TILE_LAST_LAYER, (GB_TILE_LAYERS - 1)
    .equ GB_TILE_GROUP_LAYERS, 4
    .equ GB_TILE_GROUPS,    10
    .equ GB_GROUP_MAX_NODES, 1024
    .equ GB_GROUP_STRIDE,   (GB_GROUP_MAX_NODES * GB_NODE_BYTES)
    .equ GB_KERNEL_QK_NORM_ROPE_KV, 10

    .macro GB_MOV32 reg, val
    movz    \reg, #((\val >> 16) & 0xffff), lsl #16
    movk    \reg, #(\val & 0xffff)
    .endm

    .type gb_decode_blocks, %function
gb_decode_blocks:
    mov     w3, #0                      /* single-token decode mode */
    b       gb_layer_common
    .size gb_decode_blocks, .-gb_decode_blocks

    .type gb_prefill_blocks, %function
gb_prefill_blocks:
    mov     w3, #1                      /* full-tile prefill mode */
    b       gb_layer_common
    .size gb_prefill_blocks, .-gb_prefill_blocks

    .type gb_layer_common, %function
gb_layer_common:
    stp     x29, x30, [sp, #-160]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0                     /* residual / tile source base */
    mov     x20, x1                     /* token history */
    mov     w21, w2                     /* position */
    str     w3, [sp, #144]              /* 0 decode, 1 prefill */

    adrp    x9, gb_layer_state
    add     x9, x9, :lo12:gb_layer_state
    ldr     x10, [x9]
    cmp     x10, #GB_LAYER_UNINIT
    b.eq    .Lgb_plan_init
    cmp     x10, #GB_LAYER_READY
    b.eq    .Lgb_plan_run
    b       .Lgb_plan_fail

.Lgb_plan_init:
    /* Successful --preload only: 0 is legacy lazy, -1 is fatal. */
    adrp    x9, gb_preload_gpu
    add     x9, x9, :lo12:gb_preload_gpu
    ldr     x10, [x9]
    cbz     x10, .Lgb_plan_fail
    cmn     x10, #1
    b.eq    .Lgb_plan_fail
    str     x10, [sp, #96]              /* base 0: main GPU mapping */

    /* Validate immutable node table and cache alignment once at binding. */
    adrp    x9, gb_layer_nodes
    add     x9, x9, :lo12:gb_layer_nodes
    adrp    x10, gb_layer_nodes_end
    add     x10, x10, :lo12:gb_layer_nodes_end
    sub     x10, x10, x9
    tst     x9, #7
    b.ne    .Lgb_plan_fail
    mov     x11, #144
    udiv    x12, x10, x11
    msub    x13, x12, x11, x10
    cbnz    x13, .Lgb_plan_fail
    cbz     x12, .Lgb_plan_fail
    cmp     x12, #1280
    b.hi    .Lgb_plan_fail
    adrp    x14, gb_plan_cache
    add     x14, x14, :lo12:gb_plan_cache
    tst     x14, #7
    b.ne    .Lgb_plan_fail

    bl      gb_iq_scratch
    cbz     x0, .Lgb_plan_fail
    mov     x22, x0                     /* scratch */

    bl      mix_gb_ready                /* x0=H, x1=scratch */
    cbz     x0, .Lgb_plan_fail
    mov     x23, x0
    mov     x27, x1
    cbz     x27, .Lgb_plan_fail
    cmp     x27, x22
    b.ne    .Lgb_plan_fail
    add     x27, x27, #0x180000         /* S = scratch + IQ tables */

    GB_MOV32 x0, GB_ARENA_ALLOC         /* 8 private 0x80000 arena slices */
    bl      gb_alloc_intermediate       /* A GPU-only */
    cbz     x0, .Lgb_plan_fail
    mov     x24, x0

    GB_MOV32 x0, GB_TILE_R_ALLOC
    bl      gb_alloc                    /* R coherent: tiles, embeds, positions */
    cbz     x0, .Lgb_plan_fail
    mov     x25, x0

    movz    x0, #(GB_C_SIZE >> 12)
    lsl     x0, x0, #12
    bl      gb_alloc                    /* C coherent: history + embedding */
    cbz     x0, .Lgb_plan_fail
    mov     x26, x0

    str     x24, [sp, #104]             /* base 1: A */
    str     x25, [sp, #112]             /* base 2: R */
    str     x27, [sp, #120]             /* base 3: S */
    str     x23, [sp, #128]             /* base 4: H */
    str     x26, [sp, #136]             /* base 5: C */

    /* One-time binding of generated pointer fields. */
    adrp    x9, gb_layer_relocs
    add     x9, x9, :lo12:gb_layer_relocs
    adrp    x10, gb_layer_relocs_end
    add     x10, x10, :lo12:gb_layer_relocs_end
    adrp    x11, gb_layer_nodes
    add     x11, x11, :lo12:gb_layer_nodes
    add     x17, sp, #96
.Lgb_reloc_loop:
    cmp     x9, x10
    b.hs    .Lgb_reloc_done
    ldr     w12, [x9], #4
    lsr     w13, w12, #24
    and     w12, w12, #0xffffff
    add     x14, x11, x12
    ldr     x15, [x14]
    ldr     x16, [x17, x13, lsl #3]
    add     x15, x15, x16
    str     x15, [x14]
    b       .Lgb_reloc_loop
.Lgb_reloc_done:

    /* Preload starts with zero GDN and PLE convolution history. Zero
     * exactly C[0, GB_C_EMBED); the embedding slot follows it. */
    mov     x9, x26
    movz    x10, #(GB_C_EMBED >> 16), lsl #16
    movk    x10, #(GB_C_EMBED & 0xffff)
    add     x10, x26, x10
    movi    v0.16b, #0
.Lgb_c_zero:
    stp     q0, q0, [x9], #32
    cmp     x9, x10
    b.ne    .Lgb_c_zero

    adrp    x9, gb_plan_E
    add     x9, x9, :lo12:gb_plan_E
    str     x10, [x9]                   /* embedding destination = C + GB_C_EMBED */

    adrp    x9, gb_plan_R
    add     x9, x9, :lo12:gb_plan_R
    str     x25, [x9]
    adrp    x9, gb_plan_H
    add     x9, x9, :lo12:gb_plan_H
    str     x23, [x9]
    adrp    x9, gb_layer_state
    add     x9, x9, :lo12:gb_layer_state
    mov     w10, #GB_LAYER_READY
    str     w10, [x9]

.Lgb_plan_run:
    ldr     w9, [sp, #144]
    cbnz    w9, .Lgb_tile_run

    /* Entry residual copy: g_res -> R. */
    adrp    x9, gb_plan_R
    add     x9, x9, :lo12:gb_plan_R
    ldr     x23, [x9]
    mov     x0, x19
    mov     x1, x23
    mov     x2, #0x8000
    bl      gb_copy16

    /* Patch all ten attention start_pos fields for this sweep. */
    adrp    x9, gb_plan_H
    add     x9, x9, :lo12:gb_plan_H
    ldr     x9, [x9]
    movz    x10, #(GB_ATTN_POS_FIRST >> 16), lsl #16
    add     x9, x9, x10
    add     x9, x9, #(GB_ATTN_POS_FIRST & 0xffff)
    movz    x11, #(GB_ATTN_BLOCK >> 16), lsl #16
    add     x11, x11, #(GB_ATTN_BLOCK & 0xffff)
    mov     w12, #GB_ATTN_LAYERS
    mov     w13, w21
.Lgb_pos_loop:
    str     w13, [x9]
    add     x9, x9, x11
    subs    w12, w12, #1
    b.ne    .Lgb_pos_loop

    /* Gather this token's PLE embedding into C+0x318000 before the sweep. */
    adrp    x9, gb_plan_E
    add     x9, x9, :lo12:gb_plan_E
    ldr     x0, [x9]
    mov     x1, x20
    mov     w2, w21
    bl      gb_ple_fetch

    /* Whole-sweep replay: one submission for the immutable plan. */
    adrp    x0, gb_layer_nodes
    add     x0, x0, :lo12:gb_layer_nodes
    adrp    x9, gb_layer_nodes_end
    add     x9, x9, :lo12:gb_layer_nodes_end
    sub     x9, x9, x0
    mov     x10, #144
    udiv    x11, x9, x10
    mov     w1, w11
    adrp    x2, gb_plan_cache
    add     x2, x2, :lo12:gb_plan_cache
    bl      gb_launch_plan
    cbnz    w0, .Lgb_plan_fail

    /* Exit residual copy: R -> g_res. */
    mov     x0, x23
    mov     x1, x19
    mov     x2, #0x8000
    bl      gb_copy16
    mov     w0, #0
    b       .Lgb_plan_epi

    /* Resident tile prefill: build private expansion on first tile, then
     * update coherent tile data and replay ten 4-layer groups. */
.Lgb_tile_run:
    adrp    x9, gb_tile_ready
    add     x9, x9, :lo12:gb_tile_ready
    ldr     w10, [x9]
    cbnz    w10, .Lgb_tile_prep
    bl      gb_tile_build
    cbnz    w0, .Lgb_plan_fail

.Lgb_tile_prep:
    adrp    x9, gb_plan_R
    add     x9, x9, :lo12:gb_plan_R
    ldr     x23, [x9]                   /* coherent R base */

    /* Contiguous tile residuals: host x19 -> R [8 * 0x8000]. */
    mov     x0, x19
    mov     x1, x23
    mov     x2, #GB_TILE_RES_BYTES
    bl      gb_copy16

    /* 8 PLE embedding destinations at R + GB_TILE_EMB_OFF. */
    mov     x22, #GB_TILE_EMB_OFF
    add     x22, x23, x22
    mov     w24, #0
.Lgb_tile_emb_loop:
    mov     x0, x22
    mov     x1, x20
    add     w2, w21, w24
    bl      gb_ple_fetch
    add     x22, x22, #GB_TILE_EMB_STRIDE
    add     w24, w24, #1
    cmp     w24, #GB_TILE_TOKENS
    b.lo    .Lgb_tile_emb_loop

    /* 8 128-byte attention position blocks at R + GB_TILE_POS_OFF. */
    mov     x25, #GB_TILE_POS_OFF
    add     x25, x23, x25
    mov     w24, #0
    movi    v0.16b, #0
.Lgb_tile_pos_loop:
    stp     q0, q0, [x25, #0]
    stp     q0, q0, [x25, #32]
    stp     q0, q0, [x25, #64]
    stp     q0, q0, [x25, #96]
    add     w10, w21, w24
    str     w10, [x25, #4]
    add     x25, x25, #GB_TILE_POS_STRIDE
    add     w24, w24, #1
    cmp     w24, #GB_TILE_TOKENS
    b.lo    .Lgb_tile_pos_loop

    /* Launch ten groups of four layers each with private caches. */
    adrp    x23, gb_tile_expand
    add     x23, x23, :lo12:gb_tile_expand
    adrp    x24, gb_group_count
    add     x24, x24, :lo12:gb_group_count
    adrp    x25, gb_tile_cache
    add     x25, x25, :lo12:gb_tile_cache
    mov     w26, #GB_TILE_GROUPS
.Lgb_tile_group_loop:
    mov     x0, x23
    ldr     w1, [x24], #4
    mov     x2, x25
    bl      gb_launch_plan
    cbnz    w0, .Lgb_plan_fail
    add     x23, x23, #GB_GROUP_STRIDE
    add     x25, x25, #32
    subs    w26, w26, #1
    b.ne    .Lgb_tile_group_loop
    adrp    x9, gb_tile_ready
    add     x9, x9, :lo12:gb_tile_ready
    mov     w10, #1
    str     w10, [x9]
    mov     w0, #0
    b       .Lgb_plan_epi

.Lgb_plan_fail:
    adrp    x9, gb_layer_state
    add     x9, x9, :lo12:gb_layer_state
    mov     w10, #GB_LAYER_FATAL
    str     w10, [x9]
    mov     w0, #1
.Lgb_plan_epi:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #160
    ret
    .size gb_layer_common, .-gb_layer_common

/* Build the ten immutable 4-layer group lists from already bound plan nodes.
 * Layout per group: layer, node (original order), token j=0..7.
 * Generated 8-byte metadata (<HBBI: u16 BASE_ARENA mask, u8 tile ID,
 * u8 token_count, u32 tile grid) per plan node selects a tile descriptor
 * (one token-zero node with its tile ID/grid) or eight scalar token nodes;
 * its BASE_ARENA arg mask adds the j<<19 private slice; threads/gy remain
 * unchanged from the source node. A nonzero token_count writes the
 * GB_TILE_TOKENS marker to arg4 high (c0[0x184]). ID31 tile nodes also
 * switch arg10 to one GB_ARENA_SLICE-byte stride over GB_TILE_TOKENS
 * positions.
 * Only R (base 2 offset 0), ID30 arg1 embed pointer, ID10 arg9 /
 * ID32 arg5 attention state pointers and those arena slices change; ID10/32
 * state blocks are shared across attention layers because those kernels only
 * read the start_pos u32. */
    .type gb_tile_build, %function
gb_tile_build:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]

    /* Exactly 40 layer index entries. */
    adrp    x9, gb_layer_index
    add     x9, x9, :lo12:gb_layer_index
    adrp    x10, gb_layer_relocs
    add     x10, x10, :lo12:gb_layer_relocs
    sub     x11, x10, x9
    cmp     x11, #(GB_TILE_LAYERS * 8)
    b.ne    .Ltb_fail

    adrp    x7, gb_layer_nodes
    add     x7, x7, :lo12:gb_layer_nodes
    adrp    x10, gb_layer_nodes_end
    add     x10, x10, :lo12:gb_layer_nodes_end
    tst     x7, #7
    b.ne    .Ltb_fail
    sub     x15, x10, x7              /* nodes bytes */
    mov     x11, #GB_NODE_BYTES
    udiv    x12, x15, x11
    msub    x13, x12, x11, x15
    cbnz    x13, .Ltb_fail
    cbz     x12, .Ltb_fail
    cmp     x12, #1280
    b.hi    .Ltb_fail

    /* Parallel tile metadata must cover every plan node exactly once. */
    adrp    x9, gb_tile_meta
    add     x9, x9, :lo12:gb_tile_meta
    tst     x9, #7
    b.ne    .Ltb_fail
    adrp    x10, gb_tile_meta_end
    add     x10, x10, :lo12:gb_tile_meta_end
    sub     x10, x10, x9
    lsl     x11, x12, #3
    cmp     x10, x11
    b.ne    .Ltb_fail

    adrp    x9, gb_plan_R
    add     x9, x9, :lo12:gb_plan_R
    ldr     x19, [x9]
    adrp    x9, gb_plan_H
    add     x9, x9, :lo12:gb_plan_H
    ldr     x20, [x9]
    adrp    x9, gb_plan_E
    add     x9, x9, :lo12:gb_plan_E
    ldr     x21, [x9]
    cbz     x19, .Ltb_fail
    cbz     x20, .Ltb_fail
    cbz     x21, .Ltb_fail

    adrp    x6, gb_layer_index
    add     x6, x6, :lo12:gb_layer_index
    GB_MOV32 x4, GB_TILE_EMB_OFF
    GB_MOV32 x5, GB_TILE_POS_OFF
    adrp    x22, gb_tile_expand
    add     x22, x22, :lo12:gb_tile_expand
    mov     x23, #0                     /* group */
    mov     x24, #0                     /* layer */
.Ltb_layer:
    cmp     x24, #GB_TILE_LAYERS
    b.hs    .Ltb_ok
    tst     w24, #(GB_TILE_GROUP_LAYERS - 1)
    b.ne    .Ltb_layer_start
    mov     x16, x22                    /* group start dest */
    mov     x17, #0                     /* group node count */
.Ltb_layer_start:
    add     x9, x6, x24, lsl #3
    ldr     w10, [x9]                   /* byte offset */
    ldr     w11, [x9, #4]               /* node count */
    sub     w12, w11, #1
    cmp     w12, #31
    b.hi    .Ltb_fail                   /* count must be 1..32 */
    mov     w12, #GB_NODE_BYTES
    udiv    w13, w10, w12
    msub    w14, w13, w12, w10
    cbnz    w14, .Ltb_fail              /* offset must be node aligned */
    mov     x12, #GB_NODE_BYTES
    mul     x14, x12, x11
    add     x14, x10, x14
    cmp     x14, x15
    b.hi    .Ltb_fail                   /* layer nodes within plan bounds */
    add     x26, x7, x10                /* layer source base */
    mov     x27, x11                    /* remaining nodes in layer */
    adrp    x9, gb_tile_meta
    add     x9, x9, :lo12:gb_tile_meta
    add     x28, x9, x13, lsl #3        /* layer metadata base */

    /* Expected original attention state pointer for this layer. */
    lsr     w13, w24, #2                /* attention rank = layer >> 2 */
    GB_MOV32 x3, GB_ATTN_BLOCK
    mul     x3, x3, x13
    add     x3, x3, x20
    GB_MOV32 x9, (GB_ATTN_BASE + GB_ATTN_STATE_OFF)
    add     x3, x3, x9

.Ltb_node:
    cbz     x27, .Ltb_layer_done
    ldrh    w8, [x28, #0]               /* BASE_ARENA arg-slot mask */
    mov     x25, #0                     /* token j */
.Ltb_token:
    cmp     x25, #GB_TILE_TOKENS
    b.hs    .Ltb_node_done
    cmp     x17, #GB_GROUP_MAX_NODES
    b.hs    .Ltb_fail                   /* group capacity exceeded */
    lsl     x0, x25, #15
    add     x0, x0, x19                 /* R base + j*0x8000 */
    lsl     x1, x25, #13
    add     x1, x1, x19
    add     x1, x1, x4                  /* embed dest + j*0x2000 */
    lsl     x2, x25, #7
    add     x2, x2, x19
    add     x2, x2, x5                  /* position block + j*0x80 */

    ldp     q0, q1, [x26, #0]
    ldp     q2, q3, [x26, #32]
    ldp     q4, q5, [x26, #64]
    ldp     q6, q7, [x26, #96]
    ldr     q16, [x26, #128]
    stp     q0, q1, [x22, #0]
    stp     q2, q3, [x22, #32]
    stp     q4, q5, [x22, #64]
    stp     q6, q7, [x22, #96]
    str     q16, [x22, #128]

    /* Private arena slice: only BASE_ARENA fields take +j<<19. */
    lsl     x9, x25, #19
    mov     w10, w8
    cbz     w10, .Ltb_arena_done
    cbz     x9, .Ltb_arena_done
.Ltb_arena_loop:
    rbit    w11, w10
    clz     w11, w11
    mov     w12, #1
    lsl     w12, w12, w11
    bic     w10, w10, w12
    add     x13, x22, x11, lsl #3
    ldr     x14, [x13]
    add     x14, x14, x9
    str     x14, [x13]
    cbnz    w10, .Ltb_arena_loop
.Ltb_arena_done:

    /* Structural per-ID pointer fixes: ID5 norm X (only when R),
     * ID6/ID25 arg0 R, ID30 arg1 embed, ID10 arg9 / ID32 arg5 state. */
    ldr     w10, [x22, #128]
    cmp     w10, #5
    b.eq    .Ltb_id5
    cmp     w10, #6
    b.eq    .Ltb_id_r
    cmp     w10, #25
    b.eq    .Ltb_id_r
    cmp     w10, #30
    b.eq    .Ltb_id30
    cmp     w10, #GB_KERNEL_QK_NORM_ROPE_KV
    b.eq    .Ltb_id10
    cmp     w10, #32
    b.eq    .Ltb_id32
    b       .Ltb_id_done
.Ltb_id5:
    ldr     x9, [x22, #0]
    cmp     x9, x19
    b.ne    .Ltb_id_done               /* PLE arena norm keeps arena pointer */
    b       .Ltb_id_store_r
.Ltb_id_r:
    ldr     x9, [x22, #0]
    cmp     x9, x19
    b.ne    .Ltb_fail
.Ltb_id_store_r:
    str     x0, [x22, #0]
    b       .Ltb_id_done
.Ltb_id30:
    ldr     x9, [x22, #8]
    cmp     x9, x21
    b.ne    .Ltb_fail
    str     x1, [x22, #8]
    b       .Ltb_id_done
.Ltb_id10:
    ldr     x9, [x22, #72]
    cmp     x9, x3
    b.ne    .Ltb_fail
    str     x2, [x22, #72]
    b       .Ltb_id_done
.Ltb_id32:
    ldr     x9, [x22, #40]
    cmp     x9, x3
    b.ne    .Ltb_fail
    str     x2, [x22, #40]
.Ltb_id_done:
    /* Generated <HBBI metadata: nonzero tile ID replaces the token-zero
     * node with one tile descriptor whose threads/gy remain unchanged from
     * the source node; zero repeats the scalar node eight times. A nonzero
     * token_count byte writes the eight-token marker into c0[0x184]. */
    ldrb    w10, [x28, #2]
    cbz     w10, .Ltb_advance
    ldr     w11, [x28, #4]
    str     w10, [x22, #128]
    str     w11, [x22, #132]
    cmp     w10, #31
    b.eq    .Ltb_id31
    ldrb    w12, [x28, #3]
    cbz     w12, .Ltb_advance
    mov     w12, #GB_TILE_TOKENS
    str     w12, [x22, #36]             /* arg4 high: tile token marker */
    b       .Ltb_advance
.Ltb_id31:
    GB_MOV32 w11, (GB_ARENA_SLICE >> 2)
    str     w11, [x22, #80]             /* arg10: slice stride in floats */
    mov     w11, #GB_TILE_TOKENS
    str     w11, [x22, #84]             /* arg10 high: T tokens */
.Ltb_advance:
    add     x22, x22, #GB_NODE_BYTES
    add     x17, x17, #1
    cbnz    w10, .Ltb_node_done
    add     x25, x25, #1
    b       .Ltb_token
.Ltb_node_done:
    /* Final-layer suffix after ID10 is cut in tile prefill: each residual
     * belongs to its own token and never crosses a token boundary, so only
     * shared history (GDN state/conv and attention K/V) survives the cut. */
    ldr     w10, [x26, #128]
    cmp     w24, #GB_TILE_LAST_LAYER
    b.ne    .Ltb_node_next
    cmp     w10, #GB_KERNEL_QK_NORM_ROPE_KV
    b.eq    .Ltb_layer_done
.Ltb_node_next:
    add     x26, x26, #GB_NODE_BYTES
    add     x28, x28, #8
    sub     x27, x27, #1
    b       .Ltb_node
.Ltb_layer_done:
    add     x24, x24, #1
    tst     w24, #(GB_TILE_GROUP_LAYERS - 1)
    b.ne    .Ltb_layer
    cbz     x17, .Ltb_fail
    cmp     x17, #GB_GROUP_MAX_NODES
    b.hi    .Ltb_fail
    adrp    x10, gb_group_count
    add     x10, x10, :lo12:gb_group_count
    str     w17, [x10, x23, lsl #2]
    GB_MOV32 x9, GB_GROUP_STRIDE
    add     x22, x16, x9
    add     x23, x23, #1
    b       .Ltb_layer
.Ltb_ok:
    mov     w0, #0
    b       .Ltb_epi
.Ltb_fail:
    mov     w0, #1
.Ltb_epi:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
    .size gb_tile_build, .-gb_tile_build

    .bss
    .balign 8
gb_layer_state: .space 8
gb_plan_R:      .space 8
gb_plan_H:      .space 8
gb_plan_E:      .space 8
gb_plan_cache:  .space 32
    .balign 8
gb_tile_ready:  .space 4
    .space 4
gb_group_count: .space (GB_TILE_GROUPS * 4)
    .balign 8
gb_tile_cache:  .space (GB_TILE_GROUPS * 32)
    .balign 16
.if (GB_TILE_GROUPS * GB_TILE_GROUP_LAYERS) != GB_TILE_LAYERS
    .error "tile groups must cover 40 layers"
.endif
.if (GB_TILE_GROUPS * GB_GROUP_STRIDE) != (1280 * 8 * GB_NODE_BYTES)
    .error "tile expansion exceeds 1280*8*144"
.endif
gb_tile_expand: .space (GB_TILE_GROUPS * GB_GROUP_STRIDE)
