"""Generate the compact GB10 Qwen4 whole-layer node graph.

Emits gb_layer_nodes, gb_layer_index and gb_layer_relocs as GAS text.
"""
import math
import struct
from collections import namedtuple

Ptr = namedtuple("Ptr", "base offset")
Weight = namedtuple("Weight", "off typ k m stride row_bytes")

BASE_MAIN = 0
BASE_ARENA = 1
BASE_RESIDUAL = 2
BASE_IQ = 3
BASE_STATE = 4
BASE_CONV = 5

ARENA_SIZE = 0x80000
RESIDUAL_SIZE = 0x8000
IQ_SIZE = 0x80000
CONV_SIZE = 0x31a000
PLE_C_HISTORY = 0x2d0000
PLE_C_EMB = 0x318000
HISTORY_LAYER_BYTES = 0x18000
GDN_LAYERS = 30
GDN_STATE_BYTES = 0x200000
ATTN_BLOCKS = 10
ATTN_TOKENS = 2048
ATTN_ROW_BYTES = 512 * 4
ATTN_KV_BYTES = ATTN_TOKENS * ATTN_ROW_BYTES
ATTN_STATE_BYTES = 0x80
ATTN_V_OFFSET = ATTN_KV_BYTES
ATTN_STATE_OFFSET = 2 * ATTN_KV_BYTES
ATTN_BLOCK_BYTES = ATTN_STATE_OFFSET + ATTN_STATE_BYTES
if ATTN_KV_BYTES != 0x400000:
    raise ValueError("attention K/V span must be 0x400000")
if ATTN_V_OFFSET != 0x400000 or ATTN_STATE_OFFSET != 0x800000:
    raise ValueError("attention V/state offsets must be 0x400000/0x800000")
if ATTN_BLOCK_BYTES != 0x800080:
    raise ValueError("attention block capacity must be 0x800080")
STATE_SIZE = ((GDN_LAYERS * GDN_STATE_BYTES +
               ATTN_BLOCKS * ATTN_BLOCK_BYTES + 4095) & ~4095)
if STATE_SIZE != 0x8C01000:
    raise ValueError("H state total must be 0x8C01000")
BASE_LIMITS = {
    BASE_ARENA: ARENA_SIZE,
    BASE_RESIDUAL: RESIDUAL_SIZE,
    BASE_IQ: IQ_SIZE,
    BASE_STATE: STATE_SIZE,
    BASE_CONV: CONV_SIZE,
}

XN = 0x00000
PACK = 0x08000
DS = 0x0c000
LI = 0x0d000
HP = 0x0e000
X = 0x10000
PROJ = 0x12000
QKV = 0x20000
DELTA = 0x28000
POST = 0x2c000
OUT = 0x30000
LOGITS = 0x32000
IDS = 0x33000
PROB = 0x34000
TABLE = 0x35000
SDOT = 0x36000
SH_GU = 0x37000
SHARED = 0x38000
GU = 0x40000
ACT = 0x48000
DOWN = 0x50000

T_F32 = 0
T_Q8 = 8
T_BF16 = 30
QKV_TYPES = {12, 13, 23}
SSM_OUT_TYPES = {12, 13, 14, 23}
ATTN_OUT_TYPES = {12, 13, 14}
GU_TYPES = {16, 17, 18, 21, 22, 29}
DOWN_TYPES = {16, 17, 18, 21, 22}
TILE_TOKENS = 8
TILE_FLAG_KERNELS = frozenset((1, 14, 16, 17, 18, 21, 22, 29))
GROUP_LAYERS = 4
GROUP_MAX_NODES = 1024

# CTA thread overrides and active resident IDs must match head.S
# .Lissue_slot and extract_kernel.py; all other active IDs use 128 threads.
THREADS = {5: 256, 11: 256, 24: 256, 25: 256, 30: 32}
KERNEL_IDS = {0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
              16, 17, 18, 21, 22, 23, 24, 25, 29, 30, 31, 32}


def f32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def pair(lo, hi):
    if not (0 <= lo < 1 << 32 and 0 <= hi < 1 << 32):
        raise ValueError("u32 pair out of range")
    return lo | (hi << 32)


EPS = f32(1e-6)
INV_2048 = f32(1.0 / 2048.0)
INV_SQRT_2048 = f32(1.0 / math.sqrt(2048.0))
INV_256 = f32(1.0 / 256.0)
ROPE_STEP = f32(1e7 ** (-2.0 / 64.0))
ONE_F32 = f32(1.0)


def arena(offset):
    return Ptr(BASE_ARENA, offset)


def state(offset):
    return Ptr(BASE_STATE, offset)


def conv(offset):
    return Ptr(BASE_CONV, offset)


R = Ptr(BASE_RESIDUAL, 0)
S = Ptr(BASE_IQ, 0)


def node(kernel_id, grid, *args):
    if kernel_id not in KERNEL_IDS:
        raise ValueError("unsupported kernel ID %d" % kernel_id)
    if type(grid) is not int or grid <= 0:
        raise ValueError("invalid grid %r for kernel %d" % (grid, kernel_id))
    if len(args) > 16:
        raise ValueError("kernel %d has %d arguments" % (kernel_id, len(args)))
    for arg in args:
        if isinstance(arg, Ptr):
            if arg.base != BASE_MAIN and arg.base not in BASE_LIMITS:
                raise ValueError("invalid pointer base %d" % arg.base)
            if type(arg.offset) is not int or arg.offset < 0:
                raise ValueError("invalid pointer offset %r" % (arg.offset,))
            if arg.base == BASE_MAIN:
                if arg.offset % 32:
                    raise ValueError("unaligned weight offset %#x" % arg.offset)
            else:
                if arg.offset % 8:
                    raise ValueError("unaligned pointer offset %#x" % arg.offset)
                if arg.offset >= BASE_LIMITS[arg.base]:
                    raise ValueError("pointer %#x outside base %d" % (arg.offset, arg.base))
        elif type(arg) is int:
            if not 0 <= arg < 1 << 64:
                raise ValueError("argument out of u64 range: %r" % (arg,))
        else:
            raise TypeError("invalid node argument %r" % (arg,))
    return (kernel_id, grid, args)


IQ_GATE_UP_SHAPE = (2048, 2048, 512, 9, 0, arena(TABLE))
IQ_DOWN_SHAPE = (4096, 512, 2048, 11, 512, arena(TABLE + 128))


def tile_schedule(kid, grid, args):
    if kid in (3, 6):
        tile_id = 27 if kid == 3 else 28
        tile_grid = grid * TILE_TOKENS
    elif kid == 1 and grid == 384:
        tile_id, tile_grid = 1, grid * TILE_TOKENS
    elif kid == 2 and grid == 512 and \
            args[3] == pair(2048, 512) and args[4] == 544:
        tile_id, tile_grid = 2, grid * TILE_TOKENS
    elif kid == 8 and grid == 65 and \
            args[3] == pair(260, 8192) and args[4] == 8704:
        tile_id, tile_grid = 20, grid * (TILE_TOKENS // 2)
    elif kid == 8 and grid == 512 and \
            args[3] == pair(8192, 256) and args[4] == 272 and \
            args[5] == arena(XN):
        tile_id, tile_grid = 8, grid * TILE_TOKENS
    elif kid == 14 and grid == 512 and \
            args[3] == pair(2048, 4096):
        tile_id, tile_grid = 14, grid * TILE_TOKENS
    elif kid in (12, 13):
        # Optional leading BF16 heads: arg8 head CTAs add TILE_TOKENS-1 each.
        tile_id = 15 if kid == 12 else 19
        tile_grid = grid + (TILE_TOKENS - 1) * args[8]
    elif kid == 23:
        # Optional leading BF16 heads: tile 26 runs one position pair per CTA.
        tile_id, tile_grid = 26, (TILE_TOKENS // 2) * (grid + args[8])
    elif kid == 31:
        tile_id, tile_grid = 31, grid
    elif kid in (9, 11):
        tile_id, tile_grid = kid, grid * TILE_TOKENS
    elif kid in GU_TYPES:
        shape = (grid, args[4], args[6], args[7], args[8], args[3])
        if shape == IQ_GATE_UP_SHAPE or \
                (shape == IQ_DOWN_SHAPE and kid in DOWN_TYPES):
            tile_id, tile_grid = kid, grid * TILE_TOKENS
        else:
            raise ValueError("invalid expert node kernel %d grid %d" %
                             (kid, grid))
    elif kid == 5 and args and isinstance(args[0], Ptr) and \
            args[0].base == BASE_RESIDUAL:
        tile_id, tile_grid = 5, grid * TILE_TOKENS
    else:
        return 0, 0
    return tile_id, tile_grid


def make_tile_meta(arena_mask, kid, grid, args):
    tile_id, tile_grid = tile_schedule(kid, grid, args)
    if not 0 <= arena_mask <= 0xffff:
        raise ValueError("tile arena mask %#x out of range" % arena_mask)
    if tile_id == 0:
        if tile_grid != 0:
            raise ValueError("scalar tile metadata grid %d for kernel %d" %
                             (tile_grid, kid))
        return arena_mask, 0, 0, 0
    if not (0 < tile_id <= 0xff and 0 < tile_grid <= 0xffffffff):
        raise ValueError("tile id/grid %d/%d out of range for kernel %d" %
                         (tile_id, tile_grid, kid))
    token_count = 0
    if tile_id in TILE_FLAG_KERNELS:
        # arg4 high is reserved add_res: flag kernels take a scalar arg4 with
        # zero upper word and no arena pointer slot.
        if type(args[4]) is not int or args[4] >> 32 or arena_mask & (1 << 4):
            raise ValueError("tile kernel %d arg4 must be scalar with zero "
                             "high word" % tile_id)
        token_count = TILE_TOKENS
    return arena_mask, tile_id, token_count, tile_grid


def emit_layers(main_info, make_descriptor, slot_name, TYPE_INFO):
    """Emit node and relocation tables from validated layout.py metadata."""
    data_off = main_info["data_off"]
    main_size = main_info["size"]
    if type(data_off) is not int or type(main_size) is not int:
        raise ValueError("invalid main metadata bounds")
    if not 0 < data_off < main_size:
        raise ValueError("invalid main metadata bounds")
    attn_ranks = []

    def weight(layer, slot, allowed, k, m, expert=False):
        name = slot_name(layer, slot, main_info)
        if name is None:
            raise ValueError("layer %d missing weight slot %d" % (layer, slot))
        off, typ, cols, rows, flags, stride = make_descriptor(main_info, name, 0)
        if typ not in allowed or typ not in TYPE_INFO:
            raise ValueError("unexpected type %d for %s" % (typ, name))
        if cols != k or rows != m:
            raise ValueError("unexpected shape %dx%d for %s" % (cols, rows, name))
        _, block_elems, block_bytes = TYPE_INFO[typ]
        if k % block_elems:
            raise ValueError("K %d not block aligned for %s" % (k, name))
        row_bytes = k // block_elems * block_bytes
        if expert:
            if stride != rows * row_bytes:
                raise ValueError("bad expert stride for %s" % name)
            span = 256 * stride
        else:
            if stride != 0:
                raise ValueError("unexpected expert stride for %s" % name)
            span = rows * row_bytes
        if off % 32:
            raise ValueError("weight offset %#x not 32-byte aligned for %s" % (off, name))
        if off < data_off or off + span > main_size:
            raise ValueError("weight range outside main file for %s" % name)
        return Weight(off, typ, k, m, stride, row_bytes)

    def wp(weight_desc):
        return Ptr(BASE_MAIN, weight_desc.off)

    def hc_nodes(layer, slot):
        norm = weight(layer, slot, {T_F32}, 8192, 1)
        down = weight(layer, slot + 1, {T_Q8}, 8192, 260)
        up = weight(layer, slot + 2, {T_Q8}, 256, 8192)
        return [
            node(5, 4, R, wp(norm), arena(XN), pair(2048, EPS), INV_2048),
            node(3, 64, arena(XN), 0, arena(PACK), 0),
            node(8, 65, wp(down), arena(PACK), arena(LI), pair(260, 8192), 8704),
            node(3, 2, arena(LI), arena(LI), arena(HP), 8),
            node(8, 512, wp(up), arena(HP), arena(X), pair(8192, 256), 272,
                 arena(XN)),
        ]

    def ple_prelude():
        w27 = weight(1, 27, {T_BF16}, 2048, 8192)
        w28 = weight(1, 28, {T_BF16}, 2048, 2048)
        w29 = weight(1, 29, {T_F32}, 8192, 1)
        w30 = weight(1, 30, {T_F32}, 8192, 1)
        w31 = weight(1, 31, {T_F32}, 8192, 1)
        w32 = weight(1, 32, {T_BF16}, 4, 8192)
        return [
            node(30, 8192, wp(w27), conv(PLE_C_EMB), arena(0x00000), 0,
                 2048, 4096, 8192, 1, 1, 0, 0, S),
            node(30, 2048, wp(w28), conv(PLE_C_EMB), arena(0x08000), 0,
                 2048, 4096, 2048, 1, 1, 0, 0, S),
            node(5, 4, arena(0x00000), wp(w29), arena(0x10000),
                 pair(2048, EPS), INV_2048),
            node(5, 4, R, wp(w30), arena(0x18000), pair(2048, EPS), INV_2048),
            node(24, 4, arena(0x10000), arena(0x18000), arena(0x08000),
                 arena(0x20000), pair(2048, INV_SQRT_2048)),
            node(5, 4, arena(0x20000), wp(w31), arena(0x28000),
                 pair(2048, EPS), INV_2048),
            node(25, 32, R, arena(0x20000), arena(0x28000), conv(PLE_C_HISTORY),
                 wp(w32), pair(8192, 1), 30),
        ]

    def projection(layer, slot, x, y, k, m, allowed, head=None):
        w = weight(layer, slot, allowed, k, m)
        nodes = []
        if w.typ == 23:
            nodes.append(node(3, k // 128, x, arena(DS), arena(PACK), 1))
            args = [wp(w), arena(PACK), arena(DS), y, S, pair(m, k), w.row_bytes]
        else:
            args = [wp(w), x, y, pair(m, k), w.row_bytes]
        if head is None:
            grid = m // 4
        else:
            # Optional leading BF16 heads: arg8 head CTAs, then head weights,
            # input and partial-output pointer.
            head_ctas, head_weights = head
            args += [0] * (8 - len(args))
            head_args = [head_ctas]
            for hslot, hm in head_weights:
                head_args.append(wp(weight(layer, hslot, {T_BF16}, 2048, hm)))
            while len(head_args) < 3:
                head_args.append(0)
            args += head_args + [x, arena(PROJ + m * 4)]
            grid = m // 4 + head_ctas
        nodes.append(node(w.typ, grid, *args))
        return nodes

    layers = []
    for layer in range(40):
        nodes = []
        if layer == 1:
            nodes.extend(ple_prelude())
        nodes.extend(hc_nodes(layer, 0))

        is_gdn = slot_name(layer, 14, main_info) is not None
        is_attn = slot_name(layer, 21, main_info) is not None
        if is_gdn == is_attn:
            raise ValueError("layer %d mixer slot selection invalid" % layer)

        if is_gdn:
            nodes.extend(projection(layer, 14, arena(X), arena(PROJ), 2048, 12288,
                                    QKV_TYPES, (16, [(15, 64)])))
            compact = 3 * (layer >> 2) + (layer & 3)
            nodes.append(node(7, 64,
                arena(PROJ), wp(weight(layer, 18, {T_F32}, 4, 8192)),
                conv(compact * HISTORY_LAYER_BYTES),
                arena(QKV), arena(QKV + 8192), arena(QKV + 16384),
                pair(8192, 2048), pair(4096, 16), pair(1, EPS)))
            # ID31 GDN single-token (T1) shape guard: pair(16, 32) arg9 and
            # pair(4096, 1) arg10; tile build patches arg10 for T tokens.
            nodes.append(node(31, 1024,
                arena(QKV), arena(QKV + 8192), arena(QKV + 16384),
                arena(PROJ + 49152 + 128), arena(PROJ + 49152),
                wp(weight(layer, 16, {T_F32}, 32, 1)),
                wp(weight(layer, 17, {T_F32}, 32, 1)),
                state(compact * GDN_STATE_BYTES),
                arena(DELTA), pair(16, 32), pair(4096, 1)))
            nodes.append(node(9, 32,
                arena(DELTA), wp(weight(layer, 19, {T_F32}, 128, 1)),
                arena(PROJ + 32768), arena(POST), pair(4096, EPS)))
            out_slot = 20
        else:
            nodes.extend(projection(layer, 21, arena(X), arena(PROJ), 2048, 8192,
                                    QKV_TYPES, (256, [(22, 512), (23, 512)])))
            rank = layer >> 2
            if rank != len(attn_ranks):
                raise ValueError("attention layer %d rank %d out of order" %
                                 (layer, rank))
            hatt = GDN_LAYERS * GDN_STATE_BYTES + rank * ATTN_BLOCK_BYTES
            if hatt % 8 or hatt + ATTN_BLOCK_BYTES > STATE_SIZE:
                raise ValueError("attention layer %d exceeds H capacity" % layer)
            attn_ranks.append(rank)
            nodes.append(node(10, 20,
                arena(PROJ), arena(PROJ + 32768), arena(PROJ + 34816),
                arena(QKV), state(hatt), state(hatt + ATTN_V_OFFSET),
                wp(weight(layer, 24, {T_F32}, 256, 1)),
                wp(weight(layer, 25, {T_F32}, 256, 1)),
                0, state(hatt + ATTN_STATE_OFFSET),
                pair(16, 2), pair(256, 64), pair(EPS, INV_256),
                pair(ROPE_STEP, 1)))
            nodes.append(node(32, 16,
                arena(QKV), state(hatt), state(hatt + ATTN_V_OFFSET),
                arena(PROJ), arena(POST), state(hatt + ATTN_STATE_OFFSET),
                pair(16, 2), pair(3, f32(0.0625))))
            out_slot = 26

        nodes.extend(projection(layer, out_slot, arena(POST), arena(OUT), 4096, 2048,
                                SSM_OUT_TYPES if is_gdn else ATTN_OUT_TYPES))
        nodes.append(node(6, 64, R, arena(OUT), arena(LI + 1024)))

        nodes.extend(hc_nodes(layer, 3))
        nodes.append(node(1, 384,
            wp(weight(layer, 11, {T_Q8}, 2048, 512)),
            arena(X), arena(SH_GU), pair(512, 2048), 2176,
            wp(weight(layer, 12, {T_Q8}, 2048, 512)),
            wp(weight(layer, 6, {T_F32}, 2048, 256)), arena(LOGITS)))
        nodes.append(node(2, 512,
            wp(weight(layer, 13, {T_Q8}, 512, 2048)),
            arena(SH_GU), arena(SHARED), pair(2048, 512), 544))
        nodes.append(node(0, 1,
            wp(weight(layer, 10, {T_F32}, 2048, 1)),
            arena(X), arena(SDOT), pair(1, 2048), 8192))

        gate = weight(layer, 7, GU_TYPES, 2048, 512, expert=True)
        up = weight(layer, 8, GU_TYPES, 2048, 512, expert=True)
        down = weight(layer, 9, DOWN_TYPES, 512, 2048, expert=True)
        if gate.typ != up.typ or gate.stride != up.stride:
            raise ValueError("layer %d gate/up expert layout mismatch" % layer)
        nodes.append(node(11, 1,
            arena(LOGITS), arena(IDS), arena(PROB), pair(256, 8), ONE_F32,
            arena(TABLE), wp(gate), wp(up), wp(down),
            pair(gate.stride, down.stride)))

        if gate.typ == 21:
            nodes.append(node(3, 16, arena(X), 0, arena(PACK), 0))
        gu_input = arena(PACK) if gate.typ == 21 else arena(X)
        nodes.append(node(gate.typ, 2048,
            0, gu_input, arena(GU), arena(TABLE),
            2048, gate.row_bytes, 512, 9, 0, 0, 0, S))
        nodes.append(node(3, 32, arena(GU), arena(GU + 16384), arena(ACT),
                          down.typ))
        nodes.append(node(down.typ, 4096,
            0, arena(ACT), arena(DOWN), arena(TABLE + 128),
            512, down.row_bytes, 2048, 11, 512, 0, 0, S))
        nodes.append(node(6, 64, R, arena(DOWN), arena(LI + 1024),
                          arena(PROB), arena(SHARED), arena(SDOT)))

        if not 1 <= len(nodes) <= 32:
            raise ValueError("layer %d node count %d outside 1..32" %
                             (layer, len(nodes)))
        layers.append(nodes)

    if len(attn_ranks) != ATTN_BLOCKS:
        raise ValueError("attention block count %d" % len(attn_ranks))

    if len(layers) % GROUP_LAYERS:
        raise ValueError("layer count %d is not a multiple of %d" %
                         (len(layers), GROUP_LAYERS))
    lines = [".section .data", ".balign 16", "gb_layer_nodes:"]
    index = []
    relocs = []
    tile_meta = []
    group_records = [0] * (len(layers) // GROUP_LAYERS)
    node_pos = 0
    for layer, nodes in enumerate(layers):
        index.append((node_pos * 144, len(nodes)))
        for n_idx, (kid, grid, args) in enumerate(nodes):
            arena_mask = 0
            lines.append("    /* layer %d node %d */" % (layer, n_idx))
            padded = list(args) + [0] * (16 - len(args))
            for j, arg in enumerate(padded):
                if isinstance(arg, Ptr):
                    value = arg.offset
                    if arg.base == BASE_ARENA:
                        arena_mask |= 1 << j
                    field = node_pos * 144 + j * 8
                    relocs.append((arg.base << 24) | field)
                else:
                    value = arg
                lines.append("    .quad 0x%016x" % value)
            lines.append("    .word %d, %d, %d, 1" %
                         (kid, grid, THREADS.get(kid, 128)))
            meta = make_tile_meta(arena_mask, kid, grid, padded)
            tile_meta.append(meta)
            group_records[layer // GROUP_LAYERS] += (
                1 if meta[1] else TILE_TOKENS)
            node_pos += 1
    for group, count in enumerate(group_records):
        if count > GROUP_MAX_NODES:
            raise ValueError("tile group %d has %d nodes, limit %d" %
                             (group, count, GROUP_MAX_NODES))
    lines += ["gb_layer_nodes_end:", ".section .rodata", ".balign 8",
              "gb_layer_index:"]
    for offset, count in index:
        lines.append("    .word %d, %d" % (offset, count))
    lines.append("gb_layer_relocs:")
    for reloc in relocs:
        lines.append("    .word %d" % reloc)
    lines += ["gb_layer_relocs_end:",
              ".section .rodata.gb_tile,\"a\"",
              ".balign 8",
              "gb_tile_meta:"]
    for arena_mask, tile_id, token_count, tile_grid in tile_meta:
        lines.append("    .hword %d" % arena_mask)
        lines.append("    .byte %d, %d" % (tile_id, token_count))
        lines.append("    .word %d" % tile_grid)
    lines += ["gb_tile_meta_end:", ".text"]
    return "\n".join(lines) + "\n"
