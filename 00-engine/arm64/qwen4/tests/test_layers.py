#!/usr/bin/env python3
"""Offline checks for the 2048-token GB10 Qwen4 whole-layer plan.

Run in a qwen4 tree: python3 -B tests/test_layers.py --build build.
"""
import argparse
import struct
import subprocess
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

if not __debug__:
    raise SystemExit("test_layers: assertions are disabled")
sys.dont_write_bytecode = True
ROOT = Path(__file__).absolute().parent.parent
sys.path.insert(0, str(ROOT))
import layout  # noqa: E402
from gb10 import layers as plan  # noqa: E402
from gb10.layers import (  # noqa: E402
    ACT, ATTN_BLOCK_BYTES as ATTN_BLOCK, ATTN_BLOCKS as ATTN_LAYERS,
    ATTN_KV_BYTES as ATTN_KV, ATTN_ROW_BYTES, ATTN_STATE_BYTES,
    ATTN_STATE_OFFSET as ATTN_STATE, ATTN_TOKENS, ATTN_V_OFFSET as ATTN_V,
    BASE_ARENA, BASE_CONV, BASE_IQ, BASE_LIMITS, BASE_MAIN, BASE_RESIDUAL,
    BASE_STATE, CONV_SIZE, DELTA, DOWN, DS, EPS, f32, GDN_LAYERS,
    GDN_STATE_BYTES as GDN_STATE, GU, HISTORY_LAYER_BYTES as CHIST, HP,
    IDS, INV_2048, INV_256, INV_SQRT_2048, KERNEL_IDS, LI, LOGITS, ONE_F32,
    OUT, PACK, PLE_C_EMB as PLE_EMB, PLE_C_HISTORY as PLE_HIST, POST, PROB,
    PROJ, QKV, ROPE_STEP, SDOT, SHARED, SH_GU, STATE_SIZE, TABLE, THREADS,
    X, XN, pair)

GDN_ID = 31
ATTN_ID = 32
NODE_BYTES = 144
EXPECTED_LAYERS = 40
EXPECTED_NODES = 995
EXPECTED_RECORDS = 1667
EXPECTED_PRUNED_RECORDS = 1636
SCALE16 = f32(0.0625)
PLE_BUF = 0x18000
TILE_BYTES = 8
TILE_TOKENS = 8
GROUP_LAYERS = 4
GROUP_MAX_NODES = 1024
STATE_READ_ONLY_IDS = {ATTN_ID}
DURABLE_STATE_BASES = {BASE_STATE, BASE_CONV}
EXPERT_KIDS = (16, 17, 18, 21, 22, 29)
# Tiled kernels that read c0[0x184] as the eight-token marker; every other
# scalar or tiled record must clear its token_count byte.
TILE_FLAG_KERNELS = frozenset((1, 14, 16, 17, 18, 21, 22, 29))


def expected_marker(tile_id):
    return TILE_TOKENS if tile_id in TILE_FLAG_KERNELS else 0
# Independent grouped IQ expectations keyed by the original node layout
# (grid, K, M, log2 M, stride, table offset): (tile grid, rows per token,
# expected type counts over 40 layers). Gate/up uses 8192 rows per token and
# down uses 16384; each folded tile launch multiplies the grid by eight.
IQ_GROUPS = {
    (2048, 2048, 512, 9, 0, TABLE): (
        16384, 8192, {16: 5, 17: 4, 18: 3, 21: 18, 22: 9, 29: 1}),
    (4096, 512, 2048, 11, 512, TABLE + 128): (
        32768, 16384, {16: 1, 17: 1, 18: 4, 21: 30, 22: 4, 29: 0}),
}
# Independent expected tile shapes keyed by (source kid, grid, third field):
# third field is the slot-8 head count, "R" for ID5 residual input, "arena"
# for ID5 arena input, otherwise None. Only positive tile shapes are listed,
# unlisted shapes repeat scalars.
TILE_SHAPES = {
    (1, 384, None): (1, 3072),
    (2, 512, None): (2, 4096),
    (3, 2, None): (27, 16), (3, 16, None): (27, 128),
    (3, 32, None): (27, 256), (3, 64, None): (27, 512),
    (5, 4, "R"): (5, 32),
    (6, 64, None): (28, 512), (8, 65, None): (20, 260),
    (8, 512, None): (8, 4096),
    (9, 32, None): (9, 256),
    (11, 1, None): (11, 8),
    (12, 512, 0): (15, 512), (12, 2304, 256): (15, 4096),
    (12, 3088, 16): (15, 3200),
    (13, 512, 0): (19, 512), (13, 2304, 256): (19, 4096),
    (13, 3088, 16): (19, 3200),
    (14, 512, None): (14, 4096),
    (23, 512, 0): (26, 2048), (23, 2304, 256): (26, 10240),
    (23, 3088, 16): (26, 12416),
    (31, 1024, None): (31, 1024),
}
EXPECTED_TILES = {
    (0, 0): 96,
    (1, 3072): 40,
    (2, 4096): 40,
    (8, 4096): 80,
    (14, 4096): 9,
    (5, 32): 81, (9, 256): 30, (11, 8): 40,
    (15, 512): 7, (15, 3200): 6, (15, 4096): 1,
    (19, 512): 20, (19, 3200): 14, (19, 4096): 3,
    (20, 260): 80,
    (26, 2048): 4, (26, 10240): 6, (26, 12416): 10,
    (27, 16): 80, (27, 128): 34, (27, 256): 44, (27, 512): 80,
    (28, 512): 80,
    (31, 1024): 30,
}
for _layout, (_tile_grid, _rows, _type_counts) in IQ_GROUPS.items():
    _grid = _layout[0]
    for _kid, _count in _type_counts.items():
        if not _count:
            continue
        assert (_kid, _grid, None) not in TILE_SHAPES
        TILE_SHAPES[_kid, _grid, None] = (_kid, _tile_grid)
        assert (_kid, _tile_grid) not in EXPECTED_TILES
        EXPECTED_TILES[_kid, _tile_grid] = _count
EXPECTED_GROUPS = [209, 161, 160, 159, 160, 161, 162, 166, 165, 164]
EXPECTED_PRUNED_GROUPS = [209, 161, 160, 159, 160, 161, 162, 166, 165, 133]
assert all(count > 0 for count in EXPECTED_TILES.values())
assert all(shape[0] > 0 and shape[1] > 0 for shape in TILE_SHAPES.values())
for _key, (_tile_grid, _rows, _type_counts) in IQ_GROUPS.items():
    _grid = _key[0]
    assert sum(_type_counts.values()) == 40, _key
    assert _grid * 4 == _rows and _tile_grid == _grid * 8, _key
assert sum(EXPECTED_GROUPS) == EXPECTED_RECORDS
assert sum(EXPECTED_PRUNED_GROUPS) == EXPECTED_PRUNED_RECORDS

assert ATTN_TOKENS == 2048
assert ATTN_ROW_BYTES == 512 * 4
assert ATTN_KV == ATTN_TOKENS * ATTN_ROW_BYTES == 2048 * 512 * 4
assert (ATTN_KV, ATTN_V, ATTN_STATE, ATTN_BLOCK) == (0x400000, 0x400000, 0x800000, 0x800080)
assert ATTN_STATE_BYTES == 0x80
assert ATTN_V == ATTN_KV and ATTN_STATE == 2 * ATTN_KV
assert ATTN_BLOCK == ATTN_STATE + ATTN_STATE_BYTES
assert STATE_SIZE == ((GDN_LAYERS * GDN_STATE + ATTN_LAYERS * ATTN_BLOCK + 4095) & ~4095)
assert PLE_HIST == GDN_LAYERS * CHIST and PLE_EMB < CONV_SIZE <= BASE_LIMITS[BASE_CONV]

Node = namedtuple("Node", "kid grid threads gy args bases")

FIXED_PTRS = {
    0: {0, 1, 2},
    1: {0, 1, 2, 5, 6, 7},
    2: {0, 1, 2},
    5: {0, 1, 2},
    7: {0, 1, 2, 3, 4, 5},
    9: {0, 1, 2, 3},
    10: {0, 1, 2, 3, 4, 5, 6, 7, 9},
    11: {0, 1, 2, 5, 6, 7, 8},
    24: {0, 1, 2, 3},
    25: {0, 1, 2, 3, 4},
    30: {0, 1, 2, 11},
    31: set(range(9)),
    32: {0, 1, 2, 3, 4, 5},
}


def pointer_slots(node):
    if node.kid in FIXED_PTRS:
        return FIXED_PTRS[node.kid]
    if node.kid in (16, 17, 18, 21, 22, 29):
        return {1, 2, 3, 11}
    if node.kid in (12, 13, 14, 23):
        slots = {0, 1, 2, 3, 4} if node.kid == 23 else {0, 1, 2}
        assert node.args[8] in (0, 16, 256), (node.kid, node.args[8])
        if node.args[8] == 16:
            slots |= {9, 11, 12}
        elif node.args[8] == 256:
            slots |= {9, 10, 11, 12}
        return slots
    if node.kid == 8:
        return {0, 1, 2, 5} if node.grid == 512 else {0, 1, 2}
    if node.kid == 6:
        if any(node.args[3:6]):
            return {0, 1, 2, 3, 4, 5}
        return {0, 1, 2}
    assert node.kid == 3, node.kid
    if node.args[3] == 0:
        return {0, 2}
    return {0, 1, 2}


def assemble(source, tmp, name, text=None):
    if text is not None:
        source = tmp / (name + ".inc")
        source.write_text(text)
    obj = tmp / (name + ".o")
    subprocess.run(["as", "-march=armv8-a", "--fatal-warnings",
                    "-o", str(obj), str(source)], check=True)
    output = subprocess.check_output(["nm", "-a", str(obj)], text=True)
    symbols = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) == 3:
            symbols[parts[2]] = int(parts[0], 16)
    sections = {}
    for section in (".data", ".rodata", ".rodata.gb_tile"):
        path = tmp / (name + section)
        subprocess.run(["objcopy", "-j", section, "-O", "binary",
                        str(obj), str(path)], check=True)
        sections[section] = path.read_bytes()
    return sections, symbols


def load_metadata(sections, symbols):
    raw = sections[".rodata"]
    meta_at = symbols["q4_layout_meta"]
    main = struct.unpack_from("<8Q", raw, meta_at)
    ple = struct.unpack_from("<8Q", raw, meta_at + 64)
    data_off = main[2]
    base = symbols["q4_layout_desc"]
    assert (main[0], ple[0], base) == (layout.EXPECTED_MAIN_SIZE, layout.EXPECTED_PLE_SIZE, 128)
    assert 0 < data_off < main[0] and 0 < ple[2] < ple[0]
    assert symbols["ple_mult"] == base + 41 * 33 * 32
    assert symbols["ple_off"] == symbols["ple_mult"] + 24
    assert symbols["ple_voc"] == symbols["ple_off"] + 128 == len(raw) - 128
    desc = {}
    weights = [set() for _ in range(EXPECTED_LAYERS)]
    tensors = {}
    block = raw[base:base + EXPECTED_LAYERS * 33 * 32]
    for index, item in enumerate(struct.iter_unpack("<QIIIIQ", block)):
        off, typ, cols, rows, flags, stride = item
        if not off:
            continue
        layer, slot = divmod(index, 33)
        assert flags == 0, (layer, slot, flags)
        assert typ in layout.TYPE_INFO, (layer, slot, typ)
        block_elems, block_bytes = layout.TYPE_INFO[typ][1:3]
        assert cols % block_elems == 0, (layer, slot, cols)
        row_bytes = cols // block_elems * block_bytes
        if slot in (7, 8, 9):
            assert stride == rows * row_bytes, (layer, slot, stride)
            span = 256 * stride
        else:
            assert stride == 0, (layer, slot, stride)
            span = rows * row_bytes
        assert off % 32 == 0 and data_off <= off and off + span <= main[0], (layer, slot, off)
        desc[layer, slot] = (off, typ, cols, rows, stride)
        weights[layer].add(off)
        if slot in (7, 8, 9):
            dims = (cols, rows, 256)
        elif rows == 1:
            dims = (cols,)
        else:
            dims = (cols, rows)
        name = "blk.%d.%s" % (layer, layout.SLOT_SUFFIX[slot])
        tensors[name] = (dims, typ, off - data_off)
    assert len(desc) == 836
    assert sum(len(w) for w in weights) == len(desc)
    return {"size": main[0], "data_off": data_off, "tensors": tensors}, desc, weights


def decode_layers(sections, symbols, info, weights):
    data = sections[".data"]
    rodata = sections[".rodata"]
    start = symbols["gb_layer_nodes"]
    end = symbols["gb_layer_nodes_end"]
    assert start == 0 and end == len(data) and end % NODE_BYTES == 0
    raw = data[start:end]
    index_at = symbols["gb_layer_index"]
    reloc_at = symbols["gb_layer_relocs"]
    reloc_end = symbols["gb_layer_relocs_end"]
    assert (index_at, reloc_at, reloc_end) == (0, EXPECTED_LAYERS * 8, len(rodata))
    relocs = {}
    for position in range(reloc_at, reloc_end, 4):
        word = struct.unpack_from("<I", rodata, position)[0]
        field = word & 0xFFFFFF
        base = word >> 24
        assert 0 <= base < 6, (position, base)
        assert field % 8 == 0 and field % NODE_BYTES < 128 and field < len(raw), (position, field)
        assert field not in relocs, field
        relocs[field] = base
    layers = []
    cursor = 0
    for layer, (offset, count) in enumerate(struct.iter_unpack("<II", rodata[index_at:reloc_at])):
        assert offset == cursor * NODE_BYTES, (layer, offset)
        assert 1 <= count <= 32, (layer, count)
        nodes = []
        for pos in range(cursor * NODE_BYTES, (cursor + count) * NODE_BYTES, NODE_BYTES):
            args = struct.unpack_from("<16Q", raw, pos)
            kid, grid, threads, gy = struct.unpack_from("<4I", raw, pos + 128)
            bases = {index: relocs[pos + index * 8]
                     for index in range(16) if pos + index * 8 in relocs}
            node = Node(kid, grid, threads, gy, args, bases)
            assert kid in KERNEL_IDS, (layer, kid)
            assert set(bases) == pointer_slots(node), (kid, grid, set(bases))
            assert grid > 0 and gy == 1 and threads == THREADS.get(kid, 128), (kid, grid, gy, threads)
            for index, base in bases.items():
                value = args[index]
                if base == BASE_MAIN:
                    assert info["data_off"] <= value < info["size"], (kid, index, value)
                    assert value % 32 == 0 and value in weights[layer], (layer, kid, index, value)
                else:
                    assert value % 8 == 0 and value < BASE_LIMITS[base], (kid, index, base, value)
                    if base in (BASE_IQ, BASE_RESIDUAL):
                        assert value == 0, (kid, index, base, value)
            nodes.append(node)
        cursor += count
        layers.append(nodes)
    assert len(layers) == EXPECTED_LAYERS
    assert cursor == len(raw) // NODE_BYTES
    tile_raw = sections[".rodata.gb_tile"]
    assert symbols["gb_tile_meta"] == 0, symbols["gb_tile_meta"]
    assert symbols["gb_tile_meta"] % TILE_BYTES == 0, symbols["gb_tile_meta"]
    assert symbols["gb_tile_meta_end"] == len(tile_raw) == EXPECTED_NODES * TILE_BYTES
    assert len(tile_raw) % TILE_BYTES == 0, len(tile_raw)
    tiles = list(struct.iter_unpack("<HBBI", tile_raw))
    assert len(tiles) == cursor
    return layers, relocs, raw, tiles


def find(nodes, kid, grid):
    found = [node for node in nodes if (node.kid, node.grid) == (kid, grid)]
    assert len(found) == 1, (kid, grid, len(found))
    return found[0]


def expected_ops(layer, desc):
    def wtype(slot):
        return desc[layer, slot][1]

    hc = [(5, 4), (3, 64), (8, 65), (3, 2), (8, 512)]
    attn = (layer, 21) in desc
    mix_slot, out_slot = (21, 26) if attn else (14, 20)
    ops = []
    if layer == 1:
        ops.extend([(30, 8192), (30, 2048), (5, 4), (5, 4),
                    (24, 4), (5, 4), (25, 32)])
    ops.extend(hc)
    if wtype(mix_slot) == 23:
        ops.append((3, 16))
    if attn:
        ops.extend([(wtype(mix_slot), 2304), (10, 20), (ATTN_ID, 16)])
    else:
        ops.extend([(wtype(mix_slot), 3088), (7, 64), (GDN_ID, 1024), (9, 32)])
    if wtype(out_slot) == 23:
        ops.append((3, 32))
    ops.extend([(wtype(out_slot), 512), (6, 64)])
    ops.extend(hc)
    ops.extend([(1, 384), (2, 512), (0, 1), (11, 1)])
    if wtype(7) == 21:
        ops.append((3, 16))
    ops.extend([(wtype(7), 2048), (3, 32), (wtype(9), 4096), (6, 64)])
    return ops


def check_args(node, expected, special=None):
    assert node.args[:len(expected)] == expected, (node.kid, expected)
    expected_bases = special or {}
    for index, base in node.bases.items():
        if base != BASE_MAIN:
            assert base == expected_bases.get(index, BASE_ARENA), (node.kid, index, base)


def check_projection(node, desc, layer, slot, x, y, k, m, head):
    offset, typ, cols, rows, stride = desc[layer, slot]
    assert stride == 0, (layer, slot)
    block_elems, block_bytes = layout.TYPE_INFO[typ][1:3]
    row_bytes = cols // block_elems * block_bytes
    ctas = head[0] if head is not None else 0
    assert (node.kid, node.grid, cols, rows) == (typ, m // 4 + ctas, k, m), layer
    if typ == 23:
        check_args(node, (offset, PACK, DS, y, 0, pair(m, k), row_bytes), {4: BASE_IQ})
    else:
        check_args(node, (offset, x, y, pair(m, k), row_bytes))
    if head is not None:
        expected = [head[0]]
        for head_slot in head[1]:
            expected.append(desc[layer, head_slot][0])
        while len(expected) < 3:
            expected.append(0)
        expected.extend([x, PROJ + m * 4])
        assert node.args[8:13] == tuple(expected), layer


def check_layer(layer, nodes, desc):
    def off(slot):
        return desc[layer, slot][0]

    assert [(node.kid, node.grid) for node in nodes] == expected_ops(layer, desc), layer
    for node in nodes:
        if node.kid != 3:
            continue
        if node.grid == 64:
            check_args(node, (XN, 0, PACK, 0))
        elif node.grid == 2:
            check_args(node, (LI, LI, HP, 8))
        elif node.grid == 16 and node.args[3] == 0:
            check_args(node, (X, 0, PACK, 0))
        elif node.grid == 16 and node.args[3] == 1:
            check_args(node, (X, DS, PACK, 1))
        elif node.grid == 32 and node.args[3] == 1:
            check_args(node, (POST, DS, PACK, 1))
        else:
            check_args(node, (GU, GU + 16384, ACT, desc[layer, 9][1]))
    if layer == 1:
        ple = nodes[:7]
        check_args(ple[0], (off(27), PLE_EMB, XN, 0, 2048, 4096, 8192, 1, 1, 0, 0, 0),
                   {1: BASE_CONV, 11: BASE_IQ})
        check_args(ple[1], (off(28), PLE_EMB, PACK, 0, 2048, 4096, 2048, 1, 1, 0, 0, 0),
                   {1: BASE_CONV, 11: BASE_IQ})
        check_args(ple[2], (XN, off(29), X, pair(2048, EPS), INV_2048))
        check_args(ple[3], (0, off(30), PLE_BUF, pair(2048, EPS), INV_2048), {0: BASE_RESIDUAL})
        check_args(ple[4], (X, PLE_BUF, PACK, QKV, pair(2048, INV_SQRT_2048)))
        check_args(ple[5], (QKV, off(31), DELTA, pair(2048, EPS), INV_2048))
        check_args(ple[6], (0, QKV, DELTA, PLE_HIST, off(32), pair(8192, 1), 30),
                   {0: BASE_RESIDUAL, 3: BASE_CONV})
    starts = [index - 2 for index, node in enumerate(nodes) if (node.kid, node.grid) == (8, 65)]
    assert len(starts) == 2, starts
    for slot, start in zip((0, 3), starts):
        hc = nodes[start:start + 5]
        check_args(hc[0], (0, off(slot), XN, pair(2048, EPS), INV_2048), {0: BASE_RESIDUAL})
        check_args(hc[1], (XN, 0, PACK, 0))
        check_args(hc[2], (off(slot + 1), PACK, LI, pair(260, 8192), 8704))
        check_args(hc[3], (LI, LI, HP, 8))
        check_args(hc[4], (off(slot + 2), HP, X, pair(8192, 256), 272, XN))
    attn = (layer, 21) in desc
    if attn:
        mix_slot, out_slot, mix_head = 21, 26, (256, (22, 23))
    else:
        mix_slot, out_slot, mix_head = 14, 20, (16, (15,))
    mix = find(nodes, desc[layer, mix_slot][1], 2304 if attn else 3088)
    check_projection(mix, desc, layer, mix_slot, X, PROJ,
                     2048, 8192 if attn else 12288, mix_head)
    out = find(nodes, desc[layer, out_slot][1], 512)
    check_projection(out, desc, layer, out_slot, POST, OUT, 4096, 2048, None)
    if attn:
        rank = layer // 4
        assert rank < ATTN_LAYERS, layer
        hatt = GDN_LAYERS * GDN_STATE + rank * ATTN_BLOCK
        assert hatt % 8 == 0 and hatt + ATTN_BLOCK <= STATE_SIZE, layer
        k_range = (hatt, hatt + ATTN_KV)
        v_range = (hatt + ATTN_V, hatt + ATTN_V + ATTN_KV)
        state_range = (hatt + ATTN_STATE, hatt + ATTN_STATE + ATTN_STATE_BYTES)
        assert k_range[1] == v_range[0] and v_range[1] == state_range[0], layer
        assert state_range[1] <= hatt + ATTN_BLOCK, layer
        assert state_range[0] % 8 == 0 and (state_range[0] + 4) % 4 == 0, layer
        assert state_range[0] + 8 <= state_range[1], layer
        n10 = find(nodes, 10, 20)
        check_args(n10, (
            PROJ, PROJ + 32768, PROJ + 34816, QKV,
            hatt, hatt + ATTN_V, off(24), off(25), 0, hatt + ATTN_STATE,
            pair(16, 2), pair(256, 64), pair(EPS, INV_256), pair(ROPE_STEP, 1)),
            {4: BASE_STATE, 5: BASE_STATE, 9: BASE_STATE})
        n32 = find(nodes, ATTN_ID, 16)
        check_args(n32, (
            QKV, hatt, hatt + ATTN_V, PROJ, POST, hatt + ATTN_STATE,
            pair(16, 2), pair(3, SCALE16)),
            {1: BASE_STATE, 2: BASE_STATE, 5: BASE_STATE})
    else:
        compact = 3 * (layer >> 2) + (layer & 3)
        assert 0 <= compact < GDN_LAYERS, layer
        assert (compact + 1) * CHIST <= PLE_HIST, layer
        assert (compact + 1) * GDN_STATE <= GDN_LAYERS * GDN_STATE, layer
        n7 = find(nodes, 7, 64)
        check_args(n7, (
            PROJ, off(18), compact * CHIST, QKV, QKV + 8192, QKV + 16384,
            pair(8192, 2048), pair(4096, 16), pair(1, EPS)), {2: BASE_CONV})
        ngdn = find(nodes, GDN_ID, 1024)
        check_args(ngdn, (
            QKV, QKV + 8192, QKV + 16384, PROJ + 49152 + 128,
            PROJ + 49152, off(16), off(17), compact * GDN_STATE,
            DELTA, pair(16, 32), pair(4096, 1)), {7: BASE_STATE})
        n9 = find(nodes, 9, 32)
        check_args(n9, (DELTA, off(19), PROJ + 32768, POST, pair(4096, EPS)))
    combine = [node for node in nodes if (node.kid, node.grid) == (6, 64)]
    assert len(combine) == 2, layer
    check_args(combine[0], (0, OUT, LI + 1024), {0: BASE_RESIDUAL})
    check_args(combine[1], (0, DOWN, LI + 1024, PROB, SHARED, SDOT), {0: BASE_RESIDUAL})
    n1 = find(nodes, 1, 384)
    check_args(n1, (off(11), X, SH_GU, pair(512, 2048), 2176, off(12), off(6), LOGITS))
    n2 = find(nodes, 2, 512)
    check_args(n2, (off(13), SH_GU, SHARED, pair(2048, 512), 544))
    n0 = find(nodes, 0, 1)
    check_args(n0, (off(10), X, SDOT, pair(1, 2048), 8192))
    gate = desc[layer, 7]
    up = desc[layer, 8]
    down = desc[layer, 9]
    assert gate[1] in plan.GU_TYPES and up[1] in plan.GU_TYPES and down[1] in plan.DOWN_TYPES, layer
    assert gate[1] == up[1] and gate[4] == up[4] and gate[2:4] == up[2:4] == (2048, 512), layer
    assert down[2:4] == (512, 2048), layer
    g_rb = gate[2] // layout.TYPE_INFO[gate[1]][1] * layout.TYPE_INFO[gate[1]][2]
    d_rb = down[2] // layout.TYPE_INFO[down[1]][1] * layout.TYPE_INFO[down[1]][2]
    router = find(nodes, 11, 1)
    check_args(router, (
        LOGITS, IDS, PROB, pair(256, 8), ONE_F32, TABLE,
        gate[0], up[0], down[0], pair(gate[4], down[4])))
    gate_node = find(nodes, gate[1], 2048)
    gate_input = PACK if gate[1] == 21 else X
    check_args(gate_node, (0, gate_input, GU, TABLE, 2048, g_rb, 512, 9, 0, 0, 0, 0),
               {11: BASE_IQ})
    down_node = find(nodes, down[1], 4096)
    check_args(down_node, (0, ACT, DOWN, TABLE + 128, 512, d_rb, 2048, 11, 512, 0, 0, 0),
               {11: BASE_IQ})


def durable_state_writer(node):
    if node.kid in STATE_READ_ONLY_IDS:
        return False
    return any(base in DURABLE_STATE_BASES for base in node.bases.values())


def final_layer_cut(layers, desc):
    final = len(layers) - 1
    assert (final, 21) in desc and (final, 14) not in desc, final
    writers = [index for index, node in enumerate(layers[final])
               if durable_state_writer(node)]
    assert len(writers) == 1, (final, writers)
    cut = writers[0]
    node = layers[final][cut]
    assert node.kid == 10, (final, node.kid)
    assert cut + 1 < len(layers[final]), "decode final layer suffix missing"
    for node in layers[final][cut + 1:]:
        assert BASE_CONV not in node.bases.values(), (final, node.kid)
        assert not durable_state_writer(node), (final, node.kid)
    return final, cut


def check_tile_meta(layers, tiles, desc):
    flat = [(layer, node) for layer, nodes in enumerate(layers)
            for node in nodes]
    assert len(flat) == len(tiles) == EXPECTED_NODES
    assert sum(1 for _, node in flat if node.kid == GDN_ID) == GDN_LAYERS
    counts = {}
    id5_variants = {"R": 0, "arena": 0}
    headless = []
    iq_counts = {key: {kid: 0 for kid in type_counts}
                 for key, (_, _, type_counts) in IQ_GROUPS.items()}
    iq_total = 0
    for (layer, node), (mask, tile_id, token_count, tile_grid) in zip(flat, tiles):
        expected_mask = sum(1 << slot for slot, base in node.bases.items()
                            if base == BASE_ARENA)
        assert mask == expected_mask, (layer, node.kid, mask, expected_mask)
        if tile_id == 0:
            assert (token_count, tile_grid) == (0, 0), (
                layer, node.kid, token_count, tile_grid)
        else:
            assert 0 < tile_grid <= 0xffffffff, (layer, node.kid, tile_grid)
            marker = expected_marker(tile_id)
            assert token_count == marker, (
                layer, node.kid, tile_id, token_count, marker)
            if marker:
                assert node.args[4] >> 32 == 0, (
                    layer, node.kid, tile_id, node.args[4])
        if node.kid in EXPERT_KIDS:
            shape_key = (node.grid, node.args[4], node.args[6],
                         node.args[7], node.args[8], node.args[3])
            assert shape_key in IQ_GROUPS, (layer, node.kid, shape_key)
            exp_grid, exp_rows, _ = IQ_GROUPS[shape_key]
            assert node.bases.get(3) == BASE_ARENA, (layer, node.kid)
            assert node.args[0] == 0 and node.args[11] == 0 and \
                node.bases.get(11) == BASE_IQ, (layer, node.kid, node.args)
            assert (tile_id, tile_grid) == (node.kid, exp_grid), (
                layer, node.kid, node.grid, tile_id, tile_grid,
                (node.kid, exp_grid))
            assert node.grid * 4 == exp_rows and \
                tile_grid == node.grid * 8, (layer, node.kid, exp_rows)
            iq_counts[shape_key][node.kid] += 1
            iq_total += 1
        head = node.args[8] if node.kid in (12, 13, 23) else None
        if node.kid == 5:
            if node.bases.get(0) == BASE_RESIDUAL:
                variant = "R"
            else:
                assert node.bases.get(0) == BASE_ARENA, (layer, node.bases)
                variant = "arena"
            id5_variants[variant] += 1
            key = (5, node.grid, variant)
        else:
            key = (node.kid, node.grid, head)
        expected = TILE_SHAPES.get(key, (0, 0))
        assert (tile_id, tile_grid) == expected, (
            layer, node.kid, node.grid, head, tile_id, tile_grid, expected)
        counts[tile_id, tile_grid] = counts.get((tile_id, tile_grid), 0) + 1
        if node.kid in (1, 14):
            row_bytes = {1: 2176, 14: 3360}[node.kid]
            assert node.args[4] == row_bytes, (layer, node.kid, node.args[4])
        if node.kid in (12, 13, 14, 23) and node.grid == 512:
            assert node.args[8] == 0, (layer, node.kid)
            headless.append(node.kid)
    assert len(headless) == EXPECTED_LAYERS, len(headless)
    assert id5_variants == {"R": 81, "arena": 2}, id5_variants
    assert {tile_id for (_, tile_id, token_count, _) in tiles
            if token_count} == set(TILE_FLAG_KERNELS)
    assert counts == EXPECTED_TILES, counts
    assert iq_total == 80, iq_total
    assert iq_counts == {key: type_counts
                         for key, (_, _, type_counts) in IQ_GROUPS.items()}, iq_counts
    assert counts[(GDN_ID, 1024)] == GDN_LAYERS, counts
    id1 = [node for _, node in flat if node.kid == 1]
    assert len(id1) == EXPECTED_LAYERS, len(id1)
    assert all((node.grid, node.threads) == (384, 128) for node in id1)

    final, cut = final_layer_cut(layers, desc)
    assert final == EXPECTED_LAYERS - 1, final
    index = 0
    full_groups = []
    pruned_groups = []
    pruned_suffix = 0
    for group in range(EXPECTED_LAYERS // GROUP_LAYERS):
        full = 0
        pruned = 0
        for layer in range(group * GROUP_LAYERS,
                           (group + 1) * GROUP_LAYERS):
            for node_index, _ in enumerate(layers[layer]):
                count = 1 if tiles[index][1] else TILE_TOKENS
                index += 1
                full += count
                if layer == final and node_index > cut:
                    pruned_suffix += count
                else:
                    pruned += count
        assert 0 < pruned <= GROUP_MAX_NODES, (group, pruned)
        full_groups.append(full)
        pruned_groups.append(pruned)
    assert index == len(tiles)
    assert full_groups == EXPECTED_GROUPS, full_groups
    assert sum(full_groups) == EXPECTED_RECORDS, sum(full_groups)
    assert pruned_suffix > 0, pruned_suffix
    assert pruned_suffix == EXPECTED_GROUPS[-1] - EXPECTED_PRUNED_GROUPS[-1], pruned_suffix
    expected_pruned = list(full_groups)
    expected_pruned[final // GROUP_LAYERS] -= pruned_suffix
    assert pruned_groups == expected_pruned == EXPECTED_PRUNED_GROUPS, pruned_groups
    assert sum(pruned_groups) == sum(full_groups) - pruned_suffix
    assert sum(pruned_groups) == EXPECTED_PRUNED_RECORDS


def check_plan(layers, relocs, raw, desc, tiles):
    assert len(layers) == EXPECTED_LAYERS
    total_nodes = sum(len(nodes) for nodes in layers)
    assert total_nodes == EXPECTED_NODES, total_nodes
    for layer, nodes in enumerate(layers):
        check_layer(layer, nodes, desc)
    check_tile_meta(layers, tiles, desc)
    attn_layers = [layer for layer in range(EXPECTED_LAYERS) if (layer, 21) in desc]
    assert attn_layers == list(range(3, EXPECTED_LAYERS, 4))
    gdn_layers = [layer for layer in range(EXPECTED_LAYERS) if (layer, 14) in desc]
    assert gdn_layers == [layer for layer in range(EXPECTED_LAYERS) if layer % 4 != 3]
    compacts = [3 * (layer >> 2) + (layer & 3) for layer in gdn_layers]
    assert sorted(compacts) == list(range(GDN_LAYERS))
    kids = {node.kid for nodes in layers for node in nodes}
    assert GDN_ID in kids and ATTN_ID in kids and kids <= KERNEL_IDS
    values = {base: set() for base in range(6)}
    for field, base in relocs.items():
        values[base].add(struct.unpack_from("<Q", raw, field)[0])
    assert values[BASE_RESIDUAL] == {0}
    assert values[BASE_IQ] == {0}
    assert values[BASE_CONV] == {PLE_EMB, PLE_HIST} | {i * CHIST for i in range(GDN_LAYERS)}
    state = {i * GDN_STATE for i in range(GDN_LAYERS)}
    for rank in range(ATTN_LAYERS):
        block = GDN_LAYERS * GDN_STATE + rank * ATTN_BLOCK
        for offset in (0, ATTN_V, ATTN_STATE):
            state.add(block + offset)
    assert values[BASE_STATE] == state
    assert all(value < BASE_LIMITS[BASE_ARENA] for value in values[BASE_ARENA])


def validate_plan(build_sections, build_symbols, layout_sections, layout_symbols):
    info, desc, weights = load_metadata(layout_sections, layout_symbols)
    layers, relocs, raw, tiles = decode_layers(
        build_sections, build_symbols, info, weights)
    check_plan(layers, relocs, raw, desc, tiles)
    return info, layers


def check_negative(info):
    def reject(label, test_info=None, make_descriptor=layout.make_descriptor,
               slot_name=layout.slot_name):
        if test_info is None:
            test_info = info
        try:
            plan.emit_layers(test_info, make_descriptor, slot_name, layout.TYPE_INFO)
        except ValueError:
            return
        raise SystemExit("test_layers: accepted invalid input: " + label)

    norm = "blk.0.hc_attn_norm.weight"
    gate = "blk.0.ffn_gate_exps.weight"
    wrong_tensors = dict(info["tensors"])
    dims, typ, off = wrong_tensors[norm]
    wrong_tensors[norm] = ((4096,) + dims[1:], typ, off)
    reject("wrong shape", test_info=dict(info, tensors=wrong_tensors))
    reject("truncated main", test_info=dict(info, size=info["data_off"] + 32))

    def bad_stride(main_info, name, flags):
        off, typ, cols, rows, desc_flags, stride = layout.make_descriptor(main_info, name, flags)
        if name == gate:
            stride += 1
        return off, typ, cols, rows, desc_flags, stride
    reject("bad expert stride", make_descriptor=bad_stride)

    def reordered(layer, slot, main_info):
        target = 3 if layer == 0 and 21 <= slot <= 26 else layer
        if layer == 0 and slot == 14:
            return None
        return layout.slot_name(target, slot, main_info)
    reject("reordered attention layer", slot_name=reordered)

    expert_args = [0, plan.arena(X), plan.arena(GU), plan.arena(TABLE),
                   2048, 0, 512, 9, 0, 0, 0, plan.S] + [0] * 4
    expert_args[8] = 1
    try:
        plan.tile_schedule(21, 2048, expert_args)
    except ValueError:
        pass
    else:
        raise SystemExit("test_layers: accepted invalid expert node")


def check(build_dir):
    with tempfile.TemporaryDirectory(prefix="q4_layers_") as temp_dir:
        tmp = Path(temp_dir)
        build_sections, build_symbols = assemble(build_dir / "layers.inc", tmp, "build_layers")
        layout_sections, layout_symbols = assemble(build_dir / "layout.inc", tmp, "build_layout")
        info, layers = validate_plan(
            build_sections, build_symbols, layout_sections, layout_symbols)
        text = plan.emit_layers(info, layout.make_descriptor,
                                layout.slot_name, layout.TYPE_INFO)
        sections, symbols = assemble(None, tmp, "generated", text=text)
        names = ("gb_layer_nodes", "gb_layer_nodes_end", "gb_layer_index",
                 "gb_layer_relocs", "gb_layer_relocs_end",
                 "gb_tile_meta", "gb_tile_meta_end")
        assert all(symbols[name] == build_symbols[name] for name in names)
        assert sections == build_sections
        check_negative(info)
        bad_record = dict(build_sections)
        data = bytearray(build_sections[".data"])
        struct.pack_into("<Q", data, 2 * NODE_BYTES + 4 * 8, 8705)
        bad_record[".data"] = bytes(data)
        bad_reloc = dict(build_sections)
        rodata = bytearray(build_sections[".rodata"])
        struct.pack_into("<I", rodata, build_symbols["gb_layer_relocs"], 0x01000000)
        bad_reloc[".rodata"] = bytes(rodata)
        bad_mask = dict(build_sections)
        tile = bytearray(build_sections[".rodata.gb_tile"])
        struct.pack_into("<H", tile, 0,
                         struct.unpack_from("<H", tile, 0)[0] ^ 1)
        bad_mask[".rodata.gb_tile"] = bytes(tile)
        bad_grid = dict(build_sections)
        tile = bytearray(build_sections[".rodata.gb_tile"])
        for pos in range(0, len(tile), TILE_BYTES):
            if tile[pos + 2]:
                struct.pack_into("<I", tile, pos + 4,
                                 struct.unpack_from("<I", tile, pos + 4)[0] + 1)
                break
        bad_grid[".rodata.gb_tile"] = bytes(tile)
        flat = [(layer, node) for layer, nodes in enumerate(layers)
                for node in nodes]
        tiles = list(struct.iter_unpack("<HBBI",
                                        build_sections[".rodata.gb_tile"]))
        expert_at = next(index for index, (_, node) in enumerate(flat)
                         if node.kid in EXPERT_KIDS and node.grid == 2048)
        bad_table = dict(build_sections)
        data = bytearray(build_sections[".data"])
        slot = expert_at * NODE_BYTES + 3 * 8
        assert struct.unpack_from("<Q", data, slot)[0] == TABLE
        struct.pack_into("<Q", data, slot, TABLE + 128)
        bad_table[".data"] = bytes(data)
        bad_shift = dict(build_sections)
        data = bytearray(build_sections[".data"])
        slot = expert_at * NODE_BYTES + 7 * 8
        assert struct.unpack_from("<Q", data, slot)[0] == 9
        struct.pack_into("<Q", data, slot, 10)
        bad_shift[".data"] = bytes(data)
        bad_expert = dict(build_sections)
        data = bytearray(build_sections[".data"])
        slot = expert_at * NODE_BYTES + 8 * 8
        assert struct.unpack_from("<Q", data, slot)[0] == 0
        struct.pack_into("<Q", data, slot, 1)
        bad_expert[".data"] = bytes(data)
        flagged_at = next(index for index, (_, tile_id, token_count, _)
                          in enumerate(tiles)
                          if expected_marker(tile_id) == TILE_TOKENS)
        missing_marker = dict(build_sections)
        tile = bytearray(build_sections[".rodata.gb_tile"])
        struct.pack_into("<B", tile, flagged_at * TILE_BYTES + 3, 0)
        missing_marker[".rodata.gb_tile"] = bytes(tile)
        unmarked_at = next(index for index, (_, tile_id, token_count, _)
                           in enumerate(tiles)
                           if tile_id and expected_marker(tile_id) == 0)
        spurious_marker = dict(build_sections)
        tile = bytearray(build_sections[".rodata.gb_tile"])
        struct.pack_into("<B", tile, unmarked_at * TILE_BYTES + 3,
                         TILE_TOKENS)
        spurious_marker[".rodata.gb_tile"] = bytes(tile)

        def expect_invalid(label, artifact):
            try:
                validate_plan(artifact, build_symbols, layout_sections, layout_symbols)
            except AssertionError:
                return
            raise SystemExit("test_layers: accepted invalid artifact: " + label)
        expect_invalid("modified record", bad_record)
        expect_invalid("broken relocation", bad_reloc)
        expect_invalid("wrong tile mask", bad_mask)
        expect_invalid("wrong tile grid", bad_grid)
        expect_invalid("wrong expert table", bad_table)
        expect_invalid("wrong expert shift", bad_shift)
        expect_invalid("invalid expert node", bad_expert)
        expect_invalid("missing tile marker", missing_marker)
        expect_invalid("spurious tile marker", spurious_marker)
        for kid in sorted(TILE_FLAG_KERNELS):
            at = next(index for index, (_, node) in enumerate(flat)
                      if node.kid == kid)
            bad_arg = dict(build_sections)
            data = bytearray(build_sections[".data"])
            struct.pack_into("<I", data, at * NODE_BYTES + 36, 1)
            bad_arg[".data"] = bytes(data)
            expect_invalid("nonzero ID%d arg4 high" % kid, bad_arg)
        for label, pick, shape in (
                ("tiled arena ID5",
                 lambda node: node.kid == 5 and
                 node.bases.get(0) == BASE_ARENA, (5, 32)),
                ("scalar ID5 R",
                 lambda node: node.kid == 5 and
                 node.bases.get(0) == BASE_RESIDUAL, (0, 0)),
                ("mutated ID8 up",
                 lambda node: node.kid == 8 and node.grid == 512,
                 (8, 4095)),
                ("mutated ID14", lambda node: node.kid == 14,
                 (14, 4095)),
                ("mutated ID2", lambda node: node.kid == 2,
                 (2, 4095)),
                ("scalar expert gate/up",
                 lambda node: node.kid == 21 and node.grid == 2048,
                 (0, 0)),
                ("wrong expert gate/up grid",
                 lambda node: node.kid == 21 and node.grid == 2048,
                 (21, 8192)),
                ("wrong expert down grid",
                 lambda node: node.kid == 21 and node.grid == 4096,
                 (21, 16384))):
            at = next(index for index, (_, node) in enumerate(flat)
                      if pick(node))
            bad = dict(build_sections)
            tile = bytearray(build_sections[".rodata.gb_tile"])
            mask, _, _ = struct.unpack_from("<HBB", tile, at * TILE_BYTES)
            struct.pack_into("<HBBI", tile, at * TILE_BYTES, mask,
                             shape[0], expected_marker(shape[0]), shape[1])
            bad[".rodata.gb_tile"] = bytes(tile)
            expect_invalid(label, bad)
        return "GDN ID%d, attention ID%d, %d layers, %d nodes" % (
            GDN_ID, ATTN_ID, len(layers), sum(len(nodes) for nodes in layers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path, default=Path("build"))
    build_dir = (ROOT / parser.parse_args().build).resolve()
    if not build_dir.is_dir():
        raise SystemExit("test_layers: build directory not found: %s" % build_dir)
    print("layer plan tests: PASS (%s; invalid inputs rejected)" % check(build_dir))


if __name__ == "__main__":
    sys.exit(main())
