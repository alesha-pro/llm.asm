"""Compare the same attention with packed and shuffled physical pages."""
import struct
from pathlib import Path
import sys
import numpy as np
from sass_emu import Memory, Kernels


def check(base, new, pos, striped):
    m = Memory()
    def put(a):
        va = m.alloc(a.nbytes)
        m.put(va, a)
        return va
    rng = np.random.default_rng(pos)
    def floats(n):
        return put(rng.normal(size=n).astype('<f4'))
    table = m.alloc(4096)
    flat = []
    for offset in (0, 2048):
        plane = rng.normal(size=(3, 256, 256)).astype('<f2')
        flat.append(put(plane))
        for i in (2, 0, 1):
            m.write(table+offset+8*i, struct.pack('<Q', put(plane[i])))
    q, gate = floats(256), floats(512)
    state = put(np.array([42, pos, 1], '<u4'))
    def launch(prog, k, v):
        out, tiles = floats(256), m.alloc(32*1056)
        args = struct.pack('<6Q3IfQ', q,k,v,gate,out,state,1,1,0,0.0625,tiles)
        name = 'k_attn_gate_256_' + ('stripes' if striped else 'half')
        # The emulator takes the highest usable index, including the SM86 launch margin.
        limit = (56 if striped else 64) - 4
        prog.launch(name, (1, 1, 8 if striped else 1), 128, args, m, regs=limit)
        return m.read(tiles,32*1056) if striped else m.read(out,1024)
    expected = launch(base, *flat)
    actual = launch(new, table, table+2048)
    assert expected == actual, (pos,striped)
    print(pos, 'stripe' if striped else 'vector', 'bit exact')


def wide(base, new):
    m = Memory()
    rng = np.random.default_rng(17)

    def put(a):
        addr = m.alloc(a.nbytes)
        m.put(addr, a)
        return addr

    def floats(n):
        return put(rng.normal(size=n).astype('<f4'))

    positions = (1024, 255, 1025, 256, 512)
    order = (1, 3, 4, 2, 0)  # short rows first, striped rows in reverse
    n = len(order)
    desc = m.alloc(64*n)
    x, k, v = floats(n*512), floats(n*256), floats(n*256)
    qn, kn = floats(256), floats(256)
    q, out, tiles = m.alloc(n*1024), m.alloc(n*1024), m.alloc(n*32*1056)

    def rope(row, dst, kc, vc, state):
        return struct.pack('<10Q4I3fI', x+row*2048, k+row*1024, v+row*1024, dst,
                           kc, vc, qn, kn, 0, state, 1, 1, 256, 64, 1e-6, 1/256, 0.65, 1)

    def attention(src, kc, vc, gate, dst, state):
        return struct.pack('<6Q3IfQ', src, kc, vc, gate, dst, state, 1, 1, 0, 0.0625, tiles)

    expected = []
    for i, pos in enumerate(positions):
        table = m.alloc(4096)
        if i == 0:
            first = table
        flat, pages = [], []
        for offset in (0, 2048):
            plane = rng.normal(size=(5, 256, 256)).astype('<f2')
            flat.append(put(plane))
            for j in (2, 0, 4, 1, 3):
                page = put(plane[j])
                m.write(table + offset + 8*j, struct.pack('<Q', page))
                pages.append((page, flat[-1] + j*plane[0].nbytes))
        state = put(np.array([42, pos, 1], '<u4'))
        m.write(desc + 64*order.index(i), struct.pack('<Q8xQQI', state, table, table+2048, i))
        ref_q, ref_out = m.alloc(1024), m.alloc(1024)
        base.launch('k_qk_norm_rope_kv_half', (3, 1, 1), 128, rope(i, ref_q, *flat, state),
                    m, regs=48-4)
        args = attention(ref_q, *flat, x+i*2048, ref_out, state)
        if pos < 1024:
            base.launch('k_attn_gate_256_half', (1, 1, 1), 128, args, m, regs=64-4)
        else:
            base.launch('k_attn_gate_256_stripes', (1, 1, 8), 128, args, m, regs=56-4)
            base.launch('k_attn_merge_stripes', (1, 1, 1), 256, args, m, regs=40-4)
        expected.append((ref_q, ref_out, pages))

    args = rope(0, q, first, first+2048, desc)
    new.launch('k_qk_rope_wide', (3, n, 1), 128, args, m, regs=50-4)
    for i, (ref_q, _, pages) in enumerate(expected):
        assert m.read(q+i*1024, 1024) == m.read(ref_q, 1024), ('Q', i)
        for page, ref in pages:
            assert m.read(page, 256*512) == m.read(ref, 256*512), ('KV', i, page)
    m.write(tiles, bytes(n*32*1056))
    args = attention(q, first, first+2048, x, out, desc)
    new.launch('k_attn_vector_wide', (1, 3, 1), 128, args, m, regs=66-4)
    args = attention(q, first, first+2048, x, out, desc+3*64)
    new.launch('k_attn_stripes_wide', (1, 2, 8), 128, args, m, regs=66-4)
    new.launch('k_attn_merge_wide', (1, 2, 1), 256, args, m, regs=40-4)
    assert np.isfinite(m.get(out, np.float32, n*256)).all()
    for i, (_, ref_out, _) in enumerate(expected):
        assert m.read(out+i*1024, 1024) == m.read(ref_out, 1024), ('attention', i)
    print('wide Q, paged KV writes, vector and merged stripes bit exact', positions)


def prefill(base, new, pos, batch, kind, dtype):
    """Compare real multi-page prefill, including a ragged final query."""
    m = Memory()
    rng = np.random.default_rng(pos)

    def put(a):
        addr = m.alloc(a.nbytes)
        m.put(addr, a)
        return addr

    def floats(shape, dt='<f4'):
        return rng.normal(size=shape).astype(dt)

    table = m.alloc(4096)
    planes = []
    for offset in (0, 2048):
        data = floats((2, 256, 256), dtype)
        planes.append(put(data))
        for i in (1, 0):
            m.write(table + offset + 8*i, struct.pack('<Q', put(data[i])))
    heads = 8 if kind == 'gqa8' else 1
    width = 256 * heads
    q, gate = put(floats((batch, width))), put(floats((batch, width * 2)))
    state = put(np.array([0, pos, batch], '<u4'))

    def run(prog, k, v):
        out = put(np.full((batch, width), np.nan, '<f4'))
        args = struct.pack('<6Q3If4I', q, k, v, gate, out, state, heads, 1, 3 if heads == 8 else 0,
                           0.0625, batch, width, 256, pos)
        tiles = (batch + 15) // 16
        if kind in ('qsa', 'gqa8'):
            args += bytes(8)  # no Stream-K plan
            if heads == 8:
                prog.launch('k_flash256_qsa_gqa8', (1, (batch+7)//8, 1), 128, args, m, regs=232 - 4)
            else:
                prog.launch('k_flash256_qsa', (1, (batch+7)//8, 4), 32, args, m, regs=224 - 4)
        elif kind == 'vector':
            prog.launch('k_attn_gate_256_half', (1, batch, 1), 128, args, m, regs=64 - 4)
        elif kind == 'flash':
            prog.launch('k_flash256_half', (1, tiles, 4), 32, args, m, regs=224 - 4)
        else:
            name = 'k_attn_gate_256_prefill' + ('_half' if dtype == '<f2' else '')
            prog.launch(name, (1, tiles, 1), 128, args, m, regs=128 - 4)
        assert np.isfinite(m.get(out, np.float32, batch * width)).all()
        return m.read(out, batch * width * 4)

    assert run(base, *planes) == run(new, table, table + 2048)
    print(pos, batch, kind, dtype, 'bit exact')


def sparse(base, new, length, chunk, prefill=False):
    """Compare one output slice with independent flat KV at a nonzero KV head."""
    m = Memory()
    rng = np.random.default_rng(length)

    def put(a):
        addr = m.alloc(a.nbytes)
        m.put(addr, a)
        return addr

    batch = 9 if prefill else 1
    pos = length - batch
    state = put(np.array([0, pos, batch], '<u4'))
    table = m.alloc(4096)
    flat = []
    pages = (length + 255) // 256
    for offset in (0, 2048):
        plane = rng.standard_normal((pages, 256, 512), dtype=np.float32).astype('<f2')
        flat.append(put(plane))
        for i in rng.permutation(pages):
            m.write(table + offset + 8*int(i), struct.pack('<Q', put(plane[i])))
    q = put(rng.standard_normal((batch, 4096), dtype=np.float32))
    gate = put(rng.standard_normal((batch, 8192), dtype=np.float32))
    # Include a distant pool and the last complete one, plus the descending
    # unpooled tail. A pool ordinal is not a token or a physical block ID.
    n = pos//4 if prefill else length//4
    selected = rng.choice(n-1, 511, replace=False).tolist() + [n-1]
    if prefill:
        pools = put(np.array(sorted(selected), '<u4'))
        mask = put(np.full(512, 255, '<u4'))
        count = put(np.array([512], '<u4'))
        extra = struct.pack('<4I4Q', batch, 4096, 512, pos, 0, pools, mask, count)
    else:
        extra = struct.pack('<QQ', 0, put(np.array(selected, '<u4')))

    def run(prog, k, v):
        out = put(np.full((batch, 16, 256), np.nan, '<f4'))
        args = struct.pack('<6Q3If', q, k, v, gate, out, state, 16, 2, 3, 0.0625) + extra
        if prefill:
            name = 'k_flash256_qsa_sparse' + ('_gqa8' if chunk is None else '')
            if chunk is None:
                prog.launch(name, (2, 2, 1), 128, args, m, 8704, [(1, 0, 0)], 232-4)
            else:
                prog.launch(name, (16, 2, 4), 32, args, m, 2048, [(8, 0, chunk)], 232-4)
        else:
            prog.launch('k_flash256_dec_gqa8_sparse', (2, 1, 4), 128, args, m,
                        8192, [(1, 0, chunk)], 224-4)
        data = m.get(out, '<f4', batch*4096).reshape(batch, 16, 256)
        result = data[:8, 8:16] if prefill else data[:, 8:]
        if chunk is not None:
            result = result[:, :1 if prefill else 8, chunk*64:chunk*64+64]
        assert np.isfinite(result).all() and result.any()
        return result.tobytes()

    assert run(base, *flat) == run(new, table, table + 2048), (length, chunk)
    print('sparse', 'prefill' if prefill else 'decode', length, chunk, 'bit exact')


if __name__ == '__main__':
    b, p = [Kernels.from_object(Path(x) / 'kernels.o') for x in sys.argv[1:]]
    if 'k_qk_rope_wide' in p.syms:
        wide(b, p)
        for chunk, length in enumerate((2052, 4097, 8194, 16383)):
            sparse(b, p, length, chunk)
        for chunk in (2, None):
            sparse(b, p, 4111, chunk, prefill=True)
    for pos in [255, 256, 513]:
        check(b,p,pos,pos>=512)

    prefill(b, p, 253, 7, 'vector', '<f2')
    prefill(b, p, 251, 9, 'qsa', '<f2')
    prefill(b, p, 249, 15, 'gqa8', '<f2')
    prefill(b, p, 240, 16, 'flash', '<f2')
    prefill(b, p, 256, 16, 'flash', '<f2')
    prefill(b, p, 249, 17, 'simt', '<f2')
    prefill(b, p, 249, 17, 'simt', '<f4')
