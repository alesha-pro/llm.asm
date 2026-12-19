"""Compare SM86 vector attention from default and early builds on identical KV."""
from pathlib import Path
import struct
import sys

import numpy as np
from sass_emu import Kernels, Memory


def attention(k, pos, stripes=False):
    rng = np.random.default_rng(455)
    mem = Memory()

    def tensor(size, dtype):
        data = rng.standard_normal(size).astype(dtype)
        addr = mem.alloc(data.nbytes)
        mem.put(addr, data)
        return addr

    q = tensor(256, '<f4')
    key = tensor((pos + 1) * 256, '<f2')
    value = tensor((pos + 1) * 256, '<f2')
    gate = tensor(512, '<f4')
    out, state = mem.alloc(1024), mem.alloc(16)
    mem.write(state, struct.pack('<4I', 0, pos, 1, 0))
    mem.write(out, b'\xff' * 1024)
    args = struct.pack('<6Q3If', q, key, value, gate, out, state, 1, 1, 0, 1/16)
    if stripes:
        args += struct.pack('<Q', mem.alloc(32 * 1056))
        k.launch('k_attn_gate_256_stripes', (1, 1, 8), 128, args, mem, regs=56)
        k.launch('k_attn_merge_stripes', (1,), 256, args, mem, regs=40)
    else:
        k.launch('k_attn_gate_256_half', (1,), 128, args, mem, regs=64, shmem=0x1400)
    assert np.isfinite(mem.get(out, '<f4', 256)).all()
    return mem.get(out, '<u4', 256)


if __name__ == '__main__':
    base, early = [Kernels(p / 'sm86.dis', p / 'syms') for p in map(Path, sys.argv[1:])]
    for pos in (511, 512, 513, 1023):
        expected = attention(base, pos)
        if pos == 512:
            # Confirm the fixture detects the former eight-CTA reduction.
            assert not np.array_equal(attention(early, pos, stripes=True), expected)
        actual = attention(early, pos)
        np.testing.assert_array_equal(actual, expected)
        print(pos, 'vector output bit-exact')
