"""Exercise persistent Q6 row strides and the final device reduction."""
from pathlib import Path
import struct
import sys
import numpy as np
from sass_emu import Kernels, Memory


def project(k, rows, width, grid, tied, selected=None):
    mem = Memory()
    rng = np.random.default_rng(rows)
    blocks = width // 256
    base = mem.alloc(rows * blocks * 210)
    selected = range(grid) if selected is None else selected
    tiles = [i for i in range((rows + 3) // 4) if i % grid in selected]
    for tile in tiles:
        start = tile * 4
        w = rng.integers(0, 256, (min(4, rows-start), blocks, 210), dtype=np.uint8)
        w[:, :, 208:] = np.array([0.02], '<f2').view('u1')
        if tied:
            if tile == tiles[0]:
                first = w[0].copy()
            w[:] = first
        mem.put(base + start * blocks * 210, w)
    x = mem.alloc(width * 4)
    mem.put(x, rng.standard_normal(width).astype('<f4'))
    q, scales = mem.alloc(width), mem.alloc(width // 4)
    k.launch('k_quant_q8_1_vec', (blocks,), 256,
             struct.pack('<QQQI', q, scales, x, width), mem, regs=32)
    y, scratch = mem.alloc(rows * 4), mem.alloc(grid * 8)
    params = struct.pack('<QQQIIIIQ', y, base, q, rows, width, blocks * 210, 0, scales)
    k.launch('k_matvec_q6_k_q8_1', ((rows + 3) // 4,), 128, params, mem,
             regs=48, ctas=[(i, 0, 0) for i in tiles])
    k.launch('k_q6_persistent', (grid,), 128,
             params + struct.pack('<QQQI', scratch, 0, 0, grid), mem,
             regs=64, shmem=1024, ctas=[(c, 0, 0) for c in selected])
    for c in selected:
        ids = [i for start in range(4*c, rows, 4*grid)
               for i in range(start, min(start+4, rows))]
        ref = [mem.get(y + 4*i, '<f4', 1)[0] for i in ids]
        assert np.isfinite(ref).all()
        best = int(np.argmax(ref))
        assert mem.read(scratch + c * 8, 8) == struct.pack('<fI', ref[best], ids[best])
    print('CTA winners bit-exact:', rows, width, grid, tied, list(selected))


def reduce(k):
    mem = Memory()
    scratch, out = mem.alloc(8192), mem.alloc(4)
    for count in (128, 1024):
        for winner in [*range(0, count, 128), count - 1]:
            values = np.zeros((count, 2), dtype='<u4')
            values[:, 1] = np.arange(count)
            values[[winner, count - 1], 0] = 0x40000000
            mem.put(scratch, values)
            mem.put(out, np.array([0xffffffff], dtype='<u4'))
            k.launch('k_argmax_fast_p2', (1,), 128,
                     struct.pack('<QQI', scratch, out, count), mem, regs=32)
            assert mem.get(out, '<u4', 1)[0] == winner
    print('128/1024 pairs, all tiles, ties and last item passed')


if __name__ == '__main__':
    path = Path(sys.argv[1])
    kernels = Kernels(path / 'sm86.dis', path / 'syms')
    for case in ((17, 2048, 2, False), (15, 2048, 2, True), (9, 2048, 1, False)):
        project(kernels, *case)
    # The last partial grid sweep ends at CTA 639.
    project(kernels, 248320, 2048, 1024, False, (639, 640))
    reduce(kernels)
