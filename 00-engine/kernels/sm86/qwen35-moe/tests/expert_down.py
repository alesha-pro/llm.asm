"""Compare one real ED output column across grouped routes with the stock kernel."""
from collections import Counter
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'tools/sass-toolchain'))
import sm86_emu as emu
from sass_emu import Kernels


class WeightReads(emu.Memory):
    weights = end = 0

    def read(self, va, n):
        if self.weights <= va < self.end:
            self.reads[(va-self.weights)//self.stride] += n
        return super().read(va, n)


def check(k, group, bits, ids, column):
    n = len(ids)
    rng = np.random.default_rng(875*n + bits)
    size = 144 if bits == 4 else 176
    m = WeightReads()
    src = m.put(ids)
    jobs = m.zeros(4096, fill=255)
    group.launch('k_q4_moe_group', (n*2, 1), 128, struct.pack('<QQI', src, jobs, n*8), m, regs=27, shmem=1024)
    expected = Counter()
    reuse = []
    for start in range(0, ids.size, 32):
        order = np.argsort(ids.ravel()[start:start+32], kind='stable') + start
        experts = ids.ravel()[order]
        np.testing.assert_array_equal(m.get(jobs+2048+start*2, '<u2', len(order)),
                                      256*experts + order)
        reuse.append(np.count_nonzero(experts[::2] == experts[1::2]) >= 4)
        if not reuse[-1]:
            expected.update(map(int, experts))
            continue
        for row in experts.reshape(-1, 8):
            expected.update(map(int, row[np.r_[True, row[1:] != row[:-1]]]))
    x = m.put(rng.normal(size=(n, 8, 512)).astype('<f4'))
    prob = m.put(rng.random((n, 8), dtype=np.float32))
    m.stride = 2048*size*2
    m.weights = m.alloc(256*m.stride)
    m.end = m.weights + 256*m.stride
    counts = Counter(map(int, ids.ravel()))
    for expert in counts:
        blocks = rng.integers(256, size=(4, 2, size), dtype='u1')
        blocks[:, :, :4] = rng.uniform(.001, .02, (4, 2, 2)).astype('<f2').view('u1')
        m.write(m.weights + expert*m.stride + (column & ~3)*2*size, blocks)

    def run(grouped, bounded=False):
        y = m.zeros(n*2048*4, fill=255)
        params = struct.pack('<5Q6IQ', m.weights, x, y, src, prob,
                             2048, 512, size*2, 8, 0, n, jobs)
        m.reads = Counter()
        if grouped:
            # The functional emulator enforces the highest usable register.
            engine = group if bounded else k
            tiles = (n+3)//4
            engine.launch(f'k_expert_down_q{bits}', (2048, tiles), 128, params, m,
                          regs=67 if bounded else 72, shmem=4096,
                          ctas=[(j, t, 0) for t in reversed(range(tiles))
                                for j in range(column & ~3, (column & ~3)+4)])
            loads = {e: c*4 for e, c in expected.items()}
        else:
            k.launch(f'k_moe_down_q{bits}k_accum', (512, n), 128, params, m,
                     regs=64, ctas=[(column//4, i, 0) for i in range(n)])
            loads = {e: c*4 for e, c in counts.items()}
        lane_bytes = 32*2*(20 if bits == 4 else 24)
        assert m.reads == {e: c*lane_bytes for e, c in loads.items()}, m.reads
        output = m.get(y, '<u4', n*2048).reshape(n, 2048)
        assert np.isfinite(output.view('<f4')).sum() == n*4
        return output[:, (column & ~3):(column & ~3)+4]

    reference = run(False)
    np.testing.assert_array_equal(run(True), reference)
    if n in (3, 4):
        np.testing.assert_array_equal(run(True, bounded=True), reference)
    print(f'Q{bits}_K {n} rows, reuse={reuse}: {sum(expected.values())}/{ids.size} '
          'weight row loads per column, stock bits exact', flush=True)


def suite(directory):
    build = directory / 'expert'
    flags = ('-DQ4_MIXED -DQ4_HTTP -DQ4_BATCH_WIDE -DQ4_MOE_WALK -DQ4_MOE_X4 '
             '-DQ4_WIDE_MOE -DQ4_EXPERT_DOWN')
    subprocess.run(['make', '-s', f'BUILD={build}', f'SASS_DEFINES={flags}', 'all'], check=True)
    k = emu.Kernels.from_object(build / 'kernels.o', emu.DENSE_MACRO_FILES)
    group = Kernels.from_object(build / 'kernels.o')
    for bits in (4, 5):
        for n in (3, 4, 8, 13, 16):
            ids = np.arange(n*8, dtype='<u4').reshape(n, 8)
            if n == 3:
                ids = np.tile(ids[0], (n, 1))
            elif n == 8:
                # The same expert can straddle two independent tiles.
                ids[4, 0] = 31
                ids[5:, 0] = 255
            elif n == 13:
                ids = np.stack([np.roll(ids[0], i) for i in range(n)])
            elif n == 16:
                ids[:, 1] = 255
                ids[1::2, 5] = 0
            check(k, group, bits, ids, 2047 if n == 16 else n-3)
