"""Compare the assembled two-row Q6_K head against two single-row launches."""
import struct
import sys
from pathlib import Path

import numpy as np

from sass_emu import Kernels, Memory


def check(kernels, width, rows, zero_row=None):
    rng = np.random.default_rng(width)
    stride = width // 256 * 210
    weights = rng.integers(256, size=(rows, width // 256, 210), dtype=np.uint8)
    scales = rng.uniform(-0.1, 0.1, weights.shape[:2]).astype('<f2')
    weights[:, :, 208:] = scales.view('u1').reshape(rows, -1, 2)
    inputs = rng.standard_normal((2, width)).astype('<f4')
    if zero_row is not None:
        inputs[zero_row] = 0
    mem = Memory()
    w = mem.alloc(weights.nbytes)
    mem.put(w, weights)
    x = mem.alloc(inputs.nbytes)
    mem.put(x, inputs)

    def project(first, count, name):
        q = mem.alloc(count * width)
        scales = mem.alloc(count * width // 4)
        # A partial final CTA must not store past the last logit. The
        # emulator maps full pages, so an overrun would otherwise be silent.
        size = count * rows
        out = mem.alloc((size + 4) * 4)
        guard = np.full(4, 0xdeadbeef, dtype='<u4')
        mem.put(out, np.full(size, np.nan, dtype='<f4'))
        mem.put(out + size * 4, guard)
        quant = struct.pack('<QQQI', q, scales, x + first * width * 4, count * width)
        kernels.launch('k_quant_q8_1_vec', (count * width // 256,), 256, quant, mem, regs=32)
        params = struct.pack('<QQQIIIIQ', out, w, q, rows, width, stride, 0, scales)
        kernels.launch(name, ((rows + 3) // 4,), 128, params, mem, regs=56)
        np.testing.assert_array_equal(mem.get(out + size * 4, '<u4', 4), guard)
        return mem.get(out, '<f4', size)

    ref = np.stack([project(i, 1, 'k_matvec_q6_k_q8_1') for i in range(2)])
    assert np.isfinite(ref).all() and not np.array_equal(ref[0], ref[1])
    pair = project(0, 2, 'k_gemm_q6_k_q8_1_b2').reshape(ref.shape)
    np.testing.assert_array_equal(pair.view('<u4'), ref.view('<u4'))
    if zero_row is not None:
        np.testing.assert_array_equal(pair[zero_row], 0)
    print(f'Q6_K M={rows} K={width} zero_row={zero_row}: both rows bit-identical')


if __name__ == '__main__':
    build = Path(sys.argv[1])
    kernels = Kernels(build / 'sm86.dis', build / 'syms')
    for width in (256, 768, 2048):
        check(kernels, width, 7)
    # All CTA remainders, including a full tile and a single output.
    check(kernels, 256, 1, zero_row=0)
    check(kernels, 512, 4)
    check(kernels, 512, 6, zero_row=1)
