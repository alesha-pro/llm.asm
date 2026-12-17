"""Compare shared-weight body launches with two real decode GEMVs."""
import struct
import sys
from pathlib import Path

import numpy as np

from sass_emu import Kernels, Memory


def check_q8_addresses(kernels, image):
    """The functional emulator does not model SM86 IMAD latency."""
    pc = kernels.syms['k_gemm_q8_dp4a_b2']
    cycle = 0
    written, gaps = {}, {}
    while (ins := kernels.code[pc]).op != 'LDG':
        if ins.op == 'BRA':
            written.clear()
        elif ins.op == 'IMAD' and 'WIDE' in ins.mods:
            dst, _, _, base = ins.ops
            if base in written:
                delay = cycle - written[base]
                assert delay >= 5, (hex(pc), base, delay, ins.text)
                gaps[base] = delay
            written[dst] = cycle
        ctrl, = struct.unpack_from('<Q', image, pc + 8)
        cycle += (ctrl >> 41) & 15
        pc += 16
    # Require coverage for both the activation and scale address chains.
    assert {'R8', 'R26'} <= gaps.keys(), gaps
    print('paired Q8 address delays (cycles):', gaps)


def check(kernels, kind, width, rows, zero=None):
    rng = np.random.default_rng(width + rows)
    if kind == 'q5':
        weights = rng.integers(256, size=(rows, width // 256, 176), dtype='u1')
        scales = rng.uniform(-.01, .01, (*weights.shape[:2], 2)).astype('<f2')
        weights[:, :, :4] = scales.view('u1')
        # Body pairing requires --no-kq-gemm, including in the solo reference.
        single, pair = 'k_gemv_q5k_1w', 'k_gemm_q5k_decode_b2'
    else:
        weights = rng.integers(256, size=(rows, width * 34 // 32), dtype='u1')
        scales = rng.uniform(-.1, .1, (rows, width // 32)).astype('<f2')
        weights[:, width:] = scales.view('u1')
        single, pair = 'k_gemv_q8_dp4a', 'k_gemm_q8_dp4a_b2'

    mem = Memory()
    w = mem.alloc(weights.nbytes)
    mem.put(w, weights)
    inputs = rng.standard_normal((2, width)).astype('<f4')
    if zero is not None:
        inputs[zero] = 0
    x = mem.alloc(inputs.nbytes)
    mem.put(x, inputs)

    def project(name, first, count):
        n = rows * count
        out = mem.alloc((n + 4) * 4)
        guard = np.full(4, 0xdeadbeef, dtype='<u4')
        mem.put(out, np.full(n, np.nan, dtype='<f4'))
        mem.put(out + n * 4, guard)
        src = x + first * width * 4
        args = struct.pack('<QQQIIII', w, src, out, rows, width, weights.strides[0], 0)
        if kind == 'q8':
            q = mem.alloc(count * width)
            sc = mem.alloc(count * width // 4)
            quant = struct.pack('<QQQI', q, sc, src, count * width)
            kernels.launch('k_quant_q8_1_vec', (count * width // 256,), 256, quant, mem, regs=32)
            args = args.ljust(0x70, b'\0') + struct.pack('<QQ', q, sc)
        grid = ((rows + 3) // 4, count if kind == "q8" else 1)
        kernels.launch(name, grid, 128, args, mem,
                       regs=72 if name == pair else 64)
        np.testing.assert_array_equal(mem.get(out + n * 4, '<u4', 4), guard)
        return mem.get(out, '<f4', n)

    ref = np.stack([project(single, i, 1) for i in range(2)])
    assert np.isfinite(ref).all() and not np.array_equal(ref[0], ref[1])
    actual = project(pair, 0, 2).reshape(ref.shape)
    np.testing.assert_array_equal(actual.view('<u4'), ref.view('<u4'))
    if zero is not None:
        np.testing.assert_array_equal(actual[zero], 0)
    print(f'{pair} M={rows} K={width} zero={zero}: both rows bit-identical')


if __name__ == '__main__':
    build = Path(sys.argv[1])
    kernels = Kernels(build / 'sm86.dis', build / 'syms')
    check_q8_addresses(kernels, (build / 'sm86.bin').read_bytes())
    check(kernels, 'q5', 2048, 7)
    check(kernels, 'q5', 256, 4, zero=0)
    check(kernels, 'q5', 768, 1, zero=1)
    check(kernels, 'q8', 2048, 7)
    check(kernels, 'q8', 4096, 4)
    check(kernels, 'q8', 1024, 2, zero=0)
    check(kernels, 'q8', 4096, 1, zero=1)
