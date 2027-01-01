"""Compare fused HC outputs to the three original kernels on the same Q8_0 rows."""
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from sass_emu import Kernels, Memory

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'tools/sass-toolchain'))
import sm86_emu


def build_and_check(directory):
    obj = directory / 'kernels.o'
    subprocess.run(['make', '-s', f'BUILD={directory}', 'SASS_DEFINES=-DQ4_RESIDENT_DECODE',
                    str(obj)], check=True)
    check(obj)


class Bounds(Memory):
    def read(self, va, n):
        assert any(a <= va and va+n <= b for a, b in self.inputs), (hex(va), n)
        return super().read(va, n)


def check(obj):
    compare(sm86_emu.Kernels.from_object(obj, sm86_emu.DENSE_MACRO_FILES), 104)
    compare(Kernels.from_object(obj), 104-4)
    print('Resident SASS: Q8 HC down + SiLU and raw injection match stock bits')


def compare(k, regs):
    rng = np.random.default_rng(71)
    m = Bounds()
    m.top = (1 << 32) - 16384

    def put(data):
        p = m.alloc(data.nbytes)
        m.put(p, data)
        return p

    x = put(rng.standard_normal(8192).astype('<f4'))
    weights = rng.integers(256, size=(260, 256, 34), dtype='u1')
    weights[:, :, :2] = rng.uniform(-.002, .002, (260, 256)).astype('<f2').view('u1').reshape(260, 256, 2)
    down, inject = put(weights[:256]), put(weights[256:])
    inputs = [(x, x+32768), (down, down+256*8704), (inject, inject+4*8704)]
    lo, inj = m.alloc(1024), m.alloc(16)
    tiles = [0, 31, 63]
    m.inputs = inputs + [(lo, lo+1024)]
    for w, out, rows, blocks in ((down, lo, 256, tiles), (inject, inj, 4, [0])):
        args = struct.pack('<3Q4I', w, x, out, rows, 8192, 8704, 0)
        k.launch('k_gemv_q8_1w', (rows//4,), 128, args, m, regs=64,
                 ctas=[(i, 0, 0) for i in blocks])
    k.launch('k_hc_down_silu', (1,), 256, struct.pack('<QIf', lo, 256, .25), m, regs=32)
    ref = Memory.read(m, lo, 1024), Memory.read(m, inj, 16)

    m.inputs = inputs
    args = struct.pack('<5Q', down, x, lo, inject, inj)
    order = [(i*2+j, 0, 0) for i in (64, *tiles) for j in (1, 0)]
    m.write(lo-16, b'X'*16 + bytes(1024) + b'X'*16)
    m.write(inj-16, b'X'*48)
    k.launch('k_resident_hc_q8', (130,), 64, args, m, regs=regs, shmem=1024, ctas=order)
    for p, values in zip((lo, inj), ref):
        assert Memory.read(m, p-16, len(values)+32) == b'X'*16 + values + b'X'*16


if __name__ == '__main__':
    check(Path(sys.argv[1]))
