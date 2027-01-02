"""With -DGPU_SAMPLE, disassemble as in check_p20_prefill.py; pass the build dir."""
import sys

import numpy as np

import sass_emu as emu
from check_p20_prefill import load, pk


def check(kernels):
    mem = emu.Memory()
    x = np.random.default_rng(7).normal(size=(17, 64)).astype(np.float32)
    x[0] = -0.0
    x[0, 63] = 0.0
    x[1] = -0.0
    x[2] = -np.abs(x[2])
    x[3:5, 31] = 42
    x[5, 0] = np.inf
    x[6] = -np.inf

    def upload(a):
        va = mem.alloc(a.nbytes)
        mem.put(va, a)
        return va

    src = upload(x)
    ids = mem.alloc(len(x) * 4)
    kernels.launch("k_sample_bounds", (len(x),), 32, pk(("q", src), ("q", ids)), mem, regs=16)
    bits = x.view(np.uint32)
    keys = np.where(bits >> 31, ~bits, bits ^ np.uint32(0x80000000))
    np.testing.assert_array_equal(mem.get(ids, np.uint32, len(x)), ~keys.max(axis=1))

    active = np.array([16, 3, 1, 0, 2], dtype=np.uint32)
    mem.put(ids, active)
    expected = np.full_like(bits, 0xdeadbeef)
    dst = upload(expected)
    kernels.launch("k_sample_gather", (len(active),), 32,
                   pk(("q", src), ("q", ids), ("q", dst)), mem, regs=16)
    expected[active] = bits[active]
    np.testing.assert_array_equal(mem.get(dst, np.uint32, bits.size), expected.ravel())


if __name__ == "__main__":
    if sys.argv[1] == "--object":
        check(emu.Kernels.from_object(sys.argv[2], arch="SM86"))
        from pathlib import Path
        import subprocess
        from test_slot_topk import check_slot_topk
        build = Path(sys.argv[2]).parent / 'slot-topk'
        obj = build / 'kernels.o'
        subprocess.run(['make', '-s', 'BUILD=' + str(build),
                        'SASS_DEFINES=-DQ4_SLOT_TOPK', str(obj)], check=True)
        check_slot_topk(obj)
    else:
        check(load(sys.argv[1]))
