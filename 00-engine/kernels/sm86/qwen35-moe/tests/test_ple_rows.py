"""Compare batched PLE projections, gates and both convolution inputs to scalar SASS."""
from pathlib import Path
import struct
import sys

import numpy as np

from sass_emu import Kernels, Memory


class ProjectionMemory(Memory):
    stores = None
    weights = None

    def put_array(self, array):
        addr = self.alloc(array.nbytes)
        self.put(addr, array)
        return addr

    def read(self, va, n):
        if self.start <= va < self.weights[0]:
            assert va+n <= self.stop
        if self.weights and self.weights[0] <= va < self.weights[1]:
            self.weight_bytes += n
        return super().read(va, n)

    def write(self, va, data):
        if self.stores is not None:
            self.stores.append((va, len(data)))
        super().write(va, data)


def project(k, x, w, groups):
    n = len(x)
    tiles = (n+3)//4
    assert x.shape == (n, 2048) and w.shape == (4*len(groups), 2048)
    m = ProjectionMemory()
    m.top = (1 << 32) - 4096
    source = m.put_array(x)
    m.start, m.stop = source, source+x.nbytes
    src = [source + i*8192 for i in range(n)]
    key = m.alloc(4096*8192)
    val = m.alloc(4096*2048)
    m.weights = key, val+4096*2048
    targets = []
    for j, g in enumerate(groups):
        which, block = divmod(g, 2048)
        p = (key, val)[which]
        m.put(p + 4096*4*block, w[4*j:4*j+4])
        targets.extend((which, 4*block+i) for i in range(4))

    def run(fused):
        dst = [m.alloc(n*4*dim) for dim in (8192, 2048)]
        stores = [(dst[p]+4*(t*(8192, 2048)[p]+r), 4)
                  for t in range(n) for p, r in targets]
        m.stores = []
        m.weight_bytes = 0
        if fused:
            args = struct.pack('<5QI', key, val, *dst, source, n)
            ctas = [(g, t, 0) for g in groups for t in reversed(range(tiles))]
            k.launch('k_q4_ple_bf16', (2560, tiles), 128, args, m,
                     regs=34, shmem=1024, ctas=ctas)
        else:
            for t, va in enumerate(src):
                for p, d in enumerate((8192, 2048)):
                    args = struct.pack('<10Q', (key, val)[p], va, dst[p]+t*d*4, 0,
                                       2048, 4096, d, 1, 1, 0)
                    ctas = [(r, 0, 0) for q, r in targets if q == p]
                    k.launch('k_gemv_bf16', (d, 1, 1), 32, args, m,
                             regs=64, shmem=1024, ctas=ctas)
        assert sorted(m.stores) == sorted(stores)
        m.stores = None
        assert m.weight_bytes == len(targets)*4096*(tiles if fused else n)
        return np.array([m.get(a, '<f4', 1)[0] for a, _ in stores]).reshape(n, -1)

    solo, packed = run(False), run(True)
    np.testing.assert_array_equal(packed.view('<u4'), solo.view('<u4'))
    ref = x.astype('f8') @ (w.astype('<u4') << 16).view('<f4').T
    np.testing.assert_allclose(packed, ref, atol=1.e-5, rtol=2.e-5)
    return packed


def project_test(k, n, rng):
    x = rng.standard_normal((n, 2048)).astype('<f4')
    x[-1] = 0
    groups = [0, 2047, 2048, 2559]
    w = rng.normal(0, .02, size=(16, 2048)).astype('<f4')
    out = project(k, x, (w.view('<u4') >> 16).astype('<u2'), groups)
    assert not out[-1].any()
    print(n, 'rows: BF16 key and value match; edge tiles covered', flush=True)


class Meter(Memory):
    def reset(self):
        self.loaded = self.stored = 0

    def read(self, va, n):
        self.loaded += n
        return super().read(va, n)

    def write(self, va, data):
        self.stored += len(data)
        super().write(va, data)


def gate(k, key, state, value, weights, eps=1e-6):
    n, d = value.shape
    assert d == 2048 and key.shape == state.shape == (n, 4*d)
    assert all(w.size == 4*d for w in weights)
    size = n*4*d*4
    m = Meter()
    m.reset()
    m.top = (1 << 32) - 4096

    def put(x):
        assert x.dtype == np.float32
        p = m.alloc(x.nbytes)
        m.put(p, x)
        return p

    a, b, v, wk, wq, wc = map(put, (key, state, value, *weights))
    x, y, g, t = [m.alloc(size) for _ in range(4)]
    scale = np.float32(1) / np.sqrt(np.float32(d))

    def run(op, params, order=None):
        k.launch(op, (4, n), 256, params, m, regs=50 if op == "k_q4_ple_gate" else 48,
                 shmem=1024, ctas=order)

    def norm(src, w, dst):
        run("k_hc_norm4", struct.pack("<3QIff", src, w, dst, d, eps, 1/d))

    m.reset()
    norm(a, wk, x)
    norm(b, wq, y)
    run("k_ple_gate_bcast", struct.pack("<4QIf", x, y, v, g, d, scale))
    norm(g, wc, t)
    before = m.loaded + m.stored
    ref = [m.read(p, size) for p in (g, t)]
    guard = b"\x61"*256
    for p in (g, t):
        m.write(p-256, guard + b"\xf3"*size + guard)
    m.reset()
    order = [(i, j, 0) for j in reversed(range(n)) for i in (3, 0, 2, 1)]
    args = struct.pack("<8Qff", a, b, v, wk, wq, wc, g, t, eps, scale)
    run("k_q4_ple_gate", args, order)
    after = m.loaded + m.stored
    assert m.stored == 2*size
    assert before-after == 5*size, (before, after)
    for p, data in zip((g, t), ref):
        assert m.read(p-256, size+512) == guard + data + guard
    print(f"PLE gate: {n} live, {2*size//4} exact values; global bytes {before} -> {after}")
    return tuple(np.frombuffer(x, "<f4").reshape(n, 4*d) for x in ref)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    code = Kernels.from_object(path)
    rng = np.random.default_rng(2512)
    w = [rng.normal(0.5, 0.5, 8192).astype("<f4") for _ in range(3)]
    for n in (2, 5, 15):
        project_test(code, n, rng)
        key, state = rng.normal(size=(2, n, 8192)).astype("<f4")
        v = rng.uniform(-1, 1, (n, 2048)).astype("<f4")
        state[0] = 0
        key[1] *= 1e-14
        v[-1] = 0
        g, norm = gate(code, key, state, v, w)
        assert not norm[-1].any() and np.isfinite(norm).all()
        assert np.array_equal(g[0], np.tile(v[0]*0.5, 4))
    from test_resident_decode import build_and_check
    build_and_check(path.parent / "resident")
