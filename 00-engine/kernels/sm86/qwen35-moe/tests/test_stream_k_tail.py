"""Run with python3 -B tests/test_stream_k_tail.py build/kernels.o (SM86)."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/sass-toolchain"))
import sm86_emu as emu


class DirtyCTA(emu.Cta):
    """Shared memory isn't zero-filled on CTA entry."""

    def __init__(self, *args):
        super().__init__(*args)
        self.smem[:] = b"\xff" * len(self.smem)  # NaN as FP32


def check(kernels, bits, ctas):
    # One tile, four 64-deep steps. With four CTAs each starts on a
    # single-step tail, so neither half of a previous pair was written.
    m, k, batch, padded = 64, 256, 16, 128
    mem = emu.Memory()
    stride = {4: 144, 5: 176}[bits]
    w = np.zeros((m, stride), np.uint8)
    w[:, :4] = [0, 60, 0, 60]  # FP16 d = dmin = 1
    w[:, 4:12] = 1
    w[:, 12:16] = 0x11  # scales and minima all 1, quantized values all 0
    weights = mem.put(w)
    x = mem.put(np.ones(padded * k, np.int8))
    xs = mem.put(np.tile(np.array([1, 1, 32, 32], np.float32), k // 64 * padded))
    fx = mem.zeros(max(ctas, 1) * padded * m * 4)
    y = mem.zeros(batch * m * 4)
    state = np.zeros(16, np.uint32)
    state[4], state[6] = batch, padded
    st = mem.put(state)
    p = (emu.Params().q(0x160, y).q(0x168, weights).q(0x170, x).q(0x178, 0).q(0x180, st)
         .d(0x188, m).d(0x18c, k).d(0x190, stride).d(0x194, 0).q(0x198, xs)
         .d(0x1a0, ctas).d(0x1a4, 1).q(0x1a8, fx))
    kernels.launch(f"k_gemm_kq{bits}g_imma_64x128", (ctas or 1,), 256, p.bytes(), mem,
                   shmem=0x7c00, regs=128)
    if ctas:
        q = (emu.Params().q(0x160, y).q(0x168, fx).q(0x170, st).d(0x178, m)
             .d(0x17c, k // 64).d(0x180, 1).d(0x184, ctas))
        kernels.launch("k_kq_fixup", (ctas,), 256, q.bytes(), mem, shmem=0x400)
    # All weights are -1 and activations are +1.
    actual = np.frombuffer(mem.read(y, batch * m * 4), np.float32)
    np.testing.assert_array_equal(actual, -k, err_msg=f"Q{bits}_K, {ctas} stream-K CTAs")


def _pack_6bit_scales(sc, mn):
    out = np.zeros(12, np.uint8)
    for j in range(4):
        out[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6)
        out[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6)
        out[j + 8] = (sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4)
    return out


def make_gguf_weights(bits, m, k, rng):
    """Build random GGUF Q4_K (144 B), Q5_K (176 B), or Q6_K (210 B) blocks + FP64 ref."""
    assert k == 256
    if bits == 4:
        w = np.zeros((m, 144), np.uint8)
        ref = np.zeros((m, k), np.float64)
        for r in range(m):
            d_f16 = np.float16(rng.uniform(0.01, 0.05))
            dm_f16 = np.float16(rng.uniform(0.005, 0.03))
            sc = rng.integers(1, 32, size=8, dtype=np.uint8)
            mn = rng.integers(0, 32, size=8, dtype=np.uint8)
            ql = rng.integers(0, 16, size=(4, 32), dtype=np.uint8)
            qh = rng.integers(0, 16, size=(4, 32), dtype=np.uint8)
            w[r, 0:2] = np.frombuffer(d_f16.tobytes(), np.uint8)
            w[r, 2:4] = np.frombuffer(dm_f16.tobytes(), np.uint8)
            w[r, 4:16] = _pack_6bit_scales(sc, mn)
            w[r, 16:144] = (ql | (qh << 4)).reshape(128)
            d, dm = float(d_f16), float(dm_f16)
            for g in range(4):
                ref[r, g * 64 : g * 64 + 32] = d * float(sc[2 * g]) * ql[g] - dm * float(mn[2 * g])
                ref[r, g * 64 + 32 : g * 64 + 64] = d * float(sc[2 * g + 1]) * qh[g] - dm * float(mn[2 * g + 1])
        return w, ref
    if bits == 5:
        w = np.zeros((m, 176), np.uint8)
        ref = np.zeros((m, k), np.float64)
        for r in range(m):
            d_f16 = np.float16(rng.uniform(0.01, 0.05))
            dm_f16 = np.float16(rng.uniform(0.005, 0.03))
            sc = rng.integers(1, 32, size=8, dtype=np.uint8)
            mn = rng.integers(0, 32, size=8, dtype=np.uint8)
            q_lo = rng.integers(0, 32, size=(4, 32), dtype=np.uint8)
            q_hi = rng.integers(0, 32, size=(4, 32), dtype=np.uint8)
            qh = np.zeros(32, np.uint8)
            for g in range(4):
                qh |= ((q_lo[g] >> 4) & 1) << (2 * g)
                qh |= ((q_hi[g] >> 4) & 1) << (2 * g + 1)
            w[r, 0:2] = np.frombuffer(d_f16.tobytes(), np.uint8)
            w[r, 2:4] = np.frombuffer(dm_f16.tobytes(), np.uint8)
            w[r, 4:16] = _pack_6bit_scales(sc, mn)
            w[r, 16:48] = qh
            w[r, 48:176] = ((q_lo & 15) | ((q_hi & 15) << 4)).reshape(128)
            d, dm = float(d_f16), float(dm_f16)
            for g in range(4):
                ref[r, g * 64 : g * 64 + 32] = d * float(sc[2 * g]) * q_lo[g] - dm * float(mn[2 * g])
                ref[r, g * 64 + 32 : g * 64 + 64] = d * float(sc[2 * g + 1]) * q_hi[g] - dm * float(mn[2 * g + 1])
        return w, ref
    # Q6_K (210 B: 128 B ql, 64 B qh, 16 B int8 scales, 2 B fp16 d)
    w = np.zeros((m, 210), np.uint8)
    ref = np.zeros((m, k), np.float64)
    for r in range(m):
        d_f16 = np.float16(rng.uniform(0.005, 0.03))
        scales = rng.integers(-32, 32, size=16, dtype=np.int8)
        qv = rng.integers(0, 64, size=256, dtype=np.uint8)
        ql = np.zeros(128, np.uint8)
        qh = np.zeros(64, np.uint8)
        for h in range(2):
            q1 = qv[h * 128 : h * 128 + 32]
            q2 = qv[h * 128 + 32 : h * 128 + 64]
            q3 = qv[h * 128 + 64 : h * 128 + 96]
            q4 = qv[h * 128 + 96 : h * 128 + 128]
            ql[h * 64 : h * 64 + 32] = (q1 & 15) | ((q3 & 15) << 4)
            ql[h * 64 + 32 : h * 64 + 64] = (q2 & 15) | ((q4 & 15) << 4)
            qh[h * 32 : h * 32 + 32] = ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6)
        w[r, 0:128] = ql
        w[r, 128:192] = qh
        w[r, 192:208] = scales.view(np.uint8)
        w[r, 208:210] = np.frombuffer(d_f16.tobytes(), np.uint8)
        d = float(d_f16)
        for sb in range(16):
            ref[r, sb * 16 : sb * 16 + 16] = d * float(scales[sb]) * (qv[sb * 16 : sb * 16 + 16].astype(np.float64) - 32.0)
    return w, ref


def check_random_gguf(kernels, bits, ctas, seed):
    m, k, batch, padded = 64, 256, 16, 128
    rng = np.random.default_rng(seed)
    w, w_ref = make_gguf_weights(bits, m, k, rng)
    xq = np.zeros((padded, k), np.int8)
    xq[:batch] = rng.integers(-64, 65, size=(batch, k), dtype=np.int8)
    sc = np.zeros((padded, k // 32), np.float32)
    sc[:batch] = rng.uniform(0.005, 0.02, size=(batch, k // 32)).astype(np.float32)
    sums = (sc * xq.reshape(padded, k // 32, 32).astype(np.int32).sum(axis=2)).astype(np.float32)
    xs = np.zeros((k // 64, padded, 4), np.float32)
    for s in range(k // 64):
        xs[s, :, 0], xs[s, :, 1] = sc[:, 2 * s], sc[:, 2 * s + 1]
        xs[s, :, 2], xs[s, :, 3] = sums[:, 2 * s], sums[:, 2 * s + 1]
    x_ref = (xq[:batch].reshape(batch, k // 32, 32).astype(np.float64)
             * sc[:batch, :, None].astype(np.float64)).reshape(batch, k)

    mem = emu.Memory()
    weights = mem.put(w)
    x_va, xs_va = mem.put(xq), mem.put(xs)
    fx = mem.zeros(max(ctas, 1) * padded * m * 4)
    y = mem.zeros(batch * m * 4)
    state = np.zeros(16, np.uint32)
    state[4], state[6] = batch, padded
    st = mem.put(state)
    p = (emu.Params().q(0x160, y).q(0x168, weights).q(0x170, x_va).q(0x178, 0).q(0x180, st)
         .d(0x188, m).d(0x18c, k).d(0x190, w.shape[1]).d(0x194, 0).q(0x198, xs_va)
         .d(0x1a0, ctas).d(0x1a4, 1).q(0x1a8, fx))
    kernels.launch(f"k_gemm_kq{bits}g_imma_64x128", (ctas or 1,), 256, p.bytes(), mem,
                   shmem=0x7c00, regs=128)
    if ctas:
        q = (emu.Params().q(0x160, y).q(0x168, fx).q(0x170, st).d(0x178, m)
             .d(0x17c, k // 64).d(0x180, 1).d(0x184, ctas))
        kernels.launch("k_kq_fixup", (ctas,), 256, q.bytes(), mem, shmem=0x400)

    got = np.frombuffer(mem.read(y, batch * m * 4), np.float32).reshape(batch, m).astype(np.float64)
    ref = x_ref @ w_ref.T
    rel = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12))
    cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
    assert cos > 0.99999 and rel < 1e-3, f"kq{bits}g (ctas={ctas}): cos={cos:.7f} rel={rel:.3e}"


if __name__ == "__main__":
    emu.MEM_READ_WINDOW = 20
    kernels = emu.Kernels.from_object(sys.argv[1], emu.DENSE_MACRO_FILES, collect=True)
    with patch.object(emu, "Cta", DirtyCTA):
        for bits in (4, 5):
            for ctas in (0, 2, 4):
                check(kernels, bits, ctas)
        for bits in (4, 5, 6):
            for ctas in (0, 3):
                check_random_gguf(kernels, bits, ctas, seed=2600 + bits * 10 + ctas)
    assert not kernels.hazards, f"SM86 emulator hazards: {list(kernels.hazards.values())[:5]}"
    print("Q4_K, Q5_K and Q6_K GGUF: dirty-SMEM tails + random whole-tile & stream-K fixup passed (0 hazards)")
