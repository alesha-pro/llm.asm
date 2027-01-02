#!/usr/bin/env python3
"""Numerical differential + scoreboard hazard tests for SM86 K-quant IMMA GEMMs and 4-pass k_kq_fixup.

Usage:
    python3 -B test_kq_imma_emu.py build/kernels_sm86.o [../qwen35-moe/build/kernels.o]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLCHAIN = HERE.parents[2] / "tools/sass-toolchain"
sys.path.insert(0, str(TOOLCHAIN))
import sm86_emu as emu  # noqa: E402
from codec import instructions  # noqa: E402
from hazards import audit as sass_audit  # noqa: E402
from images import read_image  # noqa: E402


def bpad(B: int) -> int:
    return (B + 127) // 128 * 128 if B > 64 else (64 if B > 32 else (B + 15) // 16 * 16)


def check_sass_clean(obj: Path, kernel_names: list[str]) -> None:
    img = read_image(obj)
    found = set()
    for i, (start, name) in enumerate(img.entries):
        if name not in kernel_names:
            continue
        found.add(name)
        stop = img.entries[i + 1][0] if i + 1 < len(img.entries) else len(img.data)
        ops = list(instructions(img.data[start:stop], start, arch="SM86"))
        op_by_pc = {op.pc: op for op in ops}
        findings = sass_audit(ops, all_entries=img.raw)
        bad_err = [f for f in findings if f.severity == "error" or f.code == "scoreboard-early-wait"]
        assert not bad_err, f"{name} in {obj.name} SASS errors/early-wait: {bad_err[:5]}"
        # Ensure zero untracked-result warnings on variable-latency XU ops (MUFU/SHFL/LDG/LDS/LDSM);
        # existing I2FP/F2FP ops in DIV_U32/Q6K rely on fixed-latency stall=6 verified by sm86_emu.
        bad_xu = [
            f for f in findings
            if f.code == "untracked-result"
            and not op_by_pc[f.pc].text("SM86").startswith(("I2FP.", "F2FP."))
        ]
        assert not bad_xu, f"{name} in {obj.name} untracked non-I2FP/F2FP XU warnings: {bad_xu[:5]}"
        print(f"[PASS] {name} SASS audit: {len(ops)} slots, 0 errors, 0 early-waits, 0 untracked MUFU/mem XU")
    missing = set(kernel_names) - found
    assert not missing, f"missing expected kernels in {obj}: {sorted(missing)}"


def make_q4k_device_weights(M: int, K: int, rng: np.random.Generator):
    """Build device-packed Q4_K weight matrix [M, K] (stride = nb * 176) and FP64 reference."""
    assert K % 256 == 0
    nb = K // 256
    stride = nb * 176
    W_bytes = np.zeros((M, stride), dtype=np.uint8)
    W_ref = np.zeros((M, K), dtype=np.float64)

    for m in range(M):
        nibble_plane = np.zeros(nb * 128, dtype=np.uint8)
        group_plane = bytearray(nb * 32)
        for b in range(nb):
            d_f16 = np.float16(rng.uniform(0.01, 0.05))
            dmin_f16 = np.float16(rng.uniform(0.005, 0.03))
            d = float(d_f16)
            dmin = float(dmin_f16)
            sc = rng.integers(1, 32, size=8, dtype=np.uint8)
            mn = rng.integers(0, 32, size=8, dtype=np.uint8)
            q_lo = rng.integers(0, 16, size=(4, 32), dtype=np.uint8)
            q_hi = rng.integers(0, 16, size=(4, 32), dtype=np.uint8)
            qs = (q_lo | (q_hi << 4)).reshape(128)
            nibble_plane[b * 128 : (b + 1) * 128] = qs
            for g in range(4):
                off = b * 32 + g * 8
                group_plane[off : off + 2] = d_f16.tobytes()
                group_plane[off + 2 : off + 4] = dmin_f16.tobytes()
                group_plane[off + 4] = int(sc[2 * g])
                group_plane[off + 5] = int(sc[2 * g + 1])
                group_plane[off + 6] = int(mn[2 * g])
                group_plane[off + 7] = int(mn[2 * g + 1])
                base = b * 256 + g * 64
                W_ref[m, base : base + 32] = d * float(sc[2 * g]) * q_lo[g] - dmin * float(mn[2 * g])
                W_ref[m, base + 32 : base + 64] = d * float(sc[2 * g + 1]) * q_hi[g] - dmin * float(mn[2 * g + 1])
        W_bytes[m, : nb * 128] = nibble_plane
        W_bytes[m, nb * 128 : nb * 160] = np.frombuffer(group_plane, dtype=np.uint8)
    return W_bytes, W_ref


def make_q6k_device_weights(M: int, K: int, rng: np.random.Generator):
    """Build device-packed Q6_K weight matrix [M, K] (stride = nb * 224) and FP64 reference."""
    assert K % 256 == 0
    nb = K // 256
    stride = nb * 224
    W_bytes = np.zeros((M, stride), dtype=np.uint8)
    W_ref = np.zeros((M, K), dtype=np.float64)

    for m in range(M):
        q_plane = np.zeros(nb * 192, dtype=np.uint8)
        sc_plane = np.zeros(nb * 16, dtype=np.int8)
        d_plane = np.zeros(nb, dtype=np.float16)
        for b in range(nb):
            d_f16 = np.float16(rng.uniform(0.005, 0.03))
            d_plane[b] = d_f16
            d = float(d_f16)
            scales = rng.integers(-32, 32, size=16, dtype=np.int8)
            sc_plane[b * 16 : (b + 1) * 16] = scales
            q_vals = rng.integers(0, 64, size=256, dtype=np.uint8)

            ql = np.zeros(128, dtype=np.uint8)
            qh = np.zeros(64, dtype=np.uint8)
            for half in range(2):
                for l in range(32):
                    q1 = int(q_vals[half * 128 + l])
                    q2 = int(q_vals[half * 128 + 32 + l])
                    q3 = int(q_vals[half * 128 + 64 + l])
                    q4 = int(q_vals[half * 128 + 96 + l])
                    ql[half * 64 + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
                    ql[half * 64 + 32 + l] = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
                    qh[half * 32 + l] = (
                        ((q1 >> 4) & 3)
                        | (((q2 >> 4) & 3) << 2)
                        | (((q3 >> 4) & 3) << 4)
                        | (((q4 >> 4) & 3) << 6)
                    )
            q_plane[b * 192 : b * 192 + 128] = ql
            q_plane[b * 192 + 128 : (b + 1) * 192] = qh

            for sb in range(16):
                lo = sb * 16
                W_ref[m, b * 256 + lo : b * 256 + lo + 16] = (
                    d * float(scales[sb]) * (q_vals[lo : lo + 16].astype(np.float64) - 32.0)
                )
        W_bytes[m, : nb * 192] = q_plane
        W_bytes[m, nb * 192 : nb * 208] = sc_plane.view(np.uint8)
        W_bytes[m, nb * 208 : nb * 208 + nb * 2] = d_plane.view(np.uint8)
    return W_bytes, W_ref


def make_q8_activations(B: int, K: int, rng: np.random.Generator):
    """Build Q8_0 activation int8 + step-major XS [K//64, T, 4] and FP64 dequantized X [B, K]."""
    T = ((B + 127) // 128) * 128
    Xq = np.zeros((T, K), dtype=np.int8)
    Xq[:B] = rng.integers(-64, 65, size=(B, K), dtype=np.int8)
    nb32 = K // 32
    sc = np.zeros((T, nb32), dtype=np.float32)
    sc[:B] = rng.uniform(0.005, 0.02, size=(B, nb32)).astype(np.float32)
    sums = (sc * Xq.reshape(T, nb32, 32).astype(np.int32).sum(axis=2)).astype(np.float32)
    XS = np.zeros((K // 64, T, 4), dtype=np.float32)
    for s in range(K // 64):
        XS[s, :, 0] = sc[:, 2 * s]
        XS[s, :, 1] = sc[:, 2 * s + 1]
        XS[s, :, 2] = sums[:, 2 * s]
        XS[s, :, 3] = sums[:, 2 * s + 1]
    X_ref = (Xq[:B].reshape(B, nb32, 32).astype(np.float64) * sc[:B, :, None].astype(np.float64)).reshape(B, K)
    return Xq, XS, X_ref


def run_gemm_case(kernels, wt: str, M: int, K: int, B: int, n_ctas: int,
                  add_res: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    if wt == "q4k":
        W_bytes, W_ref = make_q4k_device_weights(M, K, rng)
        kname = "k_gemm_kq4_imma_64x128"
    else:
        W_bytes, W_ref = make_q6k_device_weights(M, K, rng)
        kname = "k_gemm_kq6_imma_64x128"
    Xq, XS, X_ref = make_q8_activations(B, K, rng)
    init_Y = rng.normal(0.0, 0.5, size=(B, M)).astype(np.float32) if add_res else np.zeros((B, M), dtype=np.float32)

    mem = emu.Memory()
    W_va = mem.put(W_bytes)
    Xq_va = mem.put(Xq)
    XS_va = mem.put(XS)
    FX_va = mem.zeros(max(n_ctas, 1) * 128 * 64 * 4)
    Y_va = mem.put(init_Y)
    st = np.zeros(16, dtype=np.uint32)
    st[4], st[6] = B, bpad(B)
    ST_va = mem.put(st)

    stride = W_bytes.shape[1]
    p = (
        emu.Params()
        .q(0x160, Y_va)
        .q(0x168, W_va)
        .q(0x170, Xq_va)
        .q(0x178, 0)
        .q(0x180, ST_va)
        .d(0x188, M)
        .d(0x18C, K)
        .d(0x190, stride)
        .d(0x194, add_res)
        .q(0x198, XS_va)
        .d(0x1A0, n_ctas)
        .d(0x1A4, M // 64)
        .q(0x1A8, FX_va)
    )
    grid = (n_ctas, 1, 1) if n_ctas else ((B + 127) // 128, M // 64, 1)
    kernels.launch(kname, grid, 256, p.bytes(), mem, shmem=0x7C00)
    if n_ctas:
        q = (
            emu.Params()
            .q(0x160, Y_va)
            .q(0x168, FX_va)
            .q(0x170, ST_va)
            .d(0x178, M)
            .d(0x17C, K // 64)
            .d(0x180, M // 64)
            .d(0x184, n_ctas)
        )
        kernels.launch("k_kq_fixup", (n_ctas, 1, 1), 256, q.bytes(), mem, shmem=0x400)

    got = np.frombuffer(mem.read(Y_va, B * M * 4), dtype=np.float32).reshape(B, M).astype(np.float64)
    ref = X_ref @ W_ref.T + (init_Y.astype(np.float64) if add_res else 0.0)
    rel = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12))
    cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
    assert cos > 0.99999 and rel < 1e-3, (
        f"{kname} mismatch (M={M}, K={K}, B={B}, n_ctas={n_ctas}, add_res={add_res}): "
        f"cos={cos:.7f} rel={rel:.3e}"
    )
    print(f"[PASS] {kname} (M={M}, K={K}, B={B}, sk={n_ctas}, res={add_res}): cos={cos:.7f} rel={rel:.3e}")


def main():
    dense_obj = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "build/kernels_sm86.o"
    check_sass_clean(dense_obj, ["k_gemm_kq4_imma_64x128", "k_gemm_kq6_imma_64x128", "k_kq_fixup"])
    if len(sys.argv) > 2:
        check_sass_clean(
            Path(sys.argv[2]),
            ["k_gemm_kq4g_imma_64x128", "k_gemm_kq5g_imma_64x128", "k_gemm_kq6g_imma_64x128"],
        )

    emu.MEM_READ_WINDOW = 20
    kernels = emu.Kernels.from_object(str(dense_obj), emu.DENSE_MACRO_FILES, collect=True)
    # Whole-tile (sk=0) and Stream-K + 4-pass fixup (sk=3, add_res=1) on ragged B=19;
    # larger multi-tile sk=5 shapes are covered by audit_emu.py right after in test-emu-audit.
    run_gemm_case(kernels, "q4k", M=64, K=512, B=19, n_ctas=0, add_res=0, seed=2601)
    run_gemm_case(kernels, "q4k", M=64, K=512, B=19, n_ctas=3, add_res=1, seed=2601)
    run_gemm_case(kernels, "q6k", M=64, K=512, B=19, n_ctas=3, add_res=1, seed=2602)

    assert not kernels.hazards, f"SM86 emulator detected {len(kernels.hazards)} hazard(s): {list(kernels.hazards.values())[:5]}"
    print("[PASS] sm86_emu scoreboard/latency audit: 0 hazards across all K-quant IMMA & 4-pass fixup runs")


if __name__ == "__main__":
    main()
