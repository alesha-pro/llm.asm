#!/usr/bin/env python3
"""Phase-3 arm64 sgemm v1 acceptance: random jobs through the qemu-user
binary, numpy as the reference (tolerance parity — the x86 trainer's own
standard against PyTorch)."""
import struct, subprocess, sys
import numpy as np

BIN = ["qemu-aarch64", "-cpu", "cortex-a72", "test_sgemm-a64"]
M64 = (1 << 64) - 1

def run(mode, flags, M, N, K, A, B, C):
    hdr = struct.pack("<IIQQQ", mode, flags, M, N, K)
    payload = hdr + A.astype(np.float32).tobytes() + B.astype(np.float32).tobytes()
    if mode == 0:
        payload += C.astype(np.float32).tobytes()
    print(f"  [{mode}/{flags} {M}x{N}x{K} {len(payload)}B]", flush=True)
    p = subprocess.run(BIN, input=payload, capture_output=True, timeout=30)
    assert p.returncode == 0, p.stderr[-200:]
    return np.frombuffer(p.stdout, dtype=np.float32)

rng = np.random.default_rng(7)
fails = 0

def job(name, mode, flags, M, N, K):
    global fails
    # transpose mode: the payload is the rows x cols matrix itself (K unused)
    A = rng.normal(0, 2, size=(M * N if mode == 1 else M * K)).astype(np.float32)
    B = rng.normal(0, 2, size=K * N).astype(np.float32)
    C = rng.normal(0, 1, size=M * N).astype(np.float32)
    out = run(mode, flags, M, N, K, A, B, C).copy()
    if mode == 1:
        ref = np.frombuffer(A.reshape(M, N).T.astype(np.float32).tobytes(), np.float32)
        ok = np.array_equal(out[:M * N], ref)   # exact: pure data movement
    else:
        Af = A.reshape(M, K) if not (flags & 2) else A.reshape(K, M).T
        ref = (C if (flags & 1) else np.zeros(M * N, np.float32)).reshape(M, N).astype(np.float64)
        ref = ref + Af.astype(np.float64) @ B.reshape(K, N).astype(np.float64)
        err = np.max(np.abs(out.reshape(M, N).astype(np.float64) - ref))
        ok = err < 2e-4
        name += f" err={err:.2e}"
    print(("PASS " if ok else "FAIL ") + name)
    fails += 0 if ok else 1

job("NN full 4x8x2",       0, 0,  4,  8,  2)
job("NN beta1 4x8x3",      0, 1,  4,  8,  3)
job("NN edges 6x9x5 b1",   0, 1,  6,  9,  5)
job("NN 1x1x3",            0, 0,  1,  1,  3)
job("NN 8x16x16",          0, 1,  8, 16, 16)
job("TN 4x8x2",            0, 2,  4,  8,  2)
job("TN edges 6x9x4 b1",   0, 3,  6,  9,  4)
job("transpose 5x7",       1, 0,  5,  7,  0)
sys.exit(1 if fails else 0)
