#!/usr/bin/env python3
"""Phase-3 arm64 kernel wave-1 acceptance: rmsnorm fwd+bwd against the
analytic numpy reference (same math the x86 workers encode)."""
import struct, subprocess, sys
import numpy as np

BIN = ["qemu-aarch64", "-cpu", "cortex-a72", "test_kernels-a64"]
rng = np.random.default_rng(11)
fails = 0

def call(payload):
    p = subprocess.run(BIN, input=payload, capture_output=True, timeout=30)
    assert p.returncode == 0, p.stderr[-200:]
    return p.stdout

def test_fwd(N, D, eps=1e-8):
    global fails
    x = rng.normal(0, 2, N * D).astype(np.float32)
    w = rng.normal(0, 1, D).astype(np.float32)
    out = call(struct.pack("<IIQQQ", 2, struct.unpack("<I", struct.pack("<f", eps))[0], N, D, 0)
               + x.tobytes() + w.tobytes())
    got_out = np.frombuffer(out[:N*D*4], np.float32).copy()
    got_ir  = np.frombuffer(out[N*D*4:(N*D+N)*4], np.float32).copy()
    xr = x.reshape(N, D).astype(np.float64)
    ir = 1.0 / np.sqrt((xr * xr).mean(1) + eps)
    ref_out = ((x.reshape(N, D).astype(np.float64) * ir[:, None]) * w.astype(np.float64)).astype(np.float32)
    e1 = float(np.max(np.abs(got_out.reshape(N, D) - ref_out)))
    e2 = float(np.max(np.abs(got_ir - ir.astype(np.float32))))
    ok = e1 < 2e-5 and e2 < 1e-6
    print(("PASS" if ok else "FAIL") + f" fwd {N}x{D} eps@{eps:g} err={e1:.2e}/{e2:.2e}")
    fails += 0 if ok else 1
    return ir.astype(np.float32)

def test_bwd(N, D):
    global fails
    dy = rng.normal(0, 1, N * D).astype(np.float32)
    x = rng.normal(0, 2, N * D).astype(np.float32)
    w = rng.normal(0, 1, D).astype(np.float32)
    ir = test_fwd_keep = None
    xr = x.reshape(N, D).astype(np.float64)
    irv = (1.0 / np.sqrt((xr * xr).mean(1) + 1e-8)).astype(np.float32)
    dw0 = rng.normal(0, 0.1, D).astype(np.float32)
    out = call(struct.pack("<IIQQQ", 3, 0, N, D, 0)
               + dy.tobytes() + x.tobytes() + w.tobytes() + irv.tobytes() + dw0.tobytes())
    got_dx = np.frombuffer(out[:N*D*4], np.float32).copy()
    got_dw = np.frombuffer(out[N*D*4:(N*D+D)*4], np.float32).copy()
    dy64 = dy.reshape(N, D).astype(np.float64); w64 = w.astype(np.float64); ir64 = irv.astype(np.float64)
    dot = ((dy64 * w64[None, :]) * xr).sum(1)
    c = dot * ir64**2 / D
    ref_dx = (ir64[:, None] * (dy64 * w64[None, :] - c[:, None] * xr)).astype(np.float32)
    ref_dw = (dw0.astype(np.float64) + (dy64 * xr * ir64[:, None]).sum(0)).astype(np.float32)
    e1 = float(np.max(np.abs(got_dx.reshape(N, D) - ref_dx)))
    e2 = float(np.max(np.abs(got_dw - ref_dw)))
    ok = e1 < 1e-4 and e2 < 1e-4
    print(("PASS" if ok else "FAIL") + f" bwd {N}x{D} err={e1:.2e}/{e2:.2e}")
    fails += 0 if ok else 1

for N, D in ((1, 64), (8, 64), (3, 128), (16, 512)):
    test_fwd(N, D)
for N, D in ((8, 64), (3, 128)):
    test_bwd(N, D)

def test_rope(T=4, hd=8):
    # mode 0: B=1, H=2; N field = BT tokens, D field = hd; tables T*(hd/2).
    global fails
    x = rng.normal(0, 2, T * 2 * hd).astype(np.float32)
    half = hd // 2
    # a REAL rope table is unit-norm by construction; then bwd undoes fwd exactly
    ang = rng.uniform(-3.0, 3.0, T * half)
    cos = np.cos(ang).astype(np.float32)
    sin = np.sin(ang).astype(np.float32)
    out = call(struct.pack("<IIQQQ", 0, 0, T, hd, 0) + x.tobytes() + cos.tobytes() + sin.tobytes())
    got1 = np.frombuffer(out[:T*2*hd*4], np.float32).copy()
    got2 = np.frombuffer(out[T*2*hd*4:2*T*2*hd*4], np.float32).copy()
    xr = x.reshape(T, 2, hd)
    ref = np.empty_like(xr)
    for t in range(T):
        c = cos[t*half:(t+1)*half].astype(np.float64); sn = sin[t*half:(t+1)*half].astype(np.float64)
        for h in range(2):
            lo = xr[t, h, :half].astype(np.float64); hi = xr[t, h, half:].astype(np.float64)
            ref[t, h, :half] = lo * c - hi * sn
            ref[t, h, half:] = hi * c + lo * sn
    e1 = float(np.max(np.abs(got1.reshape(T, 2, hd).astype(np.float64) - ref)))
    e2 = float(np.max(np.abs(got2.astype(np.float64) - x.astype(np.float64))))  # bwd undoes fwd
    ok = e1 < 1e-4 and e2 < 1e-4
    print(("PASS" if ok else "FAIL") + f" rope T={T} hd={hd} err={e1:.2e}/{e2:.2e}")
    fails += 0 if ok else 1

def test_swiglu(n=64):
    global fails
    g = rng.normal(0, 3, n).astype(np.float32)
    u = rng.normal(0, 1, n).astype(np.float32)
    out = call(struct.pack("<IIQQQ", 1, 0, n, 1, 0) + g.tobytes() + u.tobytes())
    got = np.frombuffer(out[:n*4], np.float32).copy()
    g64, u64 = g.astype(np.float64), u.astype(np.float64)
    ref = (g64 / (1.0 + np.exp(-g64)) * u64).astype(np.float32)
    e = float(np.max(np.abs(got - ref)))
    ok = e < 2e-5
    print(("PASS" if ok else "FAIL") + f" swiglu n={n} err={e:.2e}")
    fails += 0 if ok else 1

test_rope(4, 8)
test_rope(2, 32)
test_swiglu(64)
test_swiglu(132)
sys.exit(1 if fails else 0)
