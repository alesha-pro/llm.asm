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
sys.exit(1 if fails else 0)
