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

def test_mha(T=4, hd=8, H=2):
    # mode 4: B=1, H=2, hd=8 (harness-fixed); N=T; in Q,K,V; out = probs then
    # out — reference: causal rows 0..i of P, and P@V per head.
    global fails
    Q = rng.normal(0, 1, T * H * hd).astype(np.float32)
    K = rng.normal(0, 1, T * H * hd).astype(np.float32)
    V = rng.normal(0, 1, T * H * hd).astype(np.float32)
    scale = 0.3536
    hdr = struct.pack("<IIQQQ", 4, struct.unpack("<I", struct.pack("<f", scale))[0], T, H * hd, 0)
    out = call(hdr + Q.tobytes() + K.tobytes() + V.tobytes())
    nbytes = T * H * hd * 4
    got_out = np.frombuffer(out[:nbytes], np.float32).copy()
    got_p = np.frombuffer(out[nbytes:nbytes + 2 * T * T * 4], np.float32).copy()
    sc = np.float64(scale)
    ref_out = np.zeros((T, H, hd), np.float64)
    ref_p = np.zeros((H, T, T), np.float64)
    for h in range(H):
        qr = Q.reshape(T, H, hd)[:, h, :].astype(np.float64)
        kr = K.reshape(T, H, hd)[:, h, :].astype(np.float64)
        vr = V.reshape(T, H, hd)[:, h, :].astype(np.float64)
        s_m = qr @ kr.T * sc
        for i in range(T):
            row = s_m[i, :i + 1]
            e = np.exp(row - row.max())
            p = e / e.sum()
            ref_p[h, i, :i + 1] = p
            ref_out[i, h, :] = p @ vr[:i + 1]
    # compare causal triangle of probs and full out
    e1 = 0.0
    for h in range(H):
        for i in range(T):
            gp = got_p.reshape(H, T, T)[h, i, :i + 1]
            e1 = max(e1, float(np.max(np.abs(gp - ref_p[h, i, :i + 1]))))
    e2 = float(np.max(np.abs(got_out.reshape(T, H, hd).astype(np.float64) - ref_out)))
    ok = e1 < 2e-5 and e2 < 1e-4
    print(("PASS" if ok else "FAIL") + f" mha T={T} err={e1:.2e}/{e2:.2e}")
    fails += 0 if ok else 1

def test_adamw(n=64):
    # mode 5: one fused step; reference is the plain decoupled formula.
    global fails
    p = rng.normal(0, 1, n).astype(np.float32)
    g = rng.normal(0, 1, n).astype(np.float32)
    m = rng.normal(0, 0.1, n).astype(np.float32)
    v = (np.abs(rng.normal(0, 0.1, n)) + 1e-6).astype(np.float32)
    lr, wd = 0.001, 0.01
    bc1, bc2 = 1.0 / (1 - 0.9), 1.0 / (1 - 0.999)     # t=1 bias corrections
    hdr = struct.pack("<II", 5, struct.unpack("<I", struct.pack("<f", lr))[0])
    hdr += struct.pack("<Q", n) + struct.pack("<f", wd) + b"\0" * 4 + struct.pack("<ff", bc1, bc2)
    out = call(hdr + p.tobytes() + g.tobytes() + m.tobytes() + v.tobytes())
    got_p = np.frombuffer(out[:n * 4], np.float32).copy()
    got_m = np.frombuffer(out[n * 4:2 * n * 4], np.float32).copy()
    got_v = np.frombuffer(out[2 * n * 4:3 * n * 4], np.float32).copy()
    p64, g64, m64, v64 = (a.astype(np.float64) for a in (p, g, m, v))
    m1 = 0.9 * m64 + 0.1 * g64
    v1 = 0.999 * v64 + 0.001 * g64 * g64
    p1 = p64 * (1 - lr * wd) - (lr * bc1) * m1 / (np.sqrt(v1 * bc2) + 1e-8)
    e = max(float(np.max(np.abs(got_m - m1.astype(np.float32)))),
            float(np.max(np.abs(got_v - v1.astype(np.float32)))),
            float(np.max(np.abs(got_p - p1.astype(np.float32)))))
    ok = e < 5e-6
    print(("PASS" if ok else "FAIL") + f" adamw n={n} err={e:.2e}")
    fails += 0 if ok else 1

def test_vscale(n=64):
    global fails
    x = rng.normal(0, 1, n).astype(np.float32)
    scale = -0.75
    hdr = struct.pack("<IIQQQ", 6, struct.unpack("<I", struct.pack("<f", scale))[0], n, 1, 0)
    out = call(hdr + x.tobytes())
    got = np.frombuffer(out[:n * 4], np.float32).copy()
    ref = (x.astype(np.float64) * scale).astype(np.float32)
    e = float(np.max(np.abs(got - ref)))
    ok = e == 0.0                       # exact scalar mul, no reduction order
    print(("PASS" if ok else "FAIL") + f" vscale n={n} err={e:.2e}")
    fails += 0 if ok else 1

test_mha(4, 8, 2)
test_mha(9, 8, 2)                       # T=9 -> two bh tiles x 9 rows
test_adamw(64)
test_adamw(130)
test_vscale(64)
sys.exit(1 if fails else 0)
