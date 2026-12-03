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

def test_mhab(T=2, hd=8, H=2):
    # mode 8: fwd runs inside the harness (P, out scratch), then bwd against
    # the injected d_out. Reference: chain-rule recompute in numpy.
    global fails
    Q = rng.normal(0, 1, T * H * hd).astype(np.float32)
    K = rng.normal(0, 1, T * H * hd).astype(np.float32)
    V = rng.normal(0, 1, T * H * hd).astype(np.float32)
    DO = rng.normal(0, 1, T * H * hd).astype(np.float32)
    scale = 0.35
    hdr = struct.pack("<IIQQQ", 8, struct.unpack("<I", struct.pack("<f", scale))[0], T, H * hd, 0)
    out = call(hdr + Q.tobytes() + K.tobytes() + V.tobytes() + DO.tobytes())
    n = T * H * hd * 4
    dq = np.frombuffer(out[0*n:1*n], np.float32).copy()
    dk = np.frombuffer(out[1*n:2*n], np.float32).copy()
    dv = np.frombuffer(out[2*n:3*n], np.float32).copy()   # dump order: dq, dk, dv
    qr = Q.reshape(T, H, hd).astype(np.float64); kr = K.reshape(T, H, hd).astype(np.float64)
    vr = V.reshape(T, H, hd).astype(np.float64); dr = DO.reshape(T, H, hd).astype(np.float64)
    gdq = np.zeros((T, H, hd)); gdk = np.zeros((T, H, hd)); gdv = np.zeros((T, H, hd))
    for h in range(H):
        sc = qr[:, h, :] @ kr[:, h, :].T * scale
        Pm = np.zeros((T, T)); Sm = np.zeros((T, T))
        for i in range(T):
            e = np.exp(sc[i, :i + 1] - sc[i, :i + 1].max())
            Pm[i, :i + 1] = e / e.sum()
            Sm[i, :i + 1] = scale
        o = np.einsum('ij,jd->id', Pm, vr[:, h, :])
        dP = dr[:, h, :] @ vr[:, h, :].T                    # dL/dscores pre-scale
        dV = Pm.T @ dr[:, h, :]
        dotp = (Pm * dP).sum(1, keepdims=True)
        dS = np.where(Pm > 0, Pm * (dP - dotp) * scale, 0.0)
        # causal-masked rows only where P nonzero
        dQ = dS @ kr[:, h, :]
        dK = dS.T @ qr[:, h, :]
        gdq[:, h, :] = dQ; gdk[:, h, :] = dK; gdv[:, h, :] = dV
    e = max(float(np.max(np.abs(dq.reshape(T, H, hd) - gdq))),
            float(np.max(np.abs(dk.reshape(T, H, hd) - gdk))),
            float(np.max(np.abs(dv.reshape(T, H, hd) - gdv))))
    ok = e < 5e-4
    print(("PASS" if ok else "FAIL") + f" mha_bwd T={T} err={e:.2e}")
    fails += 0 if ok else 1

def test_gnorm(n=1000):
    global fails
    x = rng.normal(0, 3, n).astype(np.float32)
    hdr = struct.pack("<IIQQQ", 9, 0, n, 1, 0)
    out = call(hdr + x.tobytes())
    got = struct.unpack("<f", out[:4])[0]
    ref = float(np.linalg.norm(x.astype(np.float64)))
    e = abs(got - ref) / ref
    ok = e < 1e-6
    print(("PASS" if ok else "FAIL") + f" grad_norm n={n} rel={e:.2e}")
    fails += 0 if ok else 1

def test_rng():
    global fails
    seed = 0x12345678
    hdr = struct.pack("<IIQQQ", 12, seed, 0, 0, 0)
    out = call(hdr)
    got = struct.unpack("<4Q", out[:32])
    st = seed
    def step(st):
        st ^= (st >> 12) & ((1 << 64) - 1); st &= (1 << 64) - 1
        st ^= (st << 25) & ((1 << 64) - 1); st &= (1 << 64) - 1
        st ^= (st >> 27) & ((1 << 64) - 1)
        return st, (st * 0x2545F4914F6CDD1D) & (1 << 64) - 1
    exp = []
    for _ in range(4):
        st, r = step(st); exp.append(r)
    ok = list(got) == exp
    print(("PASS" if ok else "FAIL") + " rng xorshift64* bit-exact")
    fails += 0 if ok else 1

def test_lr():
    global fails
    import math
    def lr(step_, total_, warm_, mx):
        if warm_ > 0 and step_ < warm_:
            return mx * step_ / warm_
        p = min(1.0, (step_ - warm_) / (total_ - warm_))
        return mx * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
    cases = [(5, 100, 10, 0.001), (50, 100, 10, 0.001), (100, 100, 0, 0.002), (99, 100, 10, 0.005)]
    worst = 0.0
    for st_, tt, wu, mx in cases:
        hdr = struct.pack("<IIQQ", 11, st_, tt, 0)
        hdr2 = struct.pack("<f", mx)
        # warmup@12 needs 4B: rebuild: mode,step(4B),total u64@8? layout: step@4,total@8,warmup@12,max@16
        blob = struct.pack("<II", 11, st_) + struct.pack("<Q", tt) + struct.pack("<If", wu, mx) + b"\0" * 8
        out = call(blob) 
        got = struct.unpack("<f", out[:4])[0]
        ref = lr(st_, tt, wu, mx)
        worst = max(worst, abs(got - ref) / max(ref, 1e-9))
    ok = worst < 1e-6
    print(("PASS" if ok else "FAIL") + f" compute_lr rel={worst:.2e}")
    fails += 0 if ok else 1

def test_initnormal():
    global fails
    n = 512
    blob = struct.pack("<II", 10, 0xC0FFEE) + struct.pack("<Q", n) + struct.pack("<f", 0.02) + b"\0" * 12
    out = call(blob)
    got = np.frombuffer(out[:n * 4], np.float32)
    m, sd = float(got.mean()), float(got.std())
    ok = abs(sd - 0.02) < 0.004 and abs(m) < 0.004 and np.all(np.isfinite(got))
    # determinism: same seed same bytes
    out2 = call(blob)
    ok = ok and np.array_equal(got, np.frombuffer(out2[:n * 4], np.float32))
    print(("PASS" if ok else "FAIL") + f" init_normal mean={m:.4f} std={sd:.4f} deterministic")
    fails += 0 if ok else 1

test_mhab(2)
test_mhab(5)
test_gnorm()
test_rng()
test_lr()
test_initnormal()

def test_ce(N=3, V=17):
    # mode 13: logits @P0, targets @P1; harness dumps losses(P2), then the
    # in-place d_logits(P0), then the f64-mean scalar
    global fails
    L = np.array([(i * 7 + j) % 13 - 6 for i in range(N) for j in range(V)], np.float32)
    tg = np.array([0, V - 1, V // 2][:N] + [3] * max(0, N - 3), np.uint32)
    def f32b(v): return struct.unpack("<I", struct.pack("<f", v))[0]
    hdr = struct.pack("<IIQQQ", 13, 1, N, V, 0)
    out = call(hdr + L.tobytes() + tg.tobytes())
    n = N * V * 4
    lo = np.frombuffer(out[:N * 4], np.float32).copy()
    dl = np.frombuffer(out[N * 4:N * 4 + n], np.float32).copy().reshape(N, V)
    mean = struct.unpack("<f", out[N * 4 + n:N * 4 + n + 4])[0]
    A = L.reshape(N, V).astype(np.float64)
    m = A.max(1, keepdims=True); e = np.exp(A - m); S = e.sum(1, keepdims=True)
    refo = m.squeeze(1) + np.log(S.squeeze(1)) - A[np.arange(N), tg]
    eref = e / S / N
    for i in range(N): eref[i, tg[i]] -= 1.0 / N
    e1 = float(np.max(np.abs(lo - refo)))
    e2 = float(np.max(np.abs(dl - eref.astype(np.float32))))
    e3 = abs(mean - float(refo.mean()))
    ok = e1 < 5e-4 and e2 < 5e-4 and e3 < 5e-4
    print(("PASS" if ok else "FAIL") + f" cross_entropy {N}x{V} loss={e1:.1e} dlog={e2:.1e} mean={e3:.1e}")
    fails += 0 if ok else 1

test_ce()
test_ce(5, 64)          # V%4==0: vector-only rows, no scalar tail anywhere
test_ce(2, 67)          # two tail elements per row
test_ce(1, 4)           # single row, single vector pass
sys.exit(1 if fails else 0)
