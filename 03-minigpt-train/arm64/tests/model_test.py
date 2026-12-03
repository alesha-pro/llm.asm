#!/usr/bin/env python3
"""Wave-3 acceptance: arm64 model.S layout + forward vs a numpy reference.
Params are read back from the binary dump, so the RNG stream itself is not
re-implemented — the reference forward consumes the SAME numbers, and a loss
match proves the layout/marshalling/kernel wiring end to end."""
import struct, subprocess, sys
import numpy as np

V, D, L, H, FF, T, B = 256, 64, 2, 2, 128, 32, 2
BT = B * T
cfg = bytearray(192)
for off, val in [(0,V),(8,D),(16,L),(24,H),(40,FF),(48,T),(56,B),
                 (112,10),(120,2),(128,0),(136,0)]:
    struct.pack_into("<Q", cfg, off, val)
struct.pack_into("<f", cfg, 88, 1e-8)          # rms eps
struct.pack_into("<f", cfg, 92, 10000.0)       # rope theta
struct.pack_into("<f", cfg, 100, 1.0)          # grad clip
struct.pack_into("<f", cfg, 104, 1e-3)         # lr
struct.pack_into("<f", cfg, 108, 0.01)         # wd
tables = np.arange(256, dtype=np.uint8)
xt = np.random.default_rng(7).integers(0, V, BT, dtype=np.uint32)
yt = np.random.default_rng(8).integers(0, V, BT, dtype=np.uint32)
blob = struct.pack("<II", 0x4D4F4432, len(cfg)+512+2*BT*4) + bytes(cfg) \
     + tables.tobytes() + tables.tobytes() + xt.tobytes() + yt.tobytes()

out = subprocess.run(["./test_model-a64"], input=blob,
                     capture_output=True, timeout=900).stdout
fails = 0
def report(name, ok, extra=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ("  " + extra if extra else ""))
    fails += 0 if ok else 1
    return ok

p = 0
rc, = struct.unpack_from("<I", out, p); p += 4
gt1 = np.frombuffer(out, np.uint8, 1216, p).copy()
def gu64(b, off): return struct.unpack_from("<Q", b, off)[0]
def gf32(b, off): return struct.unpack_from("<f", b, off)[0]
p += 1216
NP = gu64(gt1, 72)
params = np.frombuffer(out, np.float32, NP, p).copy(); p += NP*4
loss1, = struct.unpack_from("<f", out, p); p += 4
losses = np.frombuffer(out, np.float32, BT, p).copy(); p += BT*4
dlogits = np.frombuffer(out, np.float32, BT*V, p).copy().reshape(BT,V).astype(np.float64); p += BT*V*4
grads = np.frombuffer(out, np.float32, NP, p).copy(); p += NP*4
gt2 = np.frombuffer(out, np.uint8, 1216, p).copy(); p += 1216
loss2, = struct.unpack_from("<f", out, p); p += 4
assert p == len(out), (p, len(out))

# ---- 1. layout contract
lay_ok = (rc == 0 and NP == V*D + L*(2*D + 4*D*D + 3*D*FF) + D + V*D
          and gu64(gt1, 32) == D//H and gu64(gt1, 64) == BT
          and abs(gf32(gt1, 96) - 1/np.sqrt(D//H)) < 1e-6
          and gu64(gt1, 504) == V*D)
report("init_layout fields", lay_ok, f"np={NP}")

# ---- 2. numpy reference forward on the dumped params
HD = D//H
ln = np.zeros((L, T, D), np.float64)
def rows(a): return a.reshape(BT, D)
Wln1 = params[0*NP:]  # slicing via offset chain below
off_layers = V*D
def view(foff, n): return params[foff:foff+n].reshape(-1).astype(np.float64)
emb = view(0, V*D).reshape(V, D)
X = emb[xt].reshape(BT, D)                 # (B*T, D)
eps = 1e-8
def rms(x, w):
    r = 1/np.sqrt((x*x).mean(-1, keepdims=True) + eps)
    return r*x*w, r
cos = np.zeros((T, HD//2)); sin = np.zeros((T, HD//2))
theta = 10000.0
for i in range(HD//2):
    invf = theta ** (-2.0*i/HD)
    cos[:, i] = np.cos(np.arange(T)*invf); sin[:, i] = np.sin(np.arange(T)*invf)
def rope(q):                                # q: (B,T,H,HD)
    q1 = q[..., :HD//2]; q2 = q[..., HD//2:]
    c = cos[:T][None,:,None,:]; s = sin[:T][None,:,None,:]
    return np.concatenate([q1*c - q2*s, q2*c + q1*s], -1)
for l in range(L):
    base = off_layers + l*(2*D + 4*D*D + 3*D*FF)
    def gk(ro): return view(base+ro, D) if ro == 0 or ro == D+4*D*D else None
    ln1w = view(base, D)
    wq = view(base+D, D*D).reshape(D, D)
    wk = view(base+D+D*D, D*D).reshape(D, D)
    wv = view(base+D+2*D*D, D*D).reshape(D, D)
    wo = view(base+D+3*D*D, D*D).reshape(D, D)
    ln2w = view(base+D+4*D*D, D)
    wg = view(base+2*D+4*D*D, D*FF).reshape(D, FF)
    wu = view(base+2*D+4*D*D+D*FF, D*FF).reshape(D, FF)
    wd = view(base+2*D+4*D*D+2*D*FF, D*FF).reshape(D, FF)
    xn = rms(X, ln1w)[0]
    Q = rope((xn @ wq).reshape(B,T,H,HD)).transpose(0,2,1,3)
    K = rope((xn @ wk).reshape(B,T,H,HD)).transpose(0,2,1,3)
    Ve = (xn @ wv).reshape(B,T,H,HD).transpose(0,2,1,3)
    sc = Q @ K.transpose(0,1,3,2) / np.sqrt(HD)
    mask = np.triu(np.ones((T,T)), 1)*-1e30
    sc = sc + mask
    Pt = np.exp(sc - sc.max(-1, keepdims=True))
    Pt = Pt/Pt.sum(-1, keepdims=True)
    O = (Pt @ Ve).transpose(0,2,1,3).reshape(BT, D)
    X = X + O @ wo.T
    xn2 = rms(X, ln2w)[0]
    gate = xn2 @ wg; up = xn2 @ wu
    act = gate/(1+np.exp(-gate)) * up
    X = X + act @ wd.T
finw = view(off_layers + L*(2*D+4*D*D+3*D*FF), D)
Xn = rms(X, finw)[0]
lm = view(off_layers + L*(2*D+4*D*D+3*D*FF) + D, V*D).reshape(V, D)
logits = Xn @ lm.T
m = logits.max(-1, keepdims=True)
e = np.exp(logits - m)
S = e.sum(-1, keepdims=True)
refo = m.squeeze(-1) + np.log(S.squeeze(-1)) - logits[np.arange(BT), yt]
refloss = refo.mean()
report("forward loss vs numpy ref", abs(loss1-refloss) < 2e-3,
       f"got {loss1:.6f} ref {refloss:.6f}")
report("per-row losses", float(np.max(np.abs(losses - refo.astype(np.float32)))) < 2e-3,
       f"err {np.max(np.abs(losses - refo.astype(np.float32))):.1e}")
pref = e/S/BT
pref[np.arange(BT), yt] -= 1.0/BT
report("d_logits", float(np.max(np.abs(dlogits - pref))) < 1e-5,
       f"err {np.max(np.abs(dlogits-pref)):.1e}")
report("step: loss2 finite & lr recorded",
       np.isfinite(loss2) and abs(gf32(gt2,656)-1e-3) < 1e-9 and gf32(gt2,652) > 0,
       f"loss2={loss2:.5f} gnorm={gf32(gt2,652):.4f}")
sys.exit(1 if fails else 0)
