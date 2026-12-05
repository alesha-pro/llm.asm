# golden_quantize.py - quantize_row_q8_0 golden (milestone 4z).
# x (32 f32) -> ActQ8_0 64B block: amax=max|x|, scale=amax/127 stored @ y[32],
# q=clamp(RNE(x*127/amax),-127,127) int8 @ y[0..32].  dot_q8_0_q8_0 reads
# q@[0], scale@[32], stride 64.  Lifts quantize_x_q8_0 logic.
import struct, math
def rne(v):
    f = math.floor(v); d = v - f
    if d < 0.5: return int(f)
    if d > 0.5: return int(f) + 1
    fi = int(f); return fi if fi % 2 == 0 else fi + 1
def f32(v): return struct.unpack("<f", struct.pack("<f", v))[0]
def quantize(x):
    amax = max(abs(v) for v in x)
    if amax == 0:
        return 0.0, [0] * len(x)
    scale = f32(amax / 127.0)
    inv = 127.0 / amax
    q = [max(-127, min(127, rne(v * inv))) for v in x]
    return scale, q
x = [float(i) for i in range(-16, 16)]
scale, q = quantize(x)
sb = struct.unpack("<I", struct.pack("<f", scale))[0]
print("amax=16 scale=%.9g bits=0x%08X" % (scale, sb))
print("q[:8]  =", q[:8])
print("q[-8:] =", q[-8:])
print("q[16] (x=0) =", q[16], " q max/min =", max(q), min(q))
# spot values for the asm test: index, value, expected q
print("spot: x=-16->q%d  x=-1->q%d  x=0->q%d  x=1->q%d  x=15->q%d  x=16->q%d"
      % (q[0], q[15], q[16], q[17], q[31], q[31] if len(q) > 31 else 0))
