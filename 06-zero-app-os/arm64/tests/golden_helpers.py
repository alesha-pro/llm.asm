# golden_helpers.py - compute_b_pad + store_f32_as_f16 golden (milestone 4y).
# compute_b_pad: round B up to the pack_x 24-row block multiple (8/16/24 steps).
# store_f32_as_f16: f32 -> f16 (the KV-cache store; scalar fcvt h,s on A72).
import struct
def compute_b_pad(B):
    f, r = divmod(B, 24)
    base = f * 24
    if r == 0: return base
    if r <= 8: return base + 8
    if r <= 16: return base + 16
    return base + 24
print("compute_b_pad:")
for B in [0, 1, 8, 16, 20, 24, 25, 48]:
    print("  B=%2d -> %2d" % (B, compute_b_pad(B)))
# store_f32_as_f16: f32 -> f16 (IEEE half, struct '<e')
src = [1.0, -2.5, 0.0, 3.25, 100.0, -0.5, 0.1, 65000.0]
print("store_f32_as_f16 (f32 -> f16 hex):")
for v in src:
    h = struct.unpack("<H", struct.pack("<e", v))[0]
    print("  %-9g -> 0x%04X" % (v, h))
