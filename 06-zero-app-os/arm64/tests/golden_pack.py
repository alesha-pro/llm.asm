# golden_pack.py - pack_x_worker golden (milestone 4x).
# Replicates the x86 pack_x_worker blocked-tile packing: for each k8 (8-col block),
# b0 (24-row block), g (8-row sub-block), the 8x8 X block [bs:bs+8, k_abs:k_abs+8]
# (zero-padded past B) is transposed and stored with row stride nr.  Layout:
#   X_pack[blk*256*B_pad + b0*256 + kin*nr + g + j*nr + c] = X[bs+c][k_abs+j]
# Test size B=20, cols=16 (B_pad=24) exercises k8 loop (n_k8=2), g loop (g=0/8/16),
# and the partial_8 zero path (g=16 -> rows 20..23 >= B are zeroed).
import numpy as np
def compute_b_pad(B):
    f, r = divmod(B, 24)
    if r == 0: return f*24
    if r <= 8: return f*24 + 8
    if r <= 16: return f*24 + 16
    return f*24 + 24
B, cols = 20, 16
B_pad = compute_b_pad(B)
n_k8 = cols >> 3
n_blk = (cols + 255) >> 8
X = np.array([[float(r*cols + cc) for cc in range(cols)] for r in range(B)], dtype=np.float32)
X_pack = np.zeros(n_blk * 256 * B_pad, dtype=np.float32)
for k8 in range(n_k8):
    k_abs = k8*8; blk = k_abs >> 8; kin = k_abs & 255
    blk_base = blk * 256 * B_pad
    for b0 in range(0, B_pad, 24):
        nr = min(24, B_pad - b0)
        tile_base = blk_base + b0*256 + kin*nr
        for g in range(0, nr, 8):
            bs = b0 + g
            for j in range(8):
                for c in range(8):
                    row = bs + c
                    X_pack[tile_base + g + j*nr + c] = X[row, k_abs+j] if row < B else 0.0
print("B=%d cols=%d B_pad=%d n_k8=%d n_blk=%d X_pack_len=%d" % (B, cols, B_pad, n_k8, n_blk, len(X_pack)))
def off(k8,b0,g,j,c):
    k_abs=k8*8; blk=k_abs>>8; kin=k_abs&255; nr=min(24,B_pad-b0)
    return blk*256*B_pad + b0*256 + kin*nr + g + j*nr + c
def exp(k8,b0,g,j,c):
    k_abs=k8*8; row=b0+g+c
    return X[row,k_abs+j] if row<B else 0.0
print("spot-checks (k8,g,j,c -> offset, expect):")
for (k8,b0,g,j,c) in [(0,0,0,0,0),(0,0,0,7,0),(0,0,0,0,7),(0,0,16,0,0),(0,0,16,0,4),(1,0,0,0,0),(0,0,8,0,0)]:
    o=off(k8,b0,g,j,c); e=exp(k8,b0,g,j,c)
    print("  k8=%d g=%2d j=%d c=%d off=%4d expect=%6g got=%6g %s" % (k8,g,j,c,o,e,X_pack[o], "OK" if X_pack[o]==e else "MISMATCH"))
