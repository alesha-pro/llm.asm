# golden_transpose.py - transpose8x8_store_strided golden (milestone 4w).
# Source M[i][j] = i*8+j (8x8 f32, row-major, row_stride 32 bytes).  The helper
# transposes the 8x8 block and stores row j of the transpose at dst + j*out_stride.
# Transpose T[j][i] = M[i][j] = i*8+j, so stored dst row j = [j, 8+j, 16+j, ..., 56+j]
# (the j-th COLUMN of M).  Non-symmetric: a correct transpose turns columns into
# rows; an identity/no-op would leave dst row j = [8j, 8j+1, ...] instead.
import numpy as np
M = np.array([[i * 8 + j for j in range(8)] for i in range(8)], dtype=np.float32)
T = M.T
print("source M[i][j]=i*8+j ; transpose T[j][i]=M[i][j] ; dst row j = j-th column of M")
for j in range(8):
    print("  dst row %d = %s" % (j, " ".join("%g" % T[j][i] for i in range(8))))
print("spots (exact): dst[0][0]=%g dst[0][1]=%g dst[7][0]=%g dst[7][7]=%g dst[3][2]=%g dst[5][4]=%g"
      % (T[0][0], T[0][1], T[7][0], T[7][7], T[3][2], T[5][4]))
