# golden_merge.py - decode_attn_run Split-K merge golden (milestone 4v).
# Pattern (as golden_attn.py): q[h][d]=h, k[j][d]=j, v[j][d]=j+(d&7).  With
# head_dim=128, scores[h][j] = q[h].k[j]*inv_sqrt_hd = 128*h*j*inv_sqrt_hd
# = h*j*sqrt(128).  The worker splits the T=97 KV range into sub_n=2 chunks
# per kv head; decode_attn_run's Split-K merge must reproduce the FULL
# attention output:
#   dst[h][d] = sum_j softmax(scores[h])[j] * v[j][d] = wm[h] + (d&7)
#   wm[h]     = sum_j p[h][j]*j   (the softmax-mean token index)
# h=0 -> uniform scores -> wm=mean(0..96)=48.  h>=1 -> scores grow with j,
# softmax peaks at j=96 -> wm ~ 96.  This exercises the merge's exp-correction
# alignment (partials from different chunks have different max m[s]).
import numpy as np
T = 97
SQRT128 = np.float32(11.313708498984761)
js = np.arange(T, dtype=np.float32)
print("T=%d sub_n=2 (merge of 2 partial chunks per kvh)" % T)
for h in range(8):
    scores = (np.float32(h) * js * SQRT128).astype(np.float32)
    m = scores.max()
    p = np.exp((scores - m).astype(np.float32)).astype(np.float32)
    p = (p / p.sum(dtype=np.float32)).astype(np.float32)
    wm = float(np.dot(p, js))
    print("h=%d  wm=%.6f   dst[h][0]=%.4f  dst[h][3]=%.4f  dst[h][7]=%.4f"
          % (h, wm, wm, wm + 3, wm + 7))
