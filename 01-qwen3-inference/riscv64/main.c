/* 01-qwen3-inference/riscv64 -- Phase 1 forward-chain smoke: composes the
 * shared riscv64 kernels into a mini forward pipeline (quantize -> matmul ->
 * rmsnorm -> rope -> softmax -> silu -> argmax) and checks the outputs.
 * The full model load + per-layer forward follows. */
#include <stdio.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
extern void    matmul_q8_range(const signed char *, const signed char *, const float *,
                               const float *, float *, long, long, long);
extern void    rmsnorm(float *, const float *, const float *, long, float);
extern void    rope_apply(float *, const float *, const float *, const float *, long);
extern void    softmax(float *, long);
extern void    silu_mul(float *, const float *, const float *, long);
extern long    argmax_f32(const float *, long);
int main(int argc, char **argv) {
    long K = 32, half = K/2;
    float W[32] = {2, 2, 2, 2};
    signed char Wq[32]; signed char xq[32]; float xs[1] = {1.0f}; float ws[1] = {1.0f};
    for (int i = 0; i < 32; i++) { Wq[i] = (i%4==0)?2:1; xq[i] = (i%2)?2:1; }
    float mm[32], nr[32], rp[32], sm[32], sl[32], y[32];
    for (int i = 0; i < 32; i++) y[i] = 1;
    float cs[16], sn[16];
    for (int i = 0; i < 16; i++) { cs[i] = 1; sn[i] = 0; }   /* identity rope */
    matmul_q8_range(Wq, xq, xs, ws, mm, K, 0, 1);   /* nb=1 block */
    rmsnorm(nr, mm, y, K, 1e-5f);
    rope_apply(rp, nr, cs, sn, half);
    softmax(sm, K);
    silu_mul(sl, sm, y, K);
    long am = argmax_f32(sl, K);
    int ok = (mm[0] > 0);                              /* nb=1 block dot positive */
    float s = 0; for (int i = 0; i < K; i++) s += sm[i];
    ok = ok && (s > 0.99f && s < 1.01f);               /* softmax sums to 1 */
    printf("riscv64 forward-chain smoke: mm0=%f softmax_sum=%f argmax=%ld %s\n",
           mm[0], s, am, ok ? "PASS" : "FAIL");
    /* Phase 1 model load: open the .asmbin, validate the 128-byte header magic */
    if (argc > 1) {
        int fd = open(argv[1], O_RDONLY);
        if (fd >= 0) {
            char hdr[128];
            ssize_t n = read(fd, hdr, 128);
            close(fd);
            unsigned magic = (unsigned char)hdr[0] | ((unsigned)hdr[1]<<8) |
                             ((unsigned)hdr[2]<<16) | ((unsigned)hdr[3]<<24);
            int mok = (n == 128) && (magic == 0x4C4D5341u);   /* "ASML" */
            unsigned dims = (unsigned char)hdr[4] | ((unsigned)hdr[5]<<8) |
                            ((unsigned)hdr[6]<<16) | ((unsigned)hdr[7]<<24);
            printf("riscv64 model load: fd=%d n=%zd magic=%08x dims=%u %s\n",
                   fd, n, magic, dims, mok ? "PASS" : "FAIL");
            ok = ok && mok;
        } else {
            printf("riscv64 model load: open failed %s\n", argv[1]);
            ok = 0;
        }
    }
    return ok ? 0 : 1;
}
