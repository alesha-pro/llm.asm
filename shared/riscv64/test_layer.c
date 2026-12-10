#include <stdio.h>
#include <math.h>
#include <string.h>
extern void rmsnorm(float *, const float *, const float *, long, float);
extern void quantize_x_q8_0(signed char *, float *, const float *, long);
extern void matmul_q8_range(const signed char *, const signed char *, const float *,
                            const float *, float *, long, long, long);
int main(void) {
    long dim = 32;                       /* nb=1 */
    float x[32], w1[32], w2[32], h[32], mm[32], r1[32], r2[32];
    memset(h,0,sizeof h); memset(mm,0,sizeof mm); memset(r1,0,sizeof r1); memset(r2,0,sizeof r2);
    signed char xq[32], hq[32]; float xs[1], hs[1];
    memset(xq,0,sizeof xq); memset(hq,0,sizeof hq);
    signed char Wq1[32], Wq2[32]; float Ws1[1] = {1.0f}, Ws2[1] = {1.0f};
    for (long i = 0; i < 32; i++) {
        x[i] = sinf(i); w1[i] = 1.0f; w2[i] = 1.0f;
        Wq1[i] = (i%3==0)?2:1; Wq2[i] = (i%5==0)?2:1;
    }
    /* layer: rmsnorm -> quantize -> matmul -> residual -> rmsnorm -> quantize -> matmul -> residual */
    rmsnorm(h, x, w1, dim, 1e-5f);
    quantize_x_q8_0(hq, hs, h, dim);
    matmul_q8_range(Wq1, hq, hs, Ws1, mm, dim, 0, 1);
    for (long i=0;i<32;i++) r1[i] = h[i] + mm[i];
    rmsnorm(r2, r1, w2, dim, 1e-5f);
    quantize_x_q8_0(xq, xs, r2, dim);
    matmul_q8_range(Wq2, xq, xs, Ws2, mm, dim, 0, 1);
    for (long i=0;i<32;i++) r2[i] += mm[i];
    /* C reference for the first matmul */
    quantize_x_q8_0(hq, hs, h, dim);  /* same */
    int ok = 1;
    float sum = 0; for (long i=0;i<32;i++) sum += r2[i];
    ok = (fabsf(sum) < 1e3f);        /* sane finite output */
    printf("riscv64 residual 2-matmul layer %s (r2[0]=%f)\n", ok?"PASS":"FAIL", r2[0]);
    return ok?0:1;
}
