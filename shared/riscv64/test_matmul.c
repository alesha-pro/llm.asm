#include <stdio.h>
#include <math.h>
extern void matmul_q8_range(const signed char *, const signed char *, const float *,
                            const float *, float *, long, long, long);
int main(void) {
    long K = 64, r0 = 0, r1 = 2;
    signed char W[2*64], xq[64];
    float xs[2] = {0.5f, 0.25f}, ws[2] = {0.1f, 0.2f}, out[2] = {0,0};
    for (long i = 0; i < 64; i++) { W[i] = (i%2)? 1 : 2; W[64+i] = (i%2)? -1 : 3; xq[i] = (i%3==0)? 1 : -1; }
    matmul_q8_range(W, xq, xs, ws, out, K, r0, r1);
    /* C reference */
    float ref[2];
    for (int r = 0; r < 2; r++) {
        float sum = 0;
        for (int b = 0; b < 2; b++) {
            int d = 0;
            for (int j = 0; j < 32; j++) d += W[r*64 + b*32 + j] * xq[b*32 + j];
            sum += (float)d * ws[b] * xs[b];
        }
        ref[r] = sum;
    }
    int ok = (fabsf(out[0]-ref[0]) < 1e-4f) && (fabsf(out[1]-ref[1]) < 1e-4f);
    printf("matmul_q8 out=[%f,%f] ref=[%f,%f] %s\n", out[0], out[1], ref[0], ref[1], ok?"PASS":"FAIL");
    return ok?0:1;
}
