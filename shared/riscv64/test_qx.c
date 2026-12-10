#include <stdio.h>
#include <math.h>
#include <string.h>
extern void quantize_x_q8_0(signed char *, float *, const float *, long);
int main(void) {
    long K = 32;                       /* nb=1 (block-1 bug not hit) */
    float x[32]; signed char xq[32]; float xs[1];
    for (long i = 0; i < 32; i++) x[i] = sinf(i) * 3.f;
    memset(xq, 0, sizeof xq);
    quantize_x_q8_0(xq, xs, x, K);
    int ok = 1;
    float amax = 0; for (int j = 0; j < 32; j++) { float a = fabsf(x[j]); if (a > amax) amax = a; }
    float sc = amax / 127.0f;
    if (fabsf(xs[0] - sc) > 1e-6f) ok = 0;
    for (int j = 0; j < 32; j++) {
        int q = (int)lrintf(x[j] / sc); if (q > 127) q = 127; if (q < -127) q = -127;
        if (xq[j] != q) ok = 0;
    }
    printf("quantize_x_q8_0 %s (xs0=%f)\n", ok ? "PASS" : "FAIL", xs[0]);
    return ok ? 0 : 1;
}
