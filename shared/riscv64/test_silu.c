#include <stdio.h>
#include <math.h>
extern void silu_mul(float *, const float *, const float *, long);
int main(void) {
    long n = 5;
    float x[5] = {-2,-1,0,1,2}, y[5] = {1,2,3,4,5}, out[5] = {0};
    silu_mul(out, x, y, n);
    int ok = 1;
    for (long i = 0; i < n; i++) {
        float sig = 1.0f/(1.0f+expf(-x[i]));
        float e = x[i]*sig*y[i];
        if (fabsf(out[i]-e) > 1e-4f) ok = 0;
    }
    printf("silu_mul %s (out2=%f ref2=%f)\n", ok?"PASS":"FAIL", out[2], 0.0f*0.5f*3.0f);
    return ok?0:1;
}
