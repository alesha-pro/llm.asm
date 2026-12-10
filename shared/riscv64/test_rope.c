#include <stdio.h>
#include <math.h>
extern void rope_apply(float *, const float *, const float *, const float *, long);
int main(void) {
    long half = 4;
    float x[8] = {1,2,3,4,5,6,7,8};
    float cs[4] = {0.5f,0.25f,0.125f,0.0625f};
    float sn[4] = {0.1f,0.2f,0.3f,0.4f};
    float out[8] = {0};
    rope_apply(out, x, cs, sn, half);
    int ok = 1;
    for (long i = 0; i < half; i++) {
        float e0 = x[2*i]*cs[i] - x[2*i+1]*sn[i];
        float e1 = x[2*i]*sn[i] + x[2*i+1]*cs[i];
        if (fabsf(out[2*i]-e0) > 1e-5f || fabsf(out[2*i+1]-e1) > 1e-5f) ok = 0;
    }
    printf("rope_apply %s (out0=%f out1=%f)\n", ok?"PASS":"FAIL", out[0], out[1]);
    return ok?0:1;
}
