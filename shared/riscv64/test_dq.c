#include <stdio.h>
#include <math.h>
extern void dequant_row_q8_0(const signed char *, float *, long);
int main(void) {
    long K = 64;
    signed char W[64+16]; float scales[2] = {0.5f, 0.25f}; float out[64];
    for (long i=0;i<64;i++) W[i] = (i%7)-3;
    /* scales appended after K bytes: W[64..] = scales bytes */
    __builtin_memcpy(W+64, scales, 8);
    dequant_row_q8_0(W, out, K);
    int ok = 1;
    for (long i=0;i<64;i++){ float e=(float)W[i]*scales[i/32]; if(fabsf(out[i]-e)>1e-6f) ok=0; }
    printf("dequant_row_q8_0 %s (out0=%f)\n", ok?"PASS":"FAIL", out[0]);
    return ok?0:1;
}
