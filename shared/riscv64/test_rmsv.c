#include <stdio.h>
#include <math.h>
extern void rmsnorm(float *, const float *, const float *, long, float);
extern void rmsnorm_v(float *, const float *, const float *, long, float);
int main(void) {
    float x[64], w[64], o1[64], o2[64];
    for (int i = 0; i < 64; i++) { x[i] = sinf(i)*2.f; w[i] = 1.f + i*0.01f; }
    rmsnorm(o1, x, w, 64, 1e-5f); rmsnorm_v(o2, x, w, 64, 1e-5f);
    int ok = 1; for (int i = 0; i < 64; i++) if (fabsf(o1[i]-o2[i]) > 1e-4f) ok = 0;
    printf("rmsnorm_v vs scalar %s (o1[0]=%f o2[0]=%f)\n", ok?"PASS":"FAIL", o1[0], o2[0]);
    return ok?0:1;
}
