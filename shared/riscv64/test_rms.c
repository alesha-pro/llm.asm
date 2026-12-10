#include <stdio.h>
#include <math.h>
extern void rmsnorm(float *, const float *, const float *, long, float);
int main(void) {
    float x[4] = {1, 2, 3, 4}, w[4] = {1, 1, 1, 1}, out[4] = {0};
    float eps = 1e-5f;
    /* mean(x^2) = (1+4+9+16)/4 = 7.5 ; sqrt(7.5+eps) ~ 2.7386 ; inv ~ 0.36514 */
    rmsnorm(out, x, w, 4, eps);
    float ref = 1.0f / sqrtf(7.5f + eps);
    int ok = 1;
    for (int i = 0; i < 4; i++) if (fabsf(out[i] - x[i] * ref) > 1e-5f) ok = 0;
    printf("rmsnorm out0=%f ref=%f %s\n", out[0], x[0] * ref, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
