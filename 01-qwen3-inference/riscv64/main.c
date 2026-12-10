/* 01-qwen3-inference/riscv64 -- Phase 1 inference smoke: links the shared
 * riscv64 math kernels and exercises dot_f32 / rmsnorm / softmax end-to-end
 * under qemu-riscv64.  The full model load + forward layer follows. */
#include <stdio.h>
extern float dot_f32(const float *, const float *, long);
extern void    rmsnorm(float *, const float *, const float *, long, float);
extern void    softmax(float *, long);
int main(void) {
    float a[4] = {1,2,3,4}, b[4] = {2,2,2,2}, out[4];
    float d = dot_f32(a, b, 4);            /* 2*(1+2+3+4) = 20 */
    rmsnorm(out, a, b, 4, 1e-5f);
    softmax(out, 4);
    float sum = 0; for (int i = 0; i < 4; i++) sum += out[i];
    int ok = (d == 20.0f) && (sum > 0.99f && sum < 1.01f);
    printf("riscv64 inference smoke: dot_f32=%f softmax_sum=%f %s\n", d, sum, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
