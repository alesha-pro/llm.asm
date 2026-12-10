#include <stdio.h>
extern float dot_f32(const float *, const float *, long);
extern float dot_f32_v(const float *, const float *, long);
int main(void) {
    float a[100], b[100];
    for (int i = 0; i < 100; i++) { a[i] = i * 0.5f; b[i] = (100 - i) * 0.25f; }
    float s = dot_f32(a, b, 100), v = dot_f32_v(a, b, 100);
    int ok = (s == v);
    printf("dot_f32=%f dot_f32_v=%f %s\n", s, v, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
