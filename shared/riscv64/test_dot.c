#include <stdio.h>
extern float dot_f32(const float *, const float *, long);
int main(void) {
    float a[8] = {1,2,3,4,5,6,7,8};
    float b[8] = {8,7,6,5,4,3,2,1};
    float r = dot_f32(a, b, 8);            /* 8+14+18+20+20+18+14+8 = 120 */
    int ok = (r == 120.0f);
    printf("dot_f32=%f expect=120 %s\n", r, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
