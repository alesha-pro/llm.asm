#include <stdio.h>
extern long argmax_f32(const float *, long);
int main(void) {
    float x[5] = {1, 9, 3, 9, 0};
    long r = argmax_f32(x, 5);
    int ok = (r == 1);   /* first max wins (strict >) */
    printf("argmax_f32=%ld expect=1 %s\n", r, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
