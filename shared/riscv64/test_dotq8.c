#include <stdio.h>
extern int dot_q8(const signed char *, const signed char *, long);
int main(void) {
    signed char a[6] = {1,-2,3,-4,5,-6};
    signed char b[6] = {2, 3,-4, 5,-6, 7};
    /* 2 -6 -12 -20 -30 -42 = -108 */
    int r = dot_q8(a, b, 6);
    int ok = (r == -108);
    printf("dot_q8=%d expect=-108 %s\n", r, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
