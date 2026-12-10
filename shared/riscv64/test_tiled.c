#include <stdio.h>
#include <math.h>
extern void matmul_q8_range(const signed char *, const signed char *, const float *, const float *, float *, long, long, long);
extern void matmul_q8_tiled(const signed char *, const signed char *, const float *, const float *, float *, long, long, long);
int main(void) {
    long K = 64, rows = 3, B = 4;
    static signed char W[3*64], X[4*64];
    static float xs[4*2], ws[2], o1[4*3], o2[4*3];
    for (long i = 0; i < 3*64; i++) W[i] = (i%5)-2;
    for (long i = 0; i < 4*64; i++) X[i] = (i%7)-3;
    for (int b = 0; b < 4; b++) for (int k = 0; k < 2; k++) xs[b*2+k] = 0.1f*(k+1);
    ws[0]=0.2f; ws[1]=0.3f;
    for (int b = 0; b < 4; b++) matmul_q8_range(W, X+b*64, xs+b*2, ws, o1+b*3, K, 0, rows);
    matmul_q8_tiled(W, X, xs, ws, o2, K, rows, B);
    int ok = 1; for (int i = 0; i < 4*3; i++) if (fabsf(o1[i]-o2[i]) > 1e-5f) ok = 0;
    printf("matmul_q8_tiled vs per-token %s\n", ok?"PASS":"FAIL");
    return ok?0:1;
}
