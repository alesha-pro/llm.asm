/* shared/riscv64/isa.c -- runtime ISA capability detection (RVV), the RISC-V
 * analog of the arm64 m160 runtime dispatch.  riscv_hwprobe(KEY_IMA_EXT_0)
 * bit IMA_V (1<<2) tells whether the V extension is usable, so one binary can
 * pick the RVV kernels (dot_f32_v/rmsnorm_v/...) on a V-capable CPU and the
 * scalar ones on plain rv64gc. */
#include <sys/syscall.h>
#include <unistd.h>

struct riscv_hwprobe_pair { long key; unsigned long value; };

int g_has_v = 0;

int riscv_has_v(void) {
    struct riscv_hwprobe_pair p;
    p.key = 4;                 /* RISCV_HWPROBE_KEY_IMA_EXT_0 */
    p.value = 0;
    long r = syscall(258, &p, 1, 0, 0, 0);   /* SYS_riscv_hwprobe */
    g_has_v = (r == 0) && ((p.value & (1L << 2)) != 0);   /* RISCV_HWPROBE_IMA_V */
    return g_has_v;
}

/* ---- runtime dispatch wrappers: pick the RVV kernel when g_has_v, else the
 * scalar one.  The forward/inference call these instead of a fixed variant. ---- */
extern float dot_f32(const float *, const float *, long);
extern float dot_f32_v(const float *, const float *, long);
extern void  rmsnorm(float *, const float *, const float *, long, float);
extern void  rmsnorm_v(float *, const float *, const float *, long, float);
extern void  vec_add(float *, const float *, const float *, long);
extern void  vec_add_v(float *, const float *, const float *, long);

float dot_f32_auto(const float *a, const float *b, long n) {
    return g_has_v ? dot_f32_v(a, b, n) : dot_f32(a, b, n);
}
void rmsnorm_auto(float *o, const float *x, const float *w, long n, float eps) {
    if (g_has_v) rmsnorm_v(o, x, w, n, eps); else rmsnorm(o, x, w, n, eps);
}
void vec_add_auto(float *o, const float *a, const float *b, long n) {
    if (g_has_v) vec_add_v(o, a, b, n); else vec_add(o, a, b, n);
}

extern void  softmax(float *, long);
extern void  softmax_v(float *, long);
extern void  silu_mul(float *, const float *, const float *, long);
extern void  silu_v(float *, const float *, const float *, long);
extern int   dot_q8(const signed char *, const signed char *, long);
extern int   dot_q8_v(const signed char *, const signed char *, long);

void softmax_auto(float *x, long n) {
    if (g_has_v) softmax_v(x, n); else softmax(x, n);
}
void silu_auto(float *o, const float *x, const float *y, long n) {
    if (g_has_v) silu_v(o, x, y, n); else silu_mul(o, x, y, n);
}
int dot_q8_auto(const signed char *W, const signed char *x, long K) {
    return g_has_v ? dot_q8_v(W, x, K) : dot_q8(W, x, K);
}
