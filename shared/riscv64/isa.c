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
