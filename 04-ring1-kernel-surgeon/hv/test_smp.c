/* test_smp.c -- m124: runtime proof that the ARM64 SMP worker pool
 * (smp.c + smp_arm64.S) works under qemu -smp 2.  r1_smp_init releases the
 * secondary via PSCI CPU_ON (HVC conduit at EL1, the 02 kernel.S proven path),
 * secondary_entry builds its stack + VBAR and joins ap_c_entry's job loop, and
 * r1_smp_dispatch broadcasts count_job to every online core.
 *
 * Teeth: the PASS gate requires online==2 AND counter==2.  Under -smp 1 the
 * CPU_ON for affinity 1 answers non-zero, r1_smp_init returns 1, the dispatch
 * takes the single-CPU fast path (counter==1), and the n==2 clause fails -- so
 * a dead secondary cannot masquerade as a pass.
 *
 * Build + run: see the test-smp target in ../arm64/Makefile (qemu -smp 2). */
#include "types.h"
#include "smp.h"

static volatile int g_counter = 0;

static void count_job(int tid, int nthreads, void *ctx) {
    (void) tid; (void) nthreads; (void) ctx;
    __atomic_add_fetch(&g_counter, 1, __ATOMIC_RELAXED);
}

void test_smp_main(void) {
    enable_avx2_cpu();               /* FP for kprintf (m122 lesson) */
    int n = r1_smp_init(2);          /* PSCI CPU_ON brings up affinity 1 */

    kprintf("[smp] m124 ARM64 SMP worker-pool test\n");
    kprintf("  r1_smp_init: online=%d num_cpus=%d\n", n, r1_smp_num_cpus());

    r1_smp_dispatch(count_job, NULL); /* BSP + every AP runs count_job once */
    kprintf("  r1_smp_dispatch: counter=%d (expect %d)\n", g_counter, n);
    kprintf("[smp] %s\n", (n == 2 && g_counter == 2) ? "PASS" : "FAIL");
}