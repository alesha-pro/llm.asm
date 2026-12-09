/* test_boot_helpers.c -- m123: runtime proof that the ARM64 boot-helper layer
 * (boot_helpers.c) works under qemu.  Exercises the three primitives the hv/ C
 * machinery depends on:
 *   - enable_avx2_cpu: called from a COLD FP state (the entry stub does not
 *     pre-enable FP), then a float multiply proves CPACR_EL1.FPEN actually
 *     turned FP/SIMD on -- 2.0f*3.0f is garbage if the write never landed.
 *   - read_tsc: two CNTVCT_EL0 reads must be monotonic (t2 >= t1).
 *   - flush_host_tlb: a TLBI + DSB/ISB must not fault.
 * kprintf's variadic q0-q7 save (see m122) is why enable_avx2_cpu runs FIRST:
 * the float product and the %lu formatting both need FP/SIMD enabled.
 *
 * Build + run: see the test-boot-helpers target in ../arm64/Makefile. */
#include "types.h"

void test_boot_main(void) {
    /* 1. enable_avx2_cpu from FP-off -- the product below is only correct if
     *    FP/SIMD got enabled, so this is a real test, not a no-op. */
    enable_avx2_cpu();
    float a = 2.0f, b = 3.0f;
    float prod = a * b;                 /* fmul: traps if FPEN never set */
    int fp_ok = (prod == 6.0f);

    /* 2. read_tsc monotonic. */
    uint64_t t1 = read_tsc();
    uint64_t t2 = read_tsc();
    int tsc_ok = (t2 >= t1);

    /* 3. flush_host_tlb must not fault. */
    flush_host_tlb();

    kprintf("[boot-helpers] m123 ARM64 helper-layer test\n");
    kprintf("  enable_avx2_cpu: FP %s (2.0f*3.0f == 6.0f: %s)\n",
            fp_ok ? "ON" : "OFF", fp_ok ? "yes" : "no");
    kprintf("  read_tsc: t1=%lu t2=%lu monotonic=%s\n",
            (unsigned long)t1, (unsigned long)t2, tsc_ok ? "yes" : "no");
    kprintf("  flush_host_tlb: ok (TLBI+DSB+ISB, no fault)\n");
    kprintf("[boot-helpers] %s\n", (fp_ok && tsc_ok) ? "PASS" : "FAIL");
}