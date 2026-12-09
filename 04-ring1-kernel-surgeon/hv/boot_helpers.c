/* boot_helpers.c -- m123: ARM64 counterparts of the x86 boot-helper layer that
 * svm_asm.asm provides (read_tsc / flush_host_tlb / enable_avx2_cpu).  These
 * are the low-level primitives the hv/ C machinery calls; on x86 they live in
 * svm_asm.asm (NASM), here they are plain C over the single arch instruction
 * each.  cpuid_raw / read_msr / write_msr are x86-SVM-specific (CPUID leaves,
 * RDMSR/WRMSR for the SVM config MSRs) and land with the main.c / smp.c ports,
 * so they are deliberately absent -- the ARM64 EL2 path reaches the same state
 * through boot.S's HCR_EL2/VBAR_EL2/VTTBR_EL2 setup instead. */
#include "types.h"

#if defined(__aarch64__)

/* x86 RDTSC -> ARMv8 generic timer counter.  CNTVCT_EL0 is EL0-readable and
 * counts monotonically at the fixed CNTFRQ_EL0 Hz; that monotonicity is all
 * busy_delay_tsc() and r1_smp_init()'s AP-boot timeout need from read_tsc. */
uint64_t read_tsc(void) {
    uint64_t v;
    __asm__ volatile ("mrs %0, CNTVCT_EL0" : "=r" (v));
    return v;
}

/* x86 flush_host_tlb reloads CR3 to invalidate the host TLB.  AArch64 TLBI is
 * asynchronous, so the invalidate must be followed by the DSB/ISB completion
 * pair or the next access can still hit a stale entry.  vmalle1is broadcasts
 * "all EL1&0 stage-1 entries, all VMs, inner-shareable" -- the right grain for
 * an EL2 hypervisor whose host_ensure_mapped() just repointed a stage-1 block. */
void flush_host_tlb(void) {
    __asm__ volatile ("tlbi vmalle1is" ::: "memory");
    __asm__ volatile ("dsb ish"        ::: "memory");
    __asm__ volatile ("isb"            ::: "memory");
}

/* x86 enable_avx2_cpu sets CR0.EM/TS/MP + CR4.OSFXSR/OSXMMEXCPT/OSXSAVE +
 * XCR0=7 for SSE/AVX2/FMA/F16C.  AArch64 has no control registers -- FP/SIMD
 * access is gated by CPACR_EL1.FPEN, and at EL2 CPTR_EL2.TFP/TDA can
 * additionally trap FP/SVE to EL2.  This is the same sequence test_serial_start.S
 * runs at boot, factored into the callable form ap_c_entry / r1_smp_init
 * invoke once per worker (mrs of CPTR_EL2 is UNDEFINED at EL1, hence the
 * CurrentEL gate). */
void enable_avx2_cpu(void) {
    uint64_t v;
    uint64_t el;
    __asm__ volatile ("mrs %0, cpacr_el1" : "=r" (v));
    v |= (3UL << 20);                       /* FPEN = 0b11: EL1+EL0 FP/SIMD */
    __asm__ volatile ("msr cpacr_el1, %0" :: "r" (v));
    __asm__ volatile ("mrs %0, CurrentEL"  : "=r" (el));
    if ((el >> 2) == 2) {                   /* booted at EL2: clear the traps */
        __asm__ volatile ("mrs %0, cptr_el2" : "=r" (v));
        v &= ~((3UL << 10));                /* TFP(bit10) + TDA(bit11) */
        __asm__ volatile ("msr cptr_el2, %0" :: "r" (v));
    }
    __asm__ volatile ("isb" ::: "memory");
}

/* m124: libgcc's lse-init.o constructor (init_have_lse_atomics) probes
 * __getauxval(AT_HWCAP2) to detect FEAT_LSE at runtime.  The hv/ C atomics
 * (smp.c) pull that object in through the __aarch64_ldadd / __aarch64_ldset
 * outline helpers, and -nostdlib leaves no libc to answer __getauxval.
 * Cortex-A72 (the v80 baseline) has no LSE, so a stub returning 0 ("no LSE
 * atomics") is both correct and sufficient to link -- the outline helpers
 * themselves are LL/SC loops and never consult the runtime flag. */
unsigned long __getauxval(unsigned long type) {
    (void) type;
    return 0;
}

#endif /* __aarch64__ */