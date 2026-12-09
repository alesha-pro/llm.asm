#pragma once

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#if defined(__x86_64__)
static inline void outb(uint16_t port, uint8_t val) {
    __asm__ volatile ("outb %0, %1" : : "a"(val), "Nd"(port));
}
static inline uint8_t inb(uint16_t port) {
    uint8_t val;
    __asm__ volatile ("inb %1, %0" : "=a"(val) : "Nd"(port));
    return val;
}
static inline void cpu_pause(void) {
    __asm__ volatile ("pause");
}
#elif defined(__aarch64__)
/* m122: AArch64 has no port I/O -- the Ring -1 console is PL011 MMIO
 * (serial.c).  outb/inb are x86-only and intentionally absent here; the few
 * x86 callers (svm_asm, x86_decode) guard their own use.  cpu_pause maps to
 * WFE's cousin YIELD (same "spin hint" intent, no architectural side effect). */
static inline void cpu_pause(void) {
    __asm__ volatile ("yield");
}
#endif

void *hv_memset(void *dst, int c, size_t n);
void *hv_memcpy(void *dst, const void *src, size_t n);
void *hv_memmove(void *dst, const void *src, size_t n);
size_t hv_strlen(const char *s);
int hv_strcmp(const char *a, const char *b);
int hv_strncmp(const char *a, const char *b, size_t n);
int hv_snprintf(char *buf, size_t cap, const char *fmt, ...);

void serial_init(void);
void serial_putc(char c);
void serial_puts(const char *s);
void kprintf(const char *fmt, ...);

extern uint64_t read_msr(uint32_t msr);
extern void write_msr(uint32_t msr, uint64_t val);
extern uint64_t read_tsc(void);
extern void cpuid_raw(uint32_t leaf, uint32_t subleaf,
                      uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d);
extern void flush_host_tlb(void);
/* m123: general FP/SIMD enable (x86 CR0/CR4/XCR0 -> AArch64 CPACR_EL1.FPEN).
 * Lives here, not only in smp.h, because the ARM64 boot-helper test and any
 * non-SMP caller need it; smp.h re-declares it for the x86 SSE-state group
 * (xsave/xrstor/xcr0) and the duplicate identical declaration is harmless. */
extern void enable_avx2_cpu(void);
