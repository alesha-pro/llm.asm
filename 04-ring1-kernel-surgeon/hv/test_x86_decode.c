/* test_x86_decode.c -- m127: runtime proof that the ARM64 instruction-length
 * decoder (x86_decode.c) works.  A64 instructions are a FIXED 4 bytes (unlike
 * x86 variable 1-15), so x86_decode_len on AArch64 returns 4 when the caller
 * window (max_len) is >= 4 and -1 otherwise.  The x86 variable-length decoder
 * is compiled out on AArch64; this test pins the ARM contract surgeon.c will
 * rely on when patching the guest's A64 code.
 *
 * Teeth: the window checks (3/0/-1 -> -1) fail if the decoder ignored max_len;
 * the fixed-length checks (4/8 -> 4) fail if it returned the window or -1
 * instead of the constant 4; the alt-buffer check fails if it depended on
 * code content.
 *
 * Build + run: see the test-x86-decode target in ../arm64/Makefile. */
#include "types.h"
#include "svm.h"

void test_x86_decode_main(void) {
    enable_avx2_cpu();

    /* Arbitrary A64 bytes; the decoder ignores content (A64 length is fixed). */
    uint8_t code[8]  = {0x00, 0x00, 0x80, 0xd2, 0x1f, 0x20, 0x03, 0xd5};
    uint8_t code2[8] = {0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x80, 0xd2};

    int l4   = x86_decode_len(code, 4);   // want  4
    int l8   = x86_decode_len(code, 8);   // want  4
    int l3   = x86_decode_len(code, 3);   // want -1 (window < 4)
    int l0   = x86_decode_len(code, 0);   // want -1 (max_len <= 0)
    int lneg = x86_decode_len(code, -1);  // want -1
    int l4b  = x86_decode_len(code2, 4);  // want  4 (content-independent)

    int pass = (l4 == 4) && (l8 == 4) && (l3 == -1) && (l0 == -1) &&
               (lneg == -1) && (l4b == 4);

    kprintf("[x86-decode] m127 ARM64 instruction-length test\n");
    kprintf("  A64 fixed 4B:  len(4)=%d len(8)=%d len(4,alt)=%d (want 4/4/4)\n", l4, l8, l4b);
    kprintf("  short window:  len(3)=%d len(0)=%d len(-1)=%d (want -1/-1/-1)\n", l3, l0, lneg);
    kprintf("[x86-decode] %s\n", pass ? "PASS" : "FAIL");
}