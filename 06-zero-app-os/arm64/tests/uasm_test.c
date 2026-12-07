/* uasm_test.c — native (aarch64 host) test harness for arm64/uasm.S.
 *
 * Assembles each golden test source with uasm_assemble and compares the
 * emitted A64 words against the Python-generated goldens (uasm_golden.h,
 * from tests/golden_uasm.py via the gas-verified uasm_enc_ref.py).
 *
 * Build:  gcc -O2 -I. tests/uasm_test.c uasm.o -o /tmp/uasm_test && /tmp/uasm_test
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "uasm_golden.h"

int64_t uasm_assemble(const char *src, uint64_t len,
                      uint8_t *out, uint64_t out_max);
uint32_t uasm_lookup_line(uint64_t code_offset);
extern uint64_t g_uasm_err_msg;          /* char* (cstr) */
extern uint32_t g_uasm_err_line;
extern uint32_t g_uasm_n_insns;
extern uint32_t g_uasm_n_labels;

static uint8_t buf[65536];

static const char *err_msg_ptr(void) {
    return (const char *)(uintptr_t)g_uasm_err_msg;
}

int main(void) {
    int fails = 0;
    for (int t = 0; t < N_TESTS; t++) {
        const golden_t *g = &golden_tests[t];
        size_t srclen = strlen(g->src);
        memset(buf, 0xAB, sizeof(buf));
        g_uasm_err_msg = 0;
        g_uasm_err_line = 0;
        int64_t n = uasm_assemble(g->src, (uint64_t)srclen, buf, sizeof(buf));

        if (g->expect_err) {
            if (n != -1) {
                printf("FAIL %-22s expected error, got %lld bytes\n",
                       g->name, (long long)n);
                fails++;
                continue;
            }
            if ((int)g_uasm_err_line != g->err_line) {
                printf("FAIL %-22s err_line=%u expected %d\n",
                       g->name, g_uasm_err_line, g->err_line);
                fails++;
                continue;
            }
            const char *m = err_msg_ptr();
            if (g->err_msg[0] && (!m || strcmp(m, g->err_msg) != 0)) {
                printf("FAIL %-22s err_msg=\"%s\" expected \"%s\"\n",
                       g->name, m ? m : "(null)", g->err_msg);
                fails++;
                continue;
            }
            printf("ok   %-22s (err line %u: %s)\n",
                   g->name, g_uasm_err_line, m ? m : "");
            continue;
        }

        if (n < 0) {
            printf("FAIL %-22s assemble error at line %u: %s\n",
                   g->name, g_uasm_err_line, err_msg_ptr());
            fails++;
            continue;
        }
        if ((uint64_t)n % 4 != 0) {
            printf("FAIL %-22s n=%lld not word-aligned\n",
                   g->name, (long long)n);
            fails++;
            continue;
        }
        int nw = (int)(n / 4);
        if (nw != g->exp_n) {
            printf("FAIL %-22s word count %d expected %d\n",
                   g->name, nw, g->exp_n);
            fails++;
            continue;
        }
        const uint32_t *got = (const uint32_t *)buf;
        int tfail = 0;
        for (int i = 0; i < nw; i++) {
            if (got[i] != g->exp[i]) {
                uint32_t line = uasm_lookup_line((uint64_t)i * 4);
                printf("FAIL %-22s word[%d]=0x%08X expected 0x%08X (line %u)\n",
                       g->name, i, got[i], g->exp[i], line);
                tfail = 1;
                break;
            }
        }
        if (!tfail)
            printf("ok   %-22s (%d words, %d insns)\n",
                   g->name, nw, (int)g_uasm_n_insns);
        fails += tfail;
    }

    /* linemap sanity: mandelbrot-style multi-line program */
    {
        const char *src = "mov rax, 1\n"      /* line 1 */
                          "mov rbx, 2\n"      /* line 2 */
                          "add rax, rbx\n"     /* line 3 */
                          "mov rax, 3\n";     /* line 4 */
        memset(buf, 0, sizeof(buf));
        int64_t n = uasm_assemble(src, strlen(src), buf, sizeof(buf));
        if (n < 0 || n != 20) {
            printf("FAIL linemap sanity: n=%lld\n", (long long)n);
            fails++;
        } else {
            uint32_t l1 = uasm_lookup_line(0);
            uint32_t l2 = uasm_lookup_line(4);
            uint32_t l3 = uasm_lookup_line(8);
            uint32_t l4 = uasm_lookup_line(12);
            if (l1 != 1 || l2 != 2 || l3 != 3 || l4 != 4) {
                printf("FAIL linemap: %u %u %u %u (want 1 2 3 4)\n",
                       l1, l2, l3, l4);
                fails++;
            } else {
                printf("ok   linemap sanity (4 lines)\n");
            }
        }
    }

    if (fails)
        printf("\n%d FAILURES\n", fails);
    else
        printf("\nALL PASS (%d tests)\n", N_TESTS);
    return fails ? 1 : 0;
}