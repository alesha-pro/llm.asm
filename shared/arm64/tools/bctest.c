/* Native behavioral test for the arm64 bpe_encode_chunk / bpe_lookup_merge.
 * Code under test: fn.S, extracted verbatim from 06-zero-app-os/arm64/zapp_llm.S.
 * Expectations: the C model below, written from x86 src/zapp_llm.asm:1419.  The golden
 * values are the *model's* output (never hand-typed), and the model is run on the same
 * synthetic stream the assembly sees.
 */
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#define CAP 16u
#define OFF_HDR 8
#define OFF_B2T 24
#define OFF_HT  56
#define HDR_CAP 76
#define EMPTY   0xFFFFFFFFu

struct slot { uint32_t left, right, merged, rank; };

static struct slot ht[CAP];
static uint32_t b2t[256];
static uint32_t hdr[CAP];                 /* only [HDR_CAP/4] matters */
static char st[64];
static uint32_t out_asm[256], out_model[256];

extern int bpe_encode_chunk(const void *st, const unsigned char *bytes, int len,
                            uint32_t *out, int max_out);
/* test-only wrapper (appended by bctest_gen.py): res[0]=found res[1]=merged res[2]=rank;
 * the shipped asm returns those three in w0/w1/w2, which C cannot read at once. */
extern int probe_merge(const void *st, uint32_t left, uint32_t right, uint32_t *res);

static void ht_clear(void)
{
    for (unsigned i = 0; i < CAP; i++) { ht[i].left = ht[i].right = ht[i].merged = 0; ht[i].rank = EMPTY; }
}
static void ht_add(uint32_t l, uint32_t r, uint32_t m, uint32_t rk)
{
    uint32_t h = (l * 2654435761u) ^ (r * 2246822519u);
    uint32_t idx = h & (hdr[HDR_CAP / 4] - 1);
    while (ht[idx].rank != EMPTY) { idx = (idx + 1) & (hdr[HDR_CAP / 4] - 1); }
    ht[idx].left = l; ht[idx].right = r; ht[idx].merged = m; ht[idx].rank = rk;
}
/* model-side lookup: independent of the asm, same table */
static int m_lookup(uint32_t l, uint32_t r, uint32_t *mid, uint32_t *rk)
{
    uint32_t h = (l * 2654435761u) ^ (r * 2246822519u);
    uint32_t idx = h & (hdr[HDR_CAP / 4] - 1);
    for (unsigned n = 0; n < CAP; n++) {
        if (ht[idx].rank == EMPTY) return 0;
        if (ht[idx].left == l && ht[idx].right == r) { *mid = ht[idx].merged; *rk = ht[idx].rank; return 1; }
        idx = (idx + 1) & (hdr[HDR_CAP / 4] - 1);
    }
    return 0;
}
static int model(const unsigned char *b, int len, uint32_t *out, int max_out)
{
    if (len <= 0) return 0;
    uint32_t buf[128];
    int n = len > 128 ? 128 : len;
    for (int i = 0; i < n; i++) buf[i] = b2t[b[i]];
    while (n >= 2) {
        uint32_t best_rank = EMPTY, best_merged = 0;
        int best_pos = -1;
        for (int i = 0; i < n - 1; i++) {
            uint32_t mid, rk;
            if (m_lookup(buf[i], buf[i + 1], &mid, &rk) && rk < best_rank) {
                best_rank = rk; best_merged = mid; best_pos = i;
            }
        }
        if (best_pos < 0) break;
        buf[best_pos] = best_merged;
        for (int j = best_pos + 1; j < n - 1; j++) buf[j] = buf[j + 1];
        n--;
    }
    int em = n < max_out ? n : max_out;
    if (em <= 0) return 0;
    memcpy(out, buf, (size_t)em * 4);
    return em;
}

static int fails, cases;
static void run(const char *tag, const unsigned char *b, int len, int max_out)
{
    memset(out_asm, 0xAB, sizeof out_asm);
    memset(out_model, 0xAB, sizeof out_model);
    int ra = bpe_encode_chunk(st, b, len, out_asm, max_out);
    int rm = model(b, len, out_model, max_out);
    int cmp = (ra == rm) && !memcmp(out_asm, out_model, (size_t)(rm > 0 ? rm : 1) * 4);
    cases++;
    printf("  case %2d %-14s asm ret=%3d model ret=%3d", cases, tag, ra, rm);
    if (!cmp) {
        fails++;
        printf("   MISMATCH tokens: asm[%08x %08x %08x] model[%08x %08x %08x]",
               out_asm[0], out_asm[1], out_asm[2], out_model[0], out_model[1], out_model[2]);
    }
    printf("\n");
}
static void probe(const char *tag, uint32_t l, uint32_t r)
{
    uint32_t res[3] = { 0xDEAD, 0xDEAD, 0xDEAD };
    uint32_t mid_exp = 0, rk_exp = 0;
    int mf = m_lookup(l, r, &mid_exp, &rk_exp);
    probe_merge(st, l, r, res);
    cases++;
    int ok = ((int)res[0] == (mf ? 1 : 0)) && (!mf || (res[1] == mid_exp && res[2] == rk_exp));
    printf("  case %2d %-14s found=%d id=%08x rank=%08x | model=%d id=%08x rank=%08x%s\n",
           cases, tag, res[0], res[1], res[2], mf, mid_exp, rk_exp, ok ? "" : "   MISMATCH");
    if (!ok) fails++;
}

int main(void)
{
    for (int i = 0; i < 256; i++) b2t[i] = (uint32_t)i + 100;   /* 'a'->197, 'b'->198 ... */
    memset(hdr, 0, sizeof hdr);
    hdr[HDR_CAP / 4] = CAP;
    void *pp;                       /* st is a stream *shaped* buffer: only three
                                     * pointer fields exist, at OFF_HDR/OFF_B2T/OFF_HT */
    pp = hdr;  memcpy(st + OFF_HDR, &pp, sizeof pp);
    pp = b2t;  memcpy(st + OFF_B2T, &pp, sizeof pp);
    pp = ht;   memcpy(st + OFF_HT, &pp, sizeof pp);

    /* 1-2: degenerate lengths (the source's signed test) */
    ht_clear();
    run("len=0", (const unsigned char *)"ab", 0, 8);
    run("len<0", (const unsigned char *)"ab", -3, 8);

    /* 3: single byte, nothing to merge */
    ht_clear();
    run("single", (const unsigned char *)"a", 1, 8);

    /* 4: one merge */
    ht_clear(); ht_add(197, 198, 300, 5);
    run("one-merge", (const unsigned char *)"ab", 2, 8);

    /* 5: two-level chain; needs the restart-after-merge rescan */
    ht_clear(); ht_add(197, 198, 300, 5); ht_add(300, 199, 400, 2);
    run("chain-ab+bc", (const unsigned char *)"abc", 3, 8);

    /* 6: lowest rank must win, not the first pair found */
    ht_clear(); ht_add(197, 198, 300, 5); ht_add(198, 199, 301, 1);
    run("rank-order", (const unsigned char *)"abc", 3, 8);

    /* 7: unsigned rank compare vs the 0xFFFFFFFF sentinel */
    ht_clear(); ht_add(197, 198, 300, 0xFFFFFFF0u); ht_add(198, 199, 301, 3);
    run("rank-unsigned", (const unsigned char *)"abc", 3, 8);

    /* 8-9: max_out clamp, including 0 */
    ht_clear();
    run("clamp-2", (const unsigned char *)"abc", 3, 2);
    run("clamp-0", (const unsigned char *)"ab", 2, 0);

    /* 10: 200 bytes -> n clamps to 128 */
    ht_clear();
    { unsigned char big[200]; memset(big, 'a', sizeof big);
      run("clamp-128", big, 200, 256); }

    /* 11: two disjoint merges -> shift path at two different positions */
    ht_clear(); ht_add(197, 198, 300, 10); ht_add(199, 200, 301, 1);
    run("shift-two", (const unsigned char *)"abcd", 4, 8);

    /* 12: left-shift then a merge against the shifted-in neighbour */
    ht_clear(); ht_add(198, 199, 301, 1); ht_add(197, 301, 401, 2);
    run("merge-after-shift", (const unsigned char *)"abc", 3, 8);

    /* 13: ties must keep the earliest position (rk < best, not <=) */
    ht_clear(); ht_add(197, 197, 300, 1);
    run("aa-tie", (const unsigned char *)"aaaa", 4, 8);

    /* 14: a merge stored with the empty sentinel rank is invisible */
    ht_clear(); ht_add(197, 198, 300, EMPTY);
    run("sentinel-rank", (const unsigned char *)"ab", 2, 8);

    /* 15-17: direct lookup probes */
    ht_clear(); ht_add(197, 198, 300, 7); ht_add(199, 200, 301, 9); ht_add(197, 199, 0, EMPTY);
    probe("hit-first", 197, 198);
    probe("hit-second", 199, 200);
    probe("miss", 197, 200);
    probe("miss-sentinel", 197, 199);

    printf("[bpe] %s: %d cases, %d FAIL\n", fails ? "FAIL" : "OK", cases, fails);
    return fails != 0;
}
