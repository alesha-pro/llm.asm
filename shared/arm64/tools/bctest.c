/* Native behavioral test for the arm64 leaves that have no in-guest caller yet:
 *   bpe_encode_chunk, bpe_lookup_merge, has_closing_fence,
 *   z_is_letter_al, z_is_space_al, z_tolower_al
 *
 * Code under test: fn.S, extracted verbatim from 06-zero-app-os/arm64/zapp_llm.S by
 * bctest_gen.py.  Expectations come from C models written from x86 src/zapp_llm.asm;
 * the golden values are the models' output, never hand-typed (rule: a hand-typed
 * expectation makes the test adapt to my mistake instead of to the code's).
 *
 * Runs on the host.  On this machine that is a Cortex-A72 -- real silicon, no emulator,
 * and no dependency on the kernel.S milestone chain for a leaf that has no caller yet.
 */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define CAP 64u   /* the span cases need ~20 slots and the probe has no iteration cap: a full table would spin forever */
#define OFF_HDR 8
#define OFF_B2T 24
#define OFF_HT  56
#define HDR_CAP 76
#define EMPTY   0xFFFFFFFFu

struct slot { uint32_t left, right, merged, rank; };

static struct slot ht[CAP];
static uint32_t b2t[256];
static uint32_t hdr[32];   /* two fields matter: [HDR_CAP/4] and [HDR_VOCAB/4] */
static char st[0x140] __attribute__((aligned(16)));  /* ST_READY lives at 0x120 */
static uint32_t out_asm[256], out_model[256];

extern int bpe_encode_chunk(const void *st, const unsigned char *bytes, int len,
                            uint32_t *out, int max_out);
/* test-only wrapper (appended by bctest_gen.py): res[0]=found res[1]=merged res[2]=rank;
 * the shipped asm returns those three in w0/w1/w2, which C cannot read at once. */
extern int probe_merge(const void *st, uint32_t left, uint32_t right, uint32_t *res);
extern int has_closing_fence(const unsigned char *buf, int len);
extern int z_is_letter_al(unsigned b);
extern int z_is_space_al(unsigned b);
extern unsigned z_tolower_al(unsigned b);

/* ---------------------------------------------------------------- BPE tables ---- */
static void ht_clear(void)
{
    for (unsigned i = 0; i < CAP; i++) { ht[i].left = ht[i].right = ht[i].merged = 0; ht[i].rank = EMPTY; }
}
static void ht_add(uint32_t l, uint32_t r, uint32_t m, uint32_t rk)
{
    uint32_t h = (l * 2654435761u) ^ (r * 2246822519u);
    uint32_t idx = h & (hdr[HDR_CAP / 4] - 1);
    while (ht[idx].rank != EMPTY) idx = (idx + 1) & (hdr[HDR_CAP / 4] - 1);
    ht[idx].left = l; ht[idx].right = r; ht[idx].merged = m; ht[idx].rank = rk;
}
/* model-side lookup: independent C, same table */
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
/* model of src/zapp_llm.asm:1419 */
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
    printf("  case %2d %-18s bpe  asm ret=%3d model ret=%3d", cases, tag, ra, rm);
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
    printf("  case %2d %-18s merg found=%d id=%08x rank=%08x | model=%d id=%08x rank=%08x%s",
           cases, tag, res[0], res[1], res[2], mf, mid_exp, rk_exp, ok ? "" : "   MISMATCH");
    if (!ok) fails++;
    printf("\n");
}

/* ------------------------------------------------------------- fence / chars ---- */
static int m_fence(const unsigned char *b, int len)   /* model of has_closing_fence */
{
    if (len < 12) return 0;
    int s = len > 32 ? len - 32 : 0;
    for (int i = s; i + 2 < len; i++)
        if (b[i] == '`' && b[i + 1] == '`' && b[i + 2] == '`') return 1;
    return 0;
}
static int m_letter(unsigned v)
{
    unsigned lo = v & 0xff;
    return lo >= 0x80 || (lo >= 0x41 && lo <= 0x5a) || (lo >= 0x61 && lo <= 0x7a);
}
static int m_space(unsigned v)
{
    unsigned lo = v & 0xff;
    return lo == 0x20 || lo == 9 || lo == 13 || lo == 10;
}
/* the source compares al and adds to al: the range test sees only the low byte, and the
 * caller's upper bits survive the add untouched */
static unsigned m_tolower(unsigned v)
{
    unsigned lo = v & 0xff;
    return (lo >= 0x41 && lo <= 0x5a) ? v + 32 : v;
}
static void fence(const char *tag, int len, int at)
{
    unsigned char buf[512];
    memset(buf, 'x', sizeof buf);
    if (at >= 0) { buf[at] = buf[at + 1] = buf[at + 2] = '`'; }
    int got = has_closing_fence(buf, len), want = m_fence(buf, len);
    cases++;
    printf("  case %2d %-18s fence len=%3d at=%3d asm=%d model=%d", cases, tag, len, at, got, want);
    if (got != want) { fails++; printf("   MISMATCH"); }
    printf("\n");
}
static void chars(unsigned b)
{
    int la = z_is_letter_al(b), lm = m_letter(b);
    int sa = z_is_space_al(b), sm = m_space(b);
    unsigned ta = z_tolower_al(b), tm = m_tolower(b);
    int ok = la == lm && sa == sm && ta == tm;
    cases++;
    printf("  case %2d %-18s char %08x letter=%d/%d space=%d/%d lower=%08x/%08x%s",
           cases, ok ? "ok" : "FAIL", b, la, lm, sa, sm, ta, tm, ok ? "" : "   MISMATCH");
    if (!ok) fails++;
    printf("\n");
}

/* ----------------------------------------------------------- vocab decoding ---- */
#define OFF_VOFF 32
#define OFF_VLEN 40
#define OFF_VPOOL 48
#define HDR_VOCAB 32
#define HDR_THINK 64                 /* HDR_THINK_START_ID = 0x40 */
#define HDR_BOS   48                 /* HDR_BOS_ID = 0x30 */
#define OFF_READY 0x120              /* ST_READY */
extern int zapp_llm_decode_piece(const void *st, unsigned piece, int max_len, char *out);
extern int bpe_encode_nondigit_span(const void *st, const unsigned char *s, int len,
                                   uint32_t *out, int max_out);
extern int bpe_encode_text(const void *st, const char *text, uint32_t *out, int max_out);

/* merges shared by the span cases.  b2t maps a byte to byte+100, so the pairs below are
 * the token ids of the byte pairs written in the comments.  Several of them exist only so
 * that a chunk boundary becomes *visible*: a merge whose left half is the result of an
 * earlier merge can only fire when both bytes land in the same chunk, which is exactly
 * what the run caps decide. */
static void ht_add_c(char c1, char c2, uint32_t merged, uint32_t rank)
{   /* the table keys are *tokens*, and b2t maps a byte to byte+100, so never type an
     * operand by hand: pass bytes and let this do the arithmetic (rule: no mental math) */
    ht_add((uint32_t)(unsigned char)c1 + 100, (uint32_t)(unsigned char)c2 + 100, merged, rank);
}
static void ht_add_m(uint32_t left_tok, char right, uint32_t merged, uint32_t rank)
{
    ht_add(left_tok, (uint32_t)(unsigned char)right + 100, merged, rank);
}
/* merges shared by the span cases.  Several exist only so that a chunk boundary becomes
 * *visible*: a merge whose left half is the result of an earlier merge can fire only when
 * both operands land in the same chunk, and that is exactly what the run caps decide. */
static void ht_std(void)
{
    ht_clear();
    ht_add_c('x', 'x', 500, 1);
    ht_add_c(' ', ' ', 501, 1);          ht_add_m(501, ' ', 798, 2);
    ht_add_c('\n', '\n', 506, 1);
    ht_add_c(' ', '\n', 530, 1);        ht_add_m(530, '\n', 531, 2);
    ht_add_c('\'', 's', 502, 1);
    ht_add_c('\'', 'l', 503, 1);        ht_add_m(503, 'l', 504, 2);
    ht_add_c('\'', 'r', 510, 1);        ht_add_m(510, 'e', 511, 2);
    ht_add_c('\'', 'v', 512, 1);        ht_add_m(512, 'e', 513, 2);
    ht_add_c('a', 'b', 505, 1);
    ht_add_c('3', 'b', 507, 1);          /* the digit joins a following letter run */
    ht_add_c('!', '\r', 508, 1);        ht_add_m(508, '\n', 509, 2);
    ht_add_c('a', 'a', 700, 1);          ht_add_m(700, 'b', 750, 2);
    ht_add_c('!', '!', 733, 1);          ht_add_m(733, '!', 799, 2);
}

static int m_span(const unsigned char *s, int len, uint32_t *out, int max_out);
static int m_text(const char *t, uint32_t *out, int max_out);
static void span(const char *tag, const unsigned char *s, int max_out)
{
    uint32_t a[1024], m[1024];
    memset(a, 0xAB, sizeof a); memset(m, 0xAB, sizeof m);
    int ra = bpe_encode_nondigit_span(st, s, (int)strlen((const char *)s), a, max_out);
    int rm = m_span(s, (int)strlen((const char *)s), m, max_out);
    int ok = (ra == rm) && !memcmp(a, m, (size_t)(rm > 0 ? rm : 1) * 4);
    cases++;
    printf("  case %2d %-18s span n=%2d asm ret=%3d model ret=%3d", cases, tag,
           (int)strlen((const char *)s), ra, rm);
    if (!ok) {
        fails++;
        printf("   MISMATCH first diff at %d: asm", (int)rm + 1);
        for (int k = 0; k < rm + 2 && k < 64; k++)
            if (a[k] != m[k]) { printf(" [%d]=%08x vs model %08x", k, a[k], m[k]); break; }
        printf("%s", a[0] == m[0] ? "" : "");
    }
    printf("\n");
}

static uint32_t voffs[5];
static uint16_t vlens[5];
static char vpool[] = "HelloWorld!!!ABC.";
static uint32_t vsz = 5;

static unsigned m_letter_b(unsigned v) { unsigned lo = v & 0xff;
    return lo >= 0x80 || (lo >= 0x41 && lo <= 0x5a) || (lo >= 0x61 && lo <= 0x7a); }
static unsigned m_space_b(unsigned v) { unsigned lo = v & 0xff;
    return lo == 0x20 || lo == 9 || lo == 13 || lo == 10; }
static unsigned m_tol(unsigned v) { unsigned lo = v & 0xff;
    return (lo >= 0x41 && lo <= 0x5a) ? lo + 32 : lo; }

/* model of src/zapp_llm.asm:1589 -- cuts a non-digit span into chunks and runs each
 * through the chunk model.  Control flow mirrors the source's chain of tests so that a
 * "cleaner" re-reading cannot silently change a boundary. */
static int m_span(const unsigned char *s, int len, uint32_t *out, int max_out)
{
    int i = 0, total = 0, guard = 0;
    while (i < len && total < max_out) {
        int start = i;
        if (++guard > 100000) { printf("MODEL HANG\n"); break; }
        if (s[i] == 0x27 && i + 1 < len) {           /* 1. contractions */
            unsigned c1 = m_tol(s[i + 1]), c2 = (i + 2 < len) ? m_tol(s[i + 2]) : 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { i += 2; goto emit; }
            if ((c1 == 'r' || c1 == 'v') && c2 == 'e') { i += 3; goto emit; }
            if (c1 == 'l' && c2 == 'l') { i += 3; goto emit; }
        }
        if (m_letter_b(s[i])) goto letter_run;        /* 2. letter run */
        if (s[i] != 13 && s[i] != 10 && i + 1 < len && m_letter_b(s[i + 1])) {
            i++; goto letter_run;                     /* 3. joined by one leading byte */
        }
        if (s[i] == ' ') {                            /* 4. punctuation run */
            if (i + 1 >= len) goto space_run;
            if (m_space_b(s[i + 1]) || m_letter_b(s[i + 1])) goto space_run;
            i++;
        } else if (m_space_b(s[i]) || m_letter_b(s[i])) {
            goto space_run;
        }
        while (i < len && (i - start) < 56 && !m_space_b(s[i]) && !m_letter_b(s[i])) i++;
        while (i < len && (i - start) < 60 && (s[i] == 13 || s[i] == 10)) i++;
        goto emit;
    space_run:                                        /* 5. space run */
        if (!m_space_b(s[i])) { i++; goto emit; }
        {
            int j = i, last_nl = -1;
            while (j < len && (j - start) < 60 && m_space_b(s[j])) {
                if (s[j] == 13 || s[j] == 10) last_nl = j;
                j++;
            }
            if (last_nl >= 0) i = last_nl + 1;
            else if (j < len && (j - start) > 1) i = j - 1;
            else i = j;
        }
        goto emit;
    letter_run:
        while (i < len && (i - start) < 60 && m_letter_b(s[i])) i++;
    emit:
        total += model(s + start, i - start, out + total, max_out - total);
    }
    return total;
}

static int m_decode(unsigned piece, int max_len, char *out)
{
    if (piece >= vsz) return 0;                     /* the source compares unsigned */
    if (max_len <= 1) return 0;                     /* no room for the NUL */
    unsigned n = vlens[piece];
    if (n > (unsigned)(max_len - 1)) n = (unsigned)(max_len - 1);
    memcpy(out, vpool + voffs[piece], n);
    out[n] = 0;
    return (int)n;
}
static void dec(const char *tag, unsigned piece, int max_len)
{
    char a[64], m[64];
    memset(a, 0xAB, sizeof a); memset(m, 0xAB, sizeof m);
    int ra = zapp_llm_decode_piece(st, piece, max_len, a);
    int rm = m_decode(piece, max_len, m);
    int ok = (ra == rm) && !memcmp(a, m, sizeof a);
    cases++;
    printf("  case %2d %-18s dec piece=%u max=%4d asm=%2d[\"%s\"] model=%2d[\"%s\"]",
           cases, tag, piece, max_len, ra, ra ? a : "", rm, rm ? m : "");
    if (!ok) { fails++; printf("   MISMATCH"); }
    printf("\n");
}

/* ----------------------------------------------------------- text dispatcher ---- */
static uint32_t think_id = 321;
static int llm_strncmp_c(const char *a, const char *b, unsigned n)
{
    for (unsigned k = 0; k < n; k++)
        if ((unsigned char)a[k] != (unsigned char)b[k])
            return (unsigned char)a[k] - (unsigned char)b[k];
    return 0;
}
/* model of src/zapp_llm.asm:1840: "<think>" is a token, <=3 digits are a chunk, and
 * anything else is one non-digit span (spaces and newlines are that span's business) */
static int m_text(const char *t, uint32_t *out, int max_out)
{
    int len = (int)strlen(t), i = 0, total = 0, guard = 0;
    while (i < len && total < max_out) {
        if (++guard > 100000) { printf("MODEL HANG\n"); break; }
        if (i + 7 <= len && llm_strncmp_c(t + i, "<think>", 7) == 0) {
            out[total++] = think_id; i += 7; continue;
        }
        if (t[i] >= '0' && t[i] <= '9') {
            int start = i;
            while (i < len && (i - start) < 3 && t[i] >= '0' && t[i] <= '9') i++;
            total += model((const unsigned char *)t + start, i - start, out + total, max_out - total);
            continue;
        }
        int start = i;
        while (i < len) {
            if (t[i] >= '0' && t[i] <= '9') break;
            if (i + 7 <= len && llm_strncmp_c(t + i, "<think>", 7) == 0) break;
            i++;
        }
        total += m_span((const unsigned char *)t + start, i - start, out + total, max_out - total);
    }
    return total;
}
static void text(const char *tag, const char *t, int max_out)
{
    uint32_t a[1024], m[1024];
    memset(a, 0xAB, sizeof a); memset(m, 0xAB, sizeof m);
    int ra = bpe_encode_text(st, t, a, max_out);
    int rm = m_text(t, m, max_out);
    int ok = (ra == rm) && !memcmp(a, m, (size_t)(rm > 0 ? rm : 1) * 4);
    cases++;
    printf("  case %2d %-18s text asm ret=%3d model ret=%3d", cases, tag, ra, rm);
    if (!ok) {
        fails++;
        printf("   MISMATCH");
        for (int k = 0; k < (rm > 0 ? rm : 1); k++)
            if (a[k] != m[k]) { printf(" first diff [%d]=%08x vs %08x", k, a[k], m[k]); break; }
    }
    printf("\n");
}

/* ----------------------------------------------------------------- RoPE head ---- */
/* model of src/zapp_llm.asm:863: the permute form, read from a copy exactly like the asm
 * reads a whole 16-byte block before it stores */
static void m_rope(float *v, const float *c, const float *s, int hd)
{
    float tmp[1024];
    memcpy(tmp, v, (size_t)hd * sizeof(float));
    for (int i = 0; i < hd; i++) {
        /* the asm's FMUL rounds the sin product and its FMLA keeps the cos product
         * unrounded, so the model has to say the same or the bits drift */
        float t = tmp[i ^ 1] * s[i];
        v[i] = __builtin_fmaf(tmp[i], c[i], t);     /* swap is within a 4-float lane */
    }
}
extern void apply_rope_head_avx2(float *vec, const float *cos2, const float *sin2, int hd);
static void rope(const char *tag, int hd)
{
    static float x[1024], a[1024], b[1024], cx[1024], sx[1024];
    for (int i = 0; i < hd; i++) {
        x[i]  = (float)i * 0.125f - 1.0f;
        cx[i] = 1.0f + (float)i * 0.01f;
        sx[i] = -0.5f + (float)i * 0.02f;
    }
    memcpy(a, x, sizeof x); memcpy(b, x, sizeof x);
    apply_rope_head_avx2(a, cx, sx, hd);
    m_rope(b, cx, sx, hd);
    int bad = 0, first = -1;
    for (int i = 0; i < hd; i++) if (a[i] != b[i]) { bad++; if (first < 0) first = i; }
    cases++;
    printf("  case %2d %-18s rope hd=%3d", cases, tag, hd);
    if (bad) { fails++; printf("   MISMATCH %d/%d floats, first at %d: asm %g model %g",
                               bad, hd, first, a[first], b[first]); }
    printf("\n");
}

/* ------------------------------------------------------------- tokenizer entry ---- */
extern int zapp_llm_tokenize_raw(const void *st, const char *raw, uint32_t *out, int max_ids);
static uint32_t bos_id = 2;
static int m_tokenize(const char *t, uint32_t *out, int max_ids)
{
    if (!st[OFF_READY] || max_ids <= 0) return 0;
    out[0] = bos_id;
    int n = m_text(t, out + 1, max_ids - 1);
    return n + 1;
}
static void tok(const char *tag, const char *t, int max_ids)
{
    uint32_t a[1024], m[1024];
    memset(a, 0xAB, sizeof a); memset(m, 0xAB, sizeof m);
    int ra = zapp_llm_tokenize_raw(st, t, a, max_ids);
    int rm = m_tokenize(t, m, max_ids);
    int ok = (ra == rm) && !memcmp(a, m, (size_t)(rm > 0 ? rm : 1) * 4);
    cases++;
    printf("  case %2d %-18s tokenize asm ret=%3d model ret=%3d", cases, tag, ra, rm);
    if (!ok) {
        fails++;
        printf("   MISMATCH");
        for (int k = 0; k < (rm > 0 ? rm : 1); k++)
            if (a[k] != m[k]) { printf(" first diff [%d]=%08x vs %08x", k, a[k], m[k]); break; }
    }
    printf("\n");
}

/* ------------------------------------------------------------------ hv_expf ---- */
extern float hv_expf(float x);
static double INV_LN2 = 1.4426950408889634, LN2 = 0.6931471805599453;
/* model of src/zapp_llm.asm:196, written from the same decimal literals */
static float m_expf(float x)
{
    if (!(x >= -88.0f)) return 0.0f;          /* the asm's fcmp/b.mi: NaN lands here too */
    if (x > 88.0f) x = 88.0f;                 /* fmin */
    double dx = (double)x;
    double t = dx * INV_LN2;
    t += (dx >= 0.0) ? 0.5 : -0.5;
    long k = (long)t;                         /* fcvtzs: toward zero */
    double r = dx - (double)k * LN2;
    double acc = 0.00138888888888888889;
    acc = acc * r + 0.00833333333333333333;
    acc = acc * r + 0.04166666666666666667;
    acc = acc * r + 0.16666666666666666667;
    acc = acc * r + 0.5;
    acc = acc * r + 1.0;
    acc = acc * r + 1.0;
    uint64_t bits = (uint64_t)(k + 1023) << 52;
    double scale; memcpy(&scale, &bits, sizeof scale);
    return (float)(acc * scale);
}
static int expf_ulps(float a, float b)
{
    if (a == b) return 0;
    int32_t ia, ib; memcpy(&ia, &a, 4); memcpy(&ib, &b, 4);
    if ((ia < 0) != (ib < 0) && (ia | ib) != 0) return 1000000;
    return (ia > ib) ? ia - ib : ib - ia;
}
static void ex(const char *tag, float x)
{
    float a = hv_expf(x), m = m_expf(x), lib = expf(x);
    int ok = (a == m) || (isnan(a) && isnan(m));
    cases++;
    printf("  case %2d %-16s expf(% .6g) asm=%-14.6g model=%-14.6g libm=%-14.6g ulp(libm)=%d",
           cases, tag, (double)x, (double)a, (double)m, (double)lib, expf_ulps(a, lib));
    if (!ok) { fails++; printf("   MISMATCH asm != model"); }
    printf("\n");
}

/* ----------------------------------------------------------------- rmsnorm ---- */
extern void rmsnorm(float *out, const float *x, const float *w, int n, float eps);
/* integer LCG: the float version overflows after three steps (1.4e13 * 1.1e9 ... inf),
 * which is how the first run produced NaN in both the asm and the model and then compared
 * unequal because NaN != NaN */
static unsigned g_rn_s = 12345u;
static float g_rn_rand(void) { g_rn_s = g_rn_s * 1664525u + 1013904223u;
                               return (float)(g_rn_s >> 8) * (1.0f / 16777216.0f) - 0.5f; }
/* model of src/zapp_llm.asm:797, written from the x86's own accumulator split */
static void m_rmsnorm(float *out, const float *x, const float *w, int n, float eps)
{
    float A[4][8];
    for (int k = 0; k < 4; k++) for (int j = 0; j < 8; j++) A[k][j] = 0.0f;
    for (int b = 0; b < n; b += 32)
        for (int k = 0; k < 4; k++)
            for (int j = 0; j < 8; j++) {
                float v = x[b + 8 * k + j];
                /* the x86 is vfmadd231ps and the A64 is fmla: ONE rounding for v*v + acc.
                 * A plain `A += v*v` under -ffp-contract=off rounds twice, which agrees
                 * whenever the accumulator is still zero (single-block inputs) and drifts
                 * by 1 ulp once it is not -- that is exactly the ragged-65 mismatch. */
                A[k][j] = fmaf(v, v, A[k][j]);
            }
    float S1[8], S3[8], Y5[8], t[4];
    for (int j = 0; j < 8; j++) { S1[j] = A[0][j] + A[1][j]; S3[j] = A[2][j] + A[3][j];
                                  Y5[j] = S1[j] + S3[j]; }
    for (int j = 0; j < 4; j++) t[j] = Y5[j] + Y5[j + 4];
    float sum  = (t[0] + t[1]) + (t[2] + t[3]);
    float mean = sum / (float)n;
    float inv  = 1.0f / sqrtf(mean + eps);
    for (int i = 0; i < n; i++) out[i] = (x[i] * inv) * w[i];
}
static float RN_CAP_F = 160.0f;
static void rn_case(const char *tag, int n, float eps, float xs, float ws)
{
    static float x[256] __attribute__((aligned(16)));
    static float w[256] __attribute__((aligned(16)));
    static float a[256] __attribute__((aligned(16)));
    static float b[256] __attribute__((aligned(16)));
    g_rn_s = 12345u + (unsigned)n * 7919u;
    if (xs == 0.0f) {                    /* log-uniform 1e-6 .. 1e6, sign alternating */
        for (int i = 0; i < 160; i++) {
            float r = g_rn_rand() + 0.5f;               /* [0,1) */
            x[i] = powf(10.0f, -6.0f + 12.0f * r) * ((i & 1) ? -1.0f : 1.0f);
            w[i] = g_rn_rand() * ws;
        }
    } else if (xs > 1000.0f) {          /* per-block magnitude walk, 1e-3 .. 1e3 */
        for (int i = 0; i < 160; i++) {
            float r = g_rn_rand() + 0.5f;
            int blk = i / 32;
            x[i] = powf(10.0f, (float)(blk * 3 - 3)) * (0.5f + r);
            w[i] = g_rn_rand() * ws;
        }
    } else {
        for (int i = 0; i < 160; i++) { x[i] = g_rn_rand() * xs; w[i] = g_rn_rand() * ws; }
    }
    rmsnorm(a, x, w, n, eps);
    m_rmsnorm(b, x, w, n, eps);
    int bad = 0, first = -1;
    for (int i = 0; i < n; i++)
        if (!(a[i] == b[i]) && !(isnan(a[i]) && isnan(b[i]))) { if (first < 0) first = i; bad++; }
    cases++;
    printf("  case %2d %-14s n=%-5d eps=%-8g scale x*%-6g w*%-6g -> %s",
           cases, tag, n, (double)eps, (double)xs, (double)ws,
           bad ? "MISMATCH" : "ok");
    if (bad) { fails++; printf("  (%d bad, first at %d: asm=%.9g model=%.9g)",
                               bad, first, (double)a[first], (double)b[first]); }
    printf("\n");
}

/* Bit-exact float equality that tolerates NaN.  The NaN trap has now been hit twice in
 * this harness (rmsnorm cases, then the gemm/matmul cases): a Q8_0 scale is two
 * arbitrary bytes and ~1/2048 decode to a NaN half, and `!=` on NaN is always true, so a
 * plain compare reports agreement as mismatch.  Mechanised here so the third test does
 * not have to remember it (retro #464, re-hit in round 98). */
static int feq(float a, float b) { return (a == b) || (isnan(a) && isnan(b)); }

/* ------------------------------------------------- GEMM micro-kernels ---- */
extern void micro_4x24(const float *w, const float *x, float *cbuf);
extern void micro_4x16(const float *w, const float *x, float *cbuf);
extern void micro_4x8(const float *w, const float *x, float *cbuf);
#define MK_ROW 96                     /* cbuf row stride in floats (384 bytes / 4) */
/* model of src/zapp_llm.asm:3602/:3685 -- in-place accumulate, k in order, one
 * fmaf per step so the rounding path mirrors vfmadd231ps / fmla (retro #451) */
static void m_micro(int cols, const float *w, const float *x, float *cbuf)
{
    for (int r = 0; r < 4; r++)
        for (int b = 0; b < cols; b++) {
            float acc = cbuf[r * MK_ROW + b];
            for (int k = 0; k < 256; k++)
                acc = fmaf(w[r * 256 + k], x[k * cols + b], acc);
            cbuf[r * MK_ROW + b] = acc;
        }
}
static unsigned g_mk_s = 777u;
static float g_mk_rand(float lo, float hi)
{
    g_mk_s = g_mk_s * 1664525u + 1013904223u;
    return lo + (hi - lo) * ((float)(g_mk_s >> 8) * (1.0f / 16777216.0f));
}
static void mk_case(const char *tag, int cols, float lo, float hi, int zero_init)
{
    static float w[4 * 256] __attribute__((aligned(16)));
    static float x[256 * 24] __attribute__((aligned(16)));
    static float ca[4 * MK_ROW] __attribute__((aligned(16)));
    static float cb[4 * MK_ROW] __attribute__((aligned(16)));
    g_mk_s = 777u + (unsigned)cols;
    for (int i = 0; i < 4 * 256; i++) w[i] = g_mk_rand(lo, hi);
    for (int i = 0; i < 256 * cols; i++) x[i] = g_mk_rand(lo, hi);
    for (int i = 0; i < 4 * MK_ROW; i++) { ca[i] = cb[i] = zero_init ? 0.0f : g_mk_rand(-2.0f, 2.0f); }
    if (cols == 24)      micro_4x24(w, x, ca);
    else if (cols == 16) micro_4x16(w, x, ca);
    else                 micro_4x8(w, x, ca);
    m_micro(cols, w, x, cb);
    int bad = 0, first = -1;
    for (int r = 0; r < 4; r++)
        for (int b = 0; b < cols; b++)
            if (ca[r * MK_ROW + b] != cb[r * MK_ROW + b]) {
                if (first < 0) first = r * MK_ROW + b;
                bad++;
            }
    cases++;
    printf("  case %2d %-16s cols=%d range[%g,%g] init=%s -> %s",
           cases, tag, cols, (double)lo, (double)hi, zero_init ? "zero" : "nonzero",
           bad ? "MISMATCH" : "ok");
    if (bad) { fails++; printf("  (%d bad, first at %d: asm=%.9g model=%.9g)",
                               bad, first, (double)ca[first], (double)cb[first]); }
    printf("\n");
}

/* ------------------------------------------- gemm_4rows_blk + micro_4x8 ---- */
extern void micro_4x8(const float *w, const float *x, float *cbuf);
extern void gemm_4rows_blk(const void *blk, long stride, const float *xpack,
                           int bpad, float *wbuf, float *cbuf);
/* Q8_0 block: 2-byte half-float scale + 32 int8, 34 bytes total (BLOCK_Q8_0_SIZE).
 * _Float16 exists on this aarch64 host, so the half decode is a bit reinterpret,
 * not a hand-rolled exponent walk. */
/* External on purpose: the ported dequant_8blocks_q8_0_avx2 (shared/arm64/matmul.S
 * helper) does `bl h2f` for the f16 scale decode, and the harness only extracts from
 * zapp_llm.S, so this definition is what resolves that reference.  Both the asm side
 * and the model side then use the SAME conversion, which is what the orchestration test
 * wants: a difference in the half decode cannot hide a difference in row routing. */
float h2f(uint16_t bits) { _Float16 h; memcpy(&h, &bits, 2); return (float)h; }
static void m_dequant8(const uint8_t *blk, float *dst, int nb)
{
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = blk + b * 34;
        float s = h2f((uint16_t)(p[0] | (p[1] << 8)));
        for (int j = 0; j < 32; j++) dst[b * 32 + j] = (float)(int8_t)p[2 + j] * s;
    }
}
static void m_gemm4(const uint8_t *blk, long stride, const float *xpack, int bpad,
                    float *wbuf, float *cbuf)
{
    for (int r = 0; r < 4; r++) m_dequant8(blk + r * stride, wbuf + r * 256, 8);
    int b0 = 0;
    while (b0 < bpad) {
        int rem = bpad - b0;
        const float *xp = xpack + (long)b0 * 256;      /* b0 * 1024 bytes */
        float *tile = (float *)((char *)cbuf + b0 * 4);
        if (rem >= 24)      { m_micro(24, wbuf, xp, tile); b0 += 24; }
        else if (rem == 16) { m_micro(16, wbuf, xp, tile); b0 += 16; }
        else                { m_micro(8,  wbuf, xp, tile); b0 += 8; }
    }
}
static uint8_t g_blk[4 * 320];
static float g_wbuf_a[4 * 256], g_wbuf_b[4 * 256];
static float g_cb_a[4 * MK_ROW], g_cb_b[4 * MK_ROW];
static float g_xp[16384] __attribute__((aligned(16)));
static void g4_case(const char *tag, int bpad, long stride, float lo, float hi)
{
    g_mk_s = 4242u + (unsigned)bpad;
    for (int i = 0; i < (int)(4 * stride); i++) g_blk[i] = (uint8_t)g_mk_rand(0, 255);
    for (int i = 0; i < (int)(16384); i++) g_xp[i] = g_mk_rand(lo, hi);
    for (int i = 0; i < 4 * MK_ROW; i++)
        g_cb_a[i] = g_cb_b[i] = g_mk_rand(-2.0f, 2.0f);
    gemm_4rows_blk(g_blk, stride, g_xp, bpad, g_wbuf_a, g_cb_a);
    m_gemm4(g_blk, stride, g_xp, bpad, g_wbuf_b, g_cb_b);
    /* NaN-aware: two random bytes are a perfectly legal half-float scale and ~1/2048 of
     * them are NaN, which then propagates through the whole row.  `!=` on NaN is always
     * true, so a plain compare would call agreement a mismatch (this is what the first
     * run of g4-pad16 did: 48 "bad" entries that were all NaN == NaN). */
    int bad = 0, first = -1;
    for (int i = 0; i < 4 * 256; i++)
        if (!feq(g_wbuf_a[i], g_wbuf_b[i])) { if (first < 0) first = i; bad++; }
    for (int i = 0; i < 4 * MK_ROW; i++)
        if (!feq(g_cb_a[i], g_cb_b[i])) { if (first < 0) first = 4*256 + i; bad++; }
    cases++;
    printf("  case %2d %-14s bpad=%-3d stride=%ld range[%g,%g] -> %s",
           cases, tag, bpad, stride, (double)lo, (double)hi, bad ? "MISMATCH" : "ok");
    if (bad) { fails++; printf("  (%d bad, first at %d)", bad, first); }
    printf("\n");
}

/* -------------------------------------------- prefill_attn_worker (stubbed) --
 * The worker is an orchestrator: it computes slot -> (b, kvh, pos, q_group, rcos,
 * rsin) and calls three already-ported helpers.  Testing the orchestration against
 * the REAL helpers would drag dot_f32_avx2 / saxpy_f32_avx2 / fast_expf_scalar (all in
 * shared/arm64/math.S) into a harness that only extracts from zapp_llm.S, and it would
 * re-test math that m4s/m4r already certified.  So the three callees are stubs whose
 * signatures are copied from the ported functions' own contract comments -- the C
 * compiler then enforces the register assignment, which is exactly what the positional
 * mapping rule (#291) is about. */
extern void prefill_attn_worker(int tid, int nthreads, const void *job);
typedef struct { float *bq, *bxb, *rcos, *rsin, *k, *v;
                 int p0, b, dim; float inv_sqrt; } PAttJob;   /* PATT_SIZE = 0x40 */
typedef struct { const void *a0, *a1, *a2; long a3, a4; float f6; } PawRec;
static PawRec g_rope[512], g_fa[512], g_nz[512];
static int g_nrope, g_nfa, g_nnz;
static float g_slot_o[8 * 128];
/* apply_rope_head_avx2 is NOT stubbed: the real port is already extracted (the rope_*
 * mutations anchor inside it), so a stub would be a multiple definition.  Instead the
 * model calls the SAME real helper on a copy of the q buffer, which isolates the
 * worker's pointer arithmetic (q_group base, h*512 head stride, pos*512 rope row)
 * without re-modelling the permute. */
extern void apply_rope_head_avx2(float *vec, const float *cos2, const float *sin2, int hd);
void flash_attn_8heads_range(float *q, float *k, float *v, int t0, int t1,
                             void *slot, float inv_sqrt)
{
    g_fa[g_nfa++] = (PawRec){q, k, v, t0, t1, inv_sqrt};
    float *o = (float *)((char *)slot + 64);          /* AttnPartialSlot.o @64 */
    for (int i = 0; i < 8 * 128; i++) o[i] = g_slot_o[i] + (float)t1;
}
void normalize_slot_to_out(void *slot, float *dst)
{
    g_nz[g_nnz++] = (PawRec){slot, dst, 0, 0, 0, 0};
    const float *o = (const float *)((char *)slot + 64);
    for (int i = 0; i < 8 * 128; i++) dst[i] = o[i];
}
#define KVH_STRIDE_FLOATS (3584 * 128 * 2 / 4)   /* ZAPP_MAX_SEQ*128*2 bytes / 4 */
static float g_bq[3 * 2048], g_bq2[3 * 2048], g_bxb[3 * 2048];
static float g_rcos[1024], g_rsin[1024];
static float g_kbuf[KVH_STRIDE_FLOATS + 512], g_vbuf[KVH_STRIDE_FLOATS + 512];
static PAttJob g_paj;
static void paw_model(int tid, int nthreads)
{
    int total = g_paj.b * 2;
    for (int idx = tid; idx < total; idx += nthreads) {
        int b = idx >> 1, kvh = idx & 1, pos = g_paj.p0 + b;
        long off = (long)b * g_paj.dim + (long)kvh * 1024;
        /* the worker's q_group points into g_bq (that is what it passes to the stub);
         * the RoPE side-effect check runs on the g_bq2 copy, so the two pointers must
         * not be confused -- sharing one variable made every fa record differ by the
         * buffer distance. */
        float *qg = g_bq + off, *qm = g_bq2 + off;
        float *rc = g_paj.rcos + pos * 128, *rs = g_paj.rsin + pos * 128;
        for (int h = 0; h < 8; h++)
            apply_rope_head_avx2(qm + h * 128, rc, rs, 128);
        g_fa[g_nfa++] = (PawRec){qg, g_kbuf + kvh * KVH_STRIDE_FLOATS,
                                 g_vbuf + kvh * KVH_STRIDE_FLOATS, 0, pos + 1,
                                 g_paj.inv_sqrt};
        g_nz[g_nnz++] = (PawRec){0, g_paj.bxb + off, 0, 0, 0, 0};
    }
}
static void paw_case(const char *tag, int tid, int nthreads)
{
    g_nrope = g_nfa = g_nnz = 0;
    g_paj.bq = g_bq; g_paj.bxb = g_bxb; g_paj.rcos = g_rcos; g_paj.rsin = g_rsin;
    g_paj.k = g_kbuf; g_paj.v = g_vbuf;
    g_paj.p0 = 5; g_paj.b = 3; g_paj.dim = 2048; g_paj.inv_sqrt = 0.0883883f;
    for (int i = 0; i < 8 * 128; i++) g_slot_o[i] = (float)i;
    for (int i = 0; i < 3 * 2048; i++) {
        float v = 0.25f * (float)((i % 97) - 48);
        g_bq[i] = g_bq2[i] = v;
    }
    /* cos/sin vary by position so a wrong pos shows up as wrong values */
    for (int p = 0; p < 8; p++)
        for (int i = 0; i < 128; i++) {
            g_rcos[p * 128 + i] = 1.0f + 0.001f * (float)p;
            g_rsin[p * 128 + i] = 0.5f + 0.002f * (float)p;
        }
    prefill_attn_worker(tid, nthreads, &g_paj);
    paw_model(tid, nthreads);
    int bad = 0, first = -1;
    if (g_nrope != 0) { /* rope recorded below via pointer compare */ }
    int nf = g_nfa, nn = g_nnz;
    int half_f = nf / 2, half_n = nn / 2;
    for (int i = 0; i < 3 * 2048; i++)          /* the RoPE'd q buffers must match */
        if (g_bq[i] != g_bq2[i]) { if (first < 0) first = 3000 + i; bad++; }
    for (int i = 0; i < half_f; i++)
        if (g_fa[i].a0 != g_fa[half_f + i].a0 || g_fa[i].a1 != g_fa[half_f + i].a1 ||
            g_fa[i].a2 != g_fa[half_f + i].a2 || g_fa[i].a3 != g_fa[half_f + i].a3 ||
            g_fa[i].a4 != g_fa[half_f + i].a4 || g_fa[i].f6 != g_fa[half_f + i].f6) {
            if (first < 0) first = 1000 + i; bad++; }
    for (int i = 0; i < half_n; i++)
        if (g_nz[i].a1 != g_nz[half_n + i].a1) { if (first < 0) first = 2000 + i; bad++; }
    cases++;
    printf("  case %2d %-14s tid=%d nthr=%d -> fa=%d nz=%d %s",
           cases, tag, tid, nthreads, half_f, half_n, bad ? "MISMATCH" : "ok");
    if (bad) { fails++; printf("  (%d bad, first at %d)", bad, first); }
    printf("\n");
}

/* -------------------------------------- prefill_matmul_worker (real gemm) ----
 * Same resolution as apply_rope_head_avx2 in the prefill_attn_worker test: the worker's
 * only callee, gemm_4rows_blk, is ALREADY extracted (last round's g4_* cases anchor in
 * it, and its micro-kernel + dequant chain comes with it), so a C stub would be a
 * multiple definition.  Instead the model calls the SAME real helper on its own buffers:
 * the cbuf contents are then produced by identical code, and comparing the stored output
 * isolates the worker's orchestration -- group split, block walk, weight advance, store
 * mode -- from the GEMM arithmetic that m92 already certified. */
extern void prefill_matmul_worker(int tid, int nthreads, const void *job);
extern void gemm_4rows_blk(const void *blk, long stride, const float *xpack,
                           int bpad, float *wbuf, float *cbuf);
typedef struct { const void *w, *xpack, *out; int b, bpad, rows, nb, add_res; } PMMJob;
#define PMW_ROWS 16
#define PMW_NB   2
#define PMW_BPAD 24
#define PMW_B    20
static uint8_t g_pmw[PMW_ROWS * (PMW_NB * 8 * 34) + 64];
static float g_pmx[PMW_NB * (PMW_BPAD * 256)] __attribute__((aligned(16)));
static float g_out_a[PMW_B * PMW_ROWS], g_out_b[PMW_B * PMW_ROWS];
static float g_wbuf[1024], g_cb[8 * 96];
static PMMJob g_pmm;
static int g_g0, g_g1;
static void pmw_model(int tid, int nthreads)
{
    int groups = g_pmm.rows >> 3;
    g_g0 = groups * tid / nthreads;
    g_g1 = groups * (tid + 1) / nthreads;
    long row_stride = (long)g_pmm.nb * 8 * 34;
    long xblk = (long)g_pmm.bpad << 10;
    long ostride = (long)g_pmm.rows << 2;
    for (int g = g_g0; g < g_g1; g++) {
        for (int r = 0; r < 8; r++) memset(&g_cb[r * 96], 0, g_pmm.bpad * 4);
        const uint8_t *w = g_pmm.w + (long)(g << 3) * row_stride;
        /* xpack_blk_stride is a BYTE stride (the x86 adds it to a pointer), and xp is a
         * float*, so `xp += xblk` would advance 4x too far -- walk it as char* instead. */
        const char *xpc = (const char *)g_pmm.xpack;
        for (int blk = 0; blk < g_pmm.nb; blk++) {
            const float *xp = (const float *)xpc;
            gemm_4rows_blk(w, row_stride, xp, g_pmm.bpad, g_wbuf, g_cb);
            gemm_4rows_blk(w + 4 * row_stride, row_stride, xp, g_pmm.bpad,
                           g_wbuf, g_cb + 4 * 96);
            w += 8 * 34; xpc += xblk;   /* both advances: the x86 does `add r13, 272`
                                           and `add r15, blk_stride` per block */
        }
        for (int b = 0; b < g_pmm.b; b++)
            for (int r = 0; r < 8; r++) {
                float v = g_cb[r * 96 + b];
                float *o = &g_out_b[b * g_pmm.rows + (g << 3) + r];
                if (g_pmm.add_res) *o += v; else *o = v;
            }
    }
}
static void pmw_case(const char *tag, int tid, int nthreads, int add_res)
{
    g_pmm.w = g_pmw; g_pmm.xpack = g_pmx; g_pmm.out = g_out_a;
    g_pmm.b = PMW_B; g_pmm.bpad = PMW_BPAD; g_pmm.rows = PMW_ROWS;
    g_pmm.nb = PMW_NB; g_pmm.add_res = add_res;
    for (int i = 0; i < (int)sizeof g_pmw; i++) g_pmw[i] = (uint8_t)(i * 7 + 3);
    for (int i = 0; i < (int)(PMW_NB * PMW_BPAD * 256); i++)
        g_pmx[i] = 0.25f * (float)((i % 23) - 11);   /* varied: a skipped block must
                                                        show up as a different sum */
    for (int i = 0; i < PMW_B * PMW_ROWS; i++)
        g_out_a[i] = g_out_b[i] = add_res ? 1.0f : 0.0f;
    prefill_matmul_worker(tid, nthreads, &g_pmm);
    pmw_model(tid, nthreads);
    /* NaN-aware, same rule as g4_case (retro #464): the Q8_0 scale is two arbitrary
     * bytes and ~1/2048 of them decode to a NaN half, which then propagates through the
     * whole row -- `!=` on NaN is always true, so a plain compare reports agreement as
     * mismatch.  This is the second time that trap has been hit in this harness. */
    int bad = 0, first = -1;
    for (int i = 0; i < PMW_B * PMW_ROWS; i++)
        if (!feq(g_out_a[i], g_out_b[i])) { if (first < 0) first = i; bad++; }
    cases++;
    printf("  case %2d %-13s tid=%d nthr=%d add=%d g=[%d,%d) out=%s",
           cases, tag, tid, nthreads, add_res, g_g0, g_g1, bad ? "MISMATCH" : "ok");
    if (bad) { fails++; printf("  (%d bad, first at %d)", bad, first); }
    printf("\n");
}

/* ------------------------------------- prefill_gate_up_pack_worker ----------
 * The fused SwiGLU is modelled with the SAME constants and the SAME operation order as
 * the ported FAST_EXP8_PS: every fused step in the asm (fmla / fmls) becomes an explicit
 * fmaf here, because -ffp-contract=off would otherwise split it into two roundings
 * (retro #451).  The clamp uses C's fmaxf/fminf, whose NaN rule ("return the other
 * operand") matches the hardware FMAX/FMIN and the x86 VMAXPS/VMINPS. */
extern void prefill_gate_up_pack_worker(int tid, int nthreads, const void *job);
typedef struct { const void *wg, *wu, *xin, *xout; int b, bpad, ffn_dim, nb; } PGUJob;
/* noinline on purpose: gcc 14.2 at -O1 miscompiles this function once it is inlined
 * into pgu_model (the same source at -O0, -O2, or -O1 with noinline all agree; only
 * -O1-with-inlining returns a different value for the same inputs).  The asm side is
 * verified correct by the standalone probe, so the model is the one that has to stay
 * out of line.  Root cause not chased further -- the harness only needs a reference. */
static __attribute__((noinline)) float pgu_exp(float x)
{
    x = fmaxf(x, -88.0f);
    x = fminf(x, 88.0f);
    float k = rintf(x * 1.4426950408889634f);       /* frintn: nearest, ties to even */
    float r = fmaf(-k, 0.693359375f, x);            /* fmls: one rounding */
    r = fmaf(-k, -2.12194440e-4f, r);
    float poly = 1.9875691500e-4f;
    poly = fmaf(poly, r, 1.3981999507e-3f);
    poly = fmaf(poly, r, 8.3334519073e-3f);
    poly = fmaf(poly, r, 4.1665795894e-2f);
    poly = fmaf(poly, r, 1.6666665459e-1f);
    poly = fmaf(poly, r, 5.0000001201e-1f);
    float rr = r * r;
    poly = fmaf(poly, rr, r + 1.0f);   /* P*r*r + (r+1): (r+1) is the ADDEND */
    uint32_t sb = ((uint32_t)(int)k + 127u) << 23;  /* fcvtzs + add + shl */
    float scale; memcpy(&scale, &sb, 4);
    return poly * scale;
}
/* Two configurations: the small one exercises NB=2 / B_PAD=24 / a real batch, and the
 * wide one (FFN_DIM 256) is what gives `kin_base = r & 255` something to mask -- with
 * FFN_DIM 16 every r is below 128, so a wrong mask width is invisible (the pgu_kin_base
 * mutation survived the first version of this suite).  Buffers are sized for the widest. */
#define PGU_FFN 256
#define PGU_NB  2
#define PGU_BPAD 24
#define PGU_B   20
/* gate and up are TWO separate FFN-row tensors (x86 src:5410/5413 points them at
 * layer 6 and layer 7 of the weight blob), so the buffer must hold both -- pointing
 * wu into the middle of a single-tensor array makes the worker read past the end. */
static uint8_t g_pgw[2 * PGU_FFN * (PGU_NB * 8 * 34) + 64];
/* 32 columns, not PGU_BPAD: the bpad=32 case below needs two 32-column x-pack blocks */
static float g_pgx[PGU_NB * (32 * 256)] __attribute__((aligned(16)));
static float g_pxo_a[PGU_FFN * 256], g_pxo_b[PGU_FFN * 256];
static float g_cbg[8 * 96], g_cbu[8 * 96], g_pgwbuf[1024];
static PGUJob g_pgu;
static void pgu_model(int tid, int nthreads)
{
    int groups = g_pgu.ffn_dim >> 3;
    int g0 = groups * tid / nthreads, g1 = groups * (tid + 1) / nthreads;
    long row_stride = (long)g_pgu.nb * 8 * 34;
    long xblk = (long)g_pgu.bpad << 10;
    for (int g = g0; g < g1; g++) {
        for (int r = 0; r < 8; r++) {
            memset(&g_cbg[r * 96], 0, g_pgu.bpad * 4);
            memset(&g_cbu[r * 96], 0, g_pgu.bpad * 4);
        }
        const uint8_t *wg = g_pgu.wg + (long)(g << 3) * row_stride;
        const uint8_t *wu = g_pgu.wu + (long)(g << 3) * row_stride;
        const char *xc = (const char *)g_pgu.xin;
        for (int blk = 0; blk < g_pgu.nb; blk++) {
            const float *xp = (const float *)xc;
            gemm_4rows_blk(wg, row_stride, xp, g_pgu.bpad, g_pgwbuf, g_cbg);
            gemm_4rows_blk(wg + 4 * row_stride, row_stride, xp, g_pgu.bpad,
                           g_pgwbuf, g_cbg + 4 * 96);
            gemm_4rows_blk(wu, row_stride, xp, g_pgu.bpad, g_pgwbuf, g_cbu);
            gemm_4rows_blk(wu + 4 * row_stride, row_stride, xp, g_pgu.bpad,
                           g_pgwbuf, g_cbu + 4 * 96);
            wg += 8 * 34; wu += 8 * 34; xc += xblk;
        }
        int r = g << 3;
        float *obb = (float *)((char *)g_pgu.xout + (long)(r >> 8) * xblk);
        int kin = r & 255;
        for (int b0 = 0; b0 < g_pgu.bpad; ) {
            int nr = g_pgu.bpad - b0; if (nr > 24) nr = 24;
            float *td = (float *)((char *)obb + (long)(b0 * 256 + kin * nr) * 4);
            for (int dr = 0; dr < 8; dr++) {
                float *rd = (float *)((char *)td + (long)dr * nr * 4);
                for (int off = 0; off < nr; off += 4) {
                    int bcur = b0 + off;
                    for (int lane = 0; lane < 4; lane++) {
                        float vg = g_cbg[dr * 96 + bcur + lane];
                        float vu = g_cbu[dr * 96 + bcur + lane];
                        float res = (vg / (1.0f + pgu_exp(-vg))) * vu;
                        if (bcur + 4 > g_pgu.b && lane >= g_pgu.b - bcur) res = 0.0f;
                        rd[off + lane] = res;
                    }
                }
            }
            b0 += nr;
        }
    }
}
/* Anchor the ported exp against libm BEFORE it is used as a reference.  Round 99's first
 * port had the polynomial tail backwards (poly*(r+1)+r*r instead of poly*r*r+(r+1)), and
 * the asm-vs-model comparison could not see it: both sides were written from the same
 * misreading, so they agreed with each other and disagreed with the machine.  Measured
 * worst relative error over [-88,88] is 1.19e-07 with the denormal-tolerant denominator
 * below (the bit trick cannot produce denormals, and neither can the x86), so 1e-5 is a
 * ~80x margin -- tight enough that a misreading, which errs by ~100%, cannot slip past. */
static void pgu_exp_selfcheck(void)
{
    int bad = 0;
    double worst = 0;
    for (int i = -8800; i <= 8800; i++) {
        float x = (float)i * 0.01f;
        float got = pgu_exp(x), want = expf(x);
        double denom = fabs((double)want) > 1e-30 ? fabs((double)want) : 1e-30;
        double rel = fabs((double)got - (double)want) / denom;
        if (rel > worst) worst = rel;
        if (!(rel < 1e-5)) bad++;
    }
    cases++;
    printf("  case %2d %-13s pgu_exp vs expf: worst rel %.3g, %d out of range -> %s\n",
           cases, "pgu-expchk", worst, bad, bad ? "MISMATCH" : "ok");
    if (bad) fails++;
}

static void pgu_case(const char *tag, int tid, int nthreads,
                     int ffn, int nb, int bpad, int b)
{
    long wrow = (long)nb * 8 * 34;
    g_pgu.wg = g_pgw; g_pgu.wu = g_pgw + (long)ffn * wrow;
    g_pgu.xin = g_pgx; g_pgu.xout = g_pxo_a;
    g_pgu.b = b; g_pgu.bpad = bpad; g_pgu.ffn_dim = ffn; g_pgu.nb = nb;
    for (long i = 0; i < 2L * ffn * wrow; i++) g_pgw[i] = (uint8_t)(i * 11 + 5);
    for (int i = 0; i < nb * bpad * 256; i++)
        g_pgx[i] = 0.25f * (float)((i % 19) - 9);
    for (int i = 0; i < ffn * 256; i++) g_pxo_a[i] = g_pxo_b[i] = -1.0f;
    prefill_gate_up_pack_worker(tid, nthreads, &g_pgu);
    g_pgu.xout = g_pxo_b;
    pgu_model(tid, nthreads);
    g_pgu.xout = g_pxo_a;
    int bad = 0, first = -1;
    for (int i = 0; i < ffn * 256; i++)
        if (!feq(g_pxo_a[i], g_pxo_b[i])) { if (first < 0) first = i; bad++; }
    cases++;
    printf("  case %2d %-13s tid=%d nthr=%d ffn=%d nb=%d b=%d/%d -> %s",
           cases, tag, tid, nthreads, ffn, nb, b, bpad, bad ? "MISMATCH" : "ok");
    if (bad) { fails++; printf("  (%d bad, first at %d)", bad, first); }
    printf("\n");
}

int main(void)
{
    for (int i = 0; i < 256; i++) b2t[i] = (uint32_t)i + 100;   /* 'a'->197 ... */
    memset(hdr, 0, sizeof hdr);
    hdr[HDR_CAP / 4] = CAP;
    void *pp;                               /* st is only stream-*shaped*: three pointers */
    pp = hdr; memcpy(st + OFF_HDR, &pp, sizeof pp);
    pp = b2t; memcpy(st + OFF_B2T, &pp, sizeof pp);
    pp = ht;  memcpy(st + OFF_HT, &pp, sizeof pp);
    voffs[0] = 0;  vlens[0] = 5;                    /* "Hello" */
    voffs[1] = 5;  vlens[1] = 5;                    /* "World" */
    voffs[2] = 10; vlens[2] = 3;                    /* "!!!" */
    voffs[3] = 13; vlens[3] = 3;                    /* "ABC" */
    voffs[4] = 16; vlens[4] = 0;                    /* the empty token: 0 bytes, NUL only */
    hdr[HDR_VOCAB / 4] = vsz;
    hdr[HDR_THINK / 4] = think_id;            /* the dispatcher reads this token id */
    hdr[HDR_BOS / 4] = bos_id;                 /* tokenize_raw writes this first */
    st[OFF_READY] = 1;                         /* the stream is ready */
    pp = voffs; memcpy(st + OFF_VOFF, &pp, sizeof pp);
    pp = vlens; memcpy(st + OFF_VLEN, &pp, sizeof pp);
    pp = vpool; memcpy(st + OFF_VPOOL, &pp, sizeof pp);

    /* --- degenerate lengths (the source's signed test) --- */
    ht_clear();
    run("len=0", (const unsigned char *)"ab", 0, 8);
    run("len<0", (const unsigned char *)"ab", -3, 8);

    /* --- merges --- */
    ht_clear();
    run("single", (const unsigned char *)"a", 1, 8);
    ht_clear(); ht_add(197, 198, 300, 5);
    run("one-merge", (const unsigned char *)"ab", 2, 8);
    ht_clear(); ht_add(197, 198, 300, 5); ht_add(300, 199, 400, 2);
    run("chain-ab+bc", (const unsigned char *)"abc", 3, 8);
    /* lowest rank must win, not the first pair found */
    ht_clear(); ht_add(197, 198, 300, 5); ht_add(198, 199, 301, 1);
    run("rank-order", (const unsigned char *)"abc", 3, 8);
    /* unsigned rank compare vs the 0xFFFFFFFF sentinel */
    ht_clear(); ht_add(197, 198, 300, 0xFFFFFFF0u); ht_add(198, 199, 301, 3);
    run("rank-unsigned", (const unsigned char *)"abc", 3, 8);

    /* --- output clamps --- */
    ht_clear();
    run("clamp-2", (const unsigned char *)"abc", 3, 2);
    run("clamp-0", (const unsigned char *)"ab", 2, 0);
    { unsigned char big[200]; memset(big, 'a', sizeof big);
      run("clamp-128", big, 200, 256); }

    /* --- the shift path --- */
    ht_clear(); ht_add(197, 198, 300, 10); ht_add(199, 200, 301, 1);
    run("shift-two", (const unsigned char *)"abcd", 4, 8);
    ht_clear(); ht_add(198, 199, 301, 1); ht_add(197, 301, 401, 2);
    run("merge-after-shift", (const unsigned char *)"abc", 3, 8);
    ht_clear(); ht_add(197, 197, 300, 1);
    run("aa-tie-earliest", (const unsigned char *)"aaaa", 4, 8);
    /* a merge stored with the empty sentinel rank is invisible */
    ht_clear(); ht_add(197, 198, 300, EMPTY);
    run("sentinel-rank", (const unsigned char *)"ab", 2, 8);

    /* --- direct lookup probes --- */
    ht_clear(); ht_add(197, 198, 300, 7); ht_add(199, 200, 301, 9); ht_add(197, 199, 0, EMPTY);
    probe("hit-first", 197, 198);
    probe("hit-second", 199, 200);
    probe("miss", 197, 200);
    probe("miss-sentinel", 197, 199);

    /* --- span cutting: chunk boundaries must be exactly the source's --- */
    ht_std();
    span("letters",       (const unsigned char *)"hello", 200);
    span("apos-s",        (const unsigned char *)"it's", 200);
    span("apos-ll",       (const unsigned char *)"we'll", 200);
    span("apos-re",       (const unsigned char *)"you're", 200);
    span("apos-ve",       (const unsigned char *)"i've", 200);
    span("apos-no",       (const unsigned char *)"a'bc", 200);
    /* the contraction rule only fires when the apostrophe is the FIRST byte of the span,
     * so a 3-byte advance ('re 've 'll) needs the apostrophe leading the chunk */
    span("apos3-ll",      (const unsigned char *)"'ll", 200);
    span("apos3-ve",      (const unsigned char *)"'ve", 200);
    span("apos3-re",      (const unsigned char *)"'re", 200);
    span("apos3-mid",     (const unsigned char *)"x 're", 200);
    span("apos-at-eol",   (const unsigned char *)"it'", 200);
    span("digit-joins",   (const unsigned char *)"a3b", 200);
    span("punct-split",   (const unsigned char *)"hello, world", 200);
    span("3spaces",       (const unsigned char *)"a   b", 200);
    span("2nl",           (const unsigned char *)"a\n\nb", 200);
    span("sp-nl",         (const unsigned char *)"a \nb", 200);
    span("sp-nl-nl",      (const unsigned char *)"a \n\nb", 200);
    span("bang-crlf",     (const unsigned char *)"!\r\nx", 200);
    { char big[128];
      memset(big, 'a', 60); big[60] = 'b'; big[61] = 0;           /* letter cap 60 */
      span("letter-cap", (const unsigned char *)big, 200);
      memset(big, '!', 57); big[57] = 0;                          /* punct cap 56 */
      span("punct-cap", (const unsigned char *)big, 200);
      memset(big, ' ', 61); big[61] = 'a'; big[62] = 0;           /* space cap 60 */
      span("space-cap", (const unsigned char *)big, 200);
      memset(big, 'x', 40); big[40] = 0;
      span("x-run", (const unsigned char *)big, 200); }
    span("budget-1",      (const unsigned char *)"hello, world", 1);
    span("budget-3",      (const unsigned char *)"it's fine", 3);
    span("budget-0",      (const unsigned char *)"hello", 0);

    /* --- the text dispatcher: special token, 3-digit cap, span termination --- */
    ht_std();
    ht_add_c('1', '2', 900, 1);                /* digit chunks must not straddle the cap */
    ht_add_c('3', '4', 901, 1);
    text("plain", (const char *)"hello", 200);
    text("digits", (const char *)"123", 200);
    text("digits-cap", (const char *)"1234", 200);
    text("digits-long", (const char *)"12345678", 200);
    text("digit-letter", (const char *)"3a", 200);
    text("think-head", (const char *)"<think>hello", 200);
    text("think-only", (const char *)"<think>", 200);
    text("think-short", (const char *)"<thin", 200);
    text("think-mid", (const char *)"ab<think>cd", 200);
    text("think-mid-tail", (const char *)"ab<think>", 200);
    text("think-two", (const char *)"<think><think>", 200);
    text("space-run", (const char *)"a b", 200);
    text("budget-1", (const char *)"hello, world", 1);
    text("budget-0", (const char *)"hello", 0);
    text("empty", (const char *)"", 200);
    text("nl-split", (const char *)"ab\ncd", 200);
    /* the digit terminator's real job is routing: digits left inside the span would be
     * eaten by the punctuation run (cap 56) instead of the digit path (cap 3), so a long
     * digit tail makes the two disagree */
    { char big[128]; memset(big, 'a', 2);
      for (int k = 0; k < 60; k++) big[2 + k] = (char)('0' + (k % 10));
      big[62] = 0;
      text("digits-after-text", big, 200); }

    /* --- GEMM micro-kernels: non-zero pre-fill is the discriminating input --- */
    mk_case("m24-uniform",   24, -0.5f,  0.5f, 0);
    mk_case("m24-wide",      24, -1e3f,  1e3f, 0);
    mk_case("m24-zeroinit",  24, -0.5f,  0.5f, 1);
    mk_case("m16-uniform",   16, -0.5f,  0.5f, 0);
    mk_case("m16-wide",      16, -1e3f,  1e3f, 0);
    mk_case("m16-zeroinit",  16, -0.5f,  0.5f, 1);
    mk_case("m8-uniform",     8, -0.5f,  0.5f, 0);
    mk_case("m8-wide",        8, -1e3f,  1e3f, 0);

    /* --- gemm_4rows_blk: exercises the 24/16/8 tile dispatch --- */
    g4_case("g4-pad8",    8,  288, -0.5f, 0.5f);
    g4_case("g4-pad16",   16, 288, -0.5f, 0.5f);
    g4_case("g4-pad24",   24, 288, -0.5f, 0.5f);
    g4_case("g4-pad32",   32, 288, -0.5f, 0.5f);   /* 24 + 8  */
    g4_case("g4-pad40",   40, 288, -0.5f, 0.5f);   /* 24 + 16 */
    g4_case("g4-pad48",   48, 288, -0.5f, 0.5f);   /* 24 + 24 */
    g4_case("g4-wide",    48, 320, -1e3f, 1e3f);
    g4_case("g4-stride",  24, 512, -0.5f, 0.5f);

    /* --- prefill_attn_worker: orchestration against stubbed helpers --- */
    paw_case("paw-t0-1", 0, 1);
    paw_case("paw-t1-2", 1, 2);
    paw_case("paw-t0-3", 0, 3);
    paw_case("paw-t2-3", 2, 3);

    /* --- prefill_matmul_worker: orchestration against a stubbed gemm --- */
    pmw_case("pmw-t0-1", 0, 1, 0);
    pmw_case("pmw-t0-1a", 0, 1, 1);
    pmw_case("pmw-t1-2", 1, 2, 0);
    pmw_case("pmw-t0-2", 0, 2, 1);

    /* --- prefill_gate_up_pack_worker: fused SwiGLU against the C model --- */
    pgu_exp_selfcheck();
    pgu_case("pgu-t0-1", 0, 1, 16, 2, 24, 20);
    pgu_case("pgu-t1-2", 1, 2, 16, 2, 24, 20);
    pgu_case("pgu-t0-2", 0, 2, 16, 2, 24, 20);
    /* wide: r reaches 248, so the 8-bit kin_base mask actually selects */
    pgu_case("pgu-wide", 0, 1, 256, 1, 8, 4);
    /* B_PAD 32 is the only shape where the `nr = min(24, B_PAD-b0)` cap is taken, so it
     * is what gives the pgu_nr_cap mutation somewhere to bite (bpad 24 never exceeds 24) */
    pgu_case("pgu-bp32", 0, 1, 16, 2, 32, 20);

    /* --- rmsnorm: bit-exact against the model of the x86 accumulator split --- */
    rn_case("dim-32",    32,   1e-6f,  1.0f, 1.0f);
    rn_case("dim-64",    64,   1e-6f,  1.0f, 1.0f);
    rn_case("dim-96",    96,   1e-6f,  1.0f, 1.0f);
    rn_case("dim-128",  128,   1e-6f,  1.0f, 1.0f);
    rn_case("dim-160",  160,   1e-6f,  1.0f, 1.0f);
    rn_case("eps-zero",  64,   0.0f,   1.0f, 1.0f);
    rn_case("eps-half",  64,   0.5f,   1.0f, 1.0f);
    rn_case("small-x",   64,   1e-6f,  1e-3f, 1.0f);
    rn_case("big-x",     64,   1e-6f,  100.0f, 1.0f);
    rn_case("w-random",  64,   1e-6f,  1.0f, 3.7f);
    /* wide dynamic range: the accumulator grouping only shows up when the partial sums
     * span exponents, so a uniform [-0.5,0.5) input never separates them (measured: the
     * grouping change moves the sum in 27% of random wide inputs and in 0% of these) */
    rn_case("logwide",   160,  1e-6f,  0.0f, 1.0f);
    rn_case("blkwide",   160,  1e-6f,  2000.0f, 1.0f);
    rn_case("ragged-33", 33,   1e-6f,  1.0f, 1.0f);
    rn_case("ragged-65", 65,   1e-6f,  1.0f, 1.0f);

    /* --- hv_expf against its own model, with libm reported alongside --- */
    ex("zero", 0.0f);
    ex("one", 1.0f);
    ex("neg-one", -1.0f);
    ex("two", 2.0f);
    ex("ten", 10.0f);
    ex("neg-ten", -10.0f);
    ex("eighty-seven", 87.0f);
    ex("eighty-eight", 88.0f);
    ex("eighty-nine", 89.0f);          /* clamped to 88 */
    ex("hundred", 100.0f);
    ex("neg-100", -100.0f);            /* underflows to 0 */
    ex("neg-88", -88.0f);
    ex("neg-89", -89.0f);
    ex("tiny", 1e-30f);
    ex("point-four", 0.4f);            /* trunc vs round differ here */
    ex("point-six", 0.6f);
    ex("nan", __builtin_nanf(""));
    for (int i = -1000; i <= 1000; i += 7) ex("sweep", (float)i * 0.1f);

    /* --- RoPE: the interleaved form, several head widths including the tail --- */
    rope("rope-hd4", 4);
    rope("rope-hd8", 8);
    rope("rope-hd128", 128);
    rope("rope-hd3", 3);
    rope("rope-hd0", 0);
    rope("rope-hd1", 1);

    /* --- tokenizer entry point --- */
    ht_std();
    tok("plain", (const char *)"hello", 200);
    tok("bos-first", (const char *)"ab", 200);
    tok("think", (const char *)"<think>hi", 200);
    tok("digits", (const char *)"12345", 200);
    tok("budget-2", (const char *)"hello world", 2);
    tok("budget-1", (const char *)"hello world", 1);
    tok("budget-0", (const char *)"hello", 0);
    tok("budget-neg", (const char *)"hello", -3);
    { char saved = st[OFF_READY]; st[OFF_READY] = 0;
      tok("not-ready", (const char *)"hello", 200); st[OFF_READY] = saved; }

    /* --- vocab piece decoding: range gate, max_len gate, truncation, NUL --- */
    dec("full", 0, 64);
    dec("exact-fit", 1, 6);                          /* n == max_len-1 */
    dec("clamped", 1, 4);                            /* n > max_len-1 -> "Wor" */
    dec("empty-token", 4, 64);                       /* 0 bytes, still NUL-terminated */
    dec("tok-last", 3, 64);
    dec("piece-oob", 5, 64);                         /* == vocab_size: the gate is >= */
    dec("piece-huge", 0xffffffffu, 64);
    dec("max-1", 0, 1);                              /* no room for NUL -> nothing */
    dec("max-neg", 0, -2);

    /* --- closing-fence detector: min length, window, tail boundary --- */
    fence("fence-len3", 3, 0);            /* below the 12-byte gate */
    fence("fence-none", 12, -1);
    fence("fence-head", 12, 0);
    fence("fence-tail-in", 12, 9);        /* i+2 == 11 < 12 -> seen */
    fence("fence-tail-out", 12, 10);      /* only two bytes fit -> not a fence */
    fence("fence-old-prefix", 40, 0);     /* inside a 40-byte buffer but outside the
                                          * last-32 window -> must NOT be found */
    fence("fence-window-edge", 40, 8);    /* exactly at the window start */
    fence("fence-very-tail", 40, 37);
    fence("fence-huge-old", 400, 5);
    fence("fence-huge-tail", 400, 397);

    /* --- byte predicates, including upper-bit garbage --- */
    chars('A'); chars('Z'); chars('['); chars('a'); chars('z'); chars('{');
    chars(0); chars(9); chars(10); chars(13); chars(' '); chars(0x80); chars(0xc3);
    chars(0x141);                         /* 'A' with caller garbage above bit 7: the
                                           * range test must still see 'A' */
    chars(0x133);                         /* '3' + garbage: without the byte narrowing
                                           * the >= 0x80 letter rule fires -> wrong 1 */
    chars(0x100);                         /* NUL + garbage: same trap, other polarity */
    chars(0x120);                         /* ' ' + garbage: space must still say yes,
                                           * and the letter test must say no */
    chars(0x161);                         /* 'a' likewise */
    chars(0xffffffffu);                   /* low byte 0xff: not a letter, not a space,
                                          * and the add must not fire */
    printf("[leaves] %s: %d cases, %d FAIL\n", fails ? "FAIL" : "OK", cases, fails);
    return fails != 0;
}
