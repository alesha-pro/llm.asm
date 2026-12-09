// ============================================================================
// hv/test_llm_engine.c -- m129: ARM64 kernel-layer test for llm_engine.c.
//
// Single-TU unit test: #includes llm_engine.c so the static kernel functions
// (dot_q4_K_f32 / dot_q6_K_f32 / dequant_row_* / rmsnorm / fp16_to_fp32 /
// hv_sqrtf / hsum_f32x4) are reachable.  The .c is NOT compiled separately.
//
// Reference = the file's OWN scalar dequant (dequant_row_q4k / q6k are the
// semantic ground truth, portable C) + a scalar dot loop.  The NEON dots
// must match the reference within tolerance (4-lane accumulation order
// differs from scalar -- tolerance, not bit-exactness).  Golden tables
// (fp16 / sqrt bits) are Python-generated from real IEEE semantics
// (test_llm_engine_golden.h, #316: expectations come from a program).
//
// Synthetic data uses a fixed-seed LCG (deterministic -> reproducible).
// ============================================================================
#include "llm_engine.c"
#include "test_llm_engine_golden.h"

static int g_checks, g_fails;
#define CHECK(cond, ...) do { g_checks++; if (!(cond)) { g_fails++; \
    kprintf("  FAIL @line %d: ", __LINE__); kprintf(__VA_ARGS__); \
    kprintf("\n"); } } while (0)

static uint32_t fbits(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }

// deterministic LCG (fixed seed -> reproducible synthetic blocks)
static uint32_t g_rng = 0x1234ABCDu;
static uint32_t rng_next(void) { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
static uint8_t  rng_u8(void)   { return (uint8_t)(rng_next() >> 16); }
static float    rng_f(void)    { return ((float)(rng_next() >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f; }

// fp16 bit pattern in a sane range: exponent field [10,18] -> [2^-17, 64)
static uint16_t rng_fp16(void) {
    uint32_t e = 10u + (rng_next() % 9u);
    uint32_t m = rng_next() % 1024u;
    return (uint16_t)((e << 10) | m);
}

static bool near_f(float a, float b, float rel) {
    float d = a - b; if (d < 0.0f) d = -d;
    float m = (a > b) ? a : b; if (m < 0.0f) m = -m;
    float thr = rel * ((m > 1.0f) ? m : 1.0f);
    return d <= thr;
}

// scalar reference dots via the file's own dequant (ground truth)
static float ref_dot_q4_K(const BlockQ4K *rows, const float *x, int cols) {
    float sum = 0.0f, tmp[256];
    for (int i = 0; i < (cols >> 8); i++) {
        dequant_row_q4k(&rows[i], tmp, 256);
        for (int j = 0; j < 256; j++) sum += tmp[j] * x[(i << 8) + j];
    }
    return sum;
}
static float ref_dot_q6_K(const BlockQ6K *rows, const float *x, int cols) {
    float sum = 0.0f, tmp[256];
    for (int i = 0; i < (cols >> 8); i++) {
        dequant_row_q6k(&rows[i], tmp, 256);
        for (int j = 0; j < 256; j++) sum += tmp[j] * x[(i << 8) + j];
    }
    return sum;
}
static void ref_rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = ss / (float)n + eps;
    float inv = 1.0f / hv_sqrtf(ss);
    for (int i = 0; i < n; i++) out[i] = (x[i] * inv) * w[i];
}

// synthetic data (static, self-filled by the LCG)
#define T_NB   3                       /* blocks per dot test */
#define T_COLS (T_NB * 256)
static BlockQ4K g_q4[T_NB];
static BlockQ6K g_q6[T_NB];
static float    g_x[T_COLS];
static float    g_xn[64], g_wn[64], g_on[64], g_oref[64];

// m130 T14: trivial dispatch (runs fn inline on "thread 0") -- exercises the
// st->dispatch routing branch that the SMP production path uses.
static int g_dispatch_calls;
static void test_dispatch(R1ParallelFn fn, void *ctx) { g_dispatch_calls++; fn(0, 1, ctx); }

// m131 T15/T16: synthetic minimal model (R1SURG01 header + tdescs + byte-level
// BPE vocab).  Tokenizer vocab: token 0="a", 1="b", 2="ab"; byte_to_tok maps
// 'a'->0, 'b'->1; one merge rule (0,1)->2 rank 1.  Serves both the init test
// (magic/pointer setup + 64-aligned arena carve + RoPE table) and the
// tokenizer test (merge lookup + encode + decode).
static uint8_t g_model[4096];
static uint8_t g_arena[1 << 20];          // 1 MiB; r1_llm_init carves ~422 KiB

static void build_test_model(void) {
    hv_memset(g_model, 0, sizeof(g_model));
    R1MHeader *h = (R1MHeader *)g_model;
    hv_memcpy(h->magic, "R1SURG01", 8);
    h->dim = 64; h->n_layers = 1; h->ffn_dim = 64;
    h->n_heads = 1; h->n_kv_heads = 1; h->head_dim = 64;
    h->vocab_size = 3; h->n_tensors = 1;
    h->rms_eps = 1e-5f; h->rope_theta = 10000.0f;
    h->merge_ht_cap = 64;
    h->bos_id = 100; h->eos_id = 101; h->im_start_id = 102; h->im_end_id = 103;
    h->think_start_id = 104; h->think_end_id = 105; h->nl_nl_id = 106;

    size_t off = sizeof(R1MHeader);
    off = (off + 7) & ~(size_t)7;             /* tdescs: u64 offset field */
    h->tdesc_off = off; off += sizeof(R1MTensorDesc);
    off = (off + 3) & ~(size_t)3;             /* byte_to_tok: u32 */
    h->b2t_off = off;   off += 256 * sizeof(uint32_t);
    off = (off + 3) & ~(size_t)3;             /* vocab_offs: u32 */
    h->voffs_off = off; off += 4 * sizeof(uint32_t);
    off = (off + 1) & ~(size_t)1;             /* vocab_lens: u16 */
    h->vlens_off = off; off += 3 * sizeof(uint16_t);
    off = (off + 3) & ~(size_t)3;             /* merge_ht: u32 fields */
    h->merge_ht_off = off; off += 64 * sizeof(R1MMergeSlot);
    h->vpool_off = off;  off += 4;            /* vocab_pool: bytes */
    h->vpool_size = 4;

    g_model[h->vpool_off + 0] = 'a';
    g_model[h->vpool_off + 1] = 'b';
    g_model[h->vpool_off + 2] = 'a';
    g_model[h->vpool_off + 3] = 'b';

    uint32_t *b2t = (uint32_t *)(g_model + h->b2t_off);
    b2t[(uint8_t)'a'] = 0; b2t[(uint8_t)'b'] = 1;

    uint32_t *voffs = (uint32_t *)(g_model + h->voffs_off);
    voffs[0] = 0; voffs[1] = 1; voffs[2] = 2; voffs[3] = 4;
    uint16_t *vlens = (uint16_t *)(g_model + h->vlens_off);
    vlens[0] = 1; vlens[1] = 1; vlens[2] = 2;

    R1MMergeSlot *ht = (R1MMergeSlot *)(g_model + h->merge_ht_off);
    for (int i = 0; i < 64; i++) ht[i].rank = 0xFFFFFFFFU;       /* empty */
    uint32_t idx = ((0u * 2654435761U) ^ (1u * 2246822519U)) & 63u;
    ht[idx].left_id = 0; ht[idx].right_id = 1;
    ht[idx].merged_id = 2; ht[idx].rank = 1;

    R1MTensorDesc *td = (R1MTensorDesc *)(g_model + h->tdesc_off);
    td[0].offset = 0; td[0].dtype = R1M_DTYPE_Q4K; td[0].nbytes = 144;
}

void test_llm_engine_main(void) {
    enable_avx2_cpu();
    kprintf("[llm-engine] ARM64 kernel-layer + matmul + init/tokenizer test (m131)\n");

    // T1: fp16_to_fp32 golden table (Python-generated, exp classes covered)
    for (int i = 0; i < G_FP16_N; i++) {
        float got = fp16_to_fp32(G_FP16_IN[i]);
        CHECK(fbits(got) == G_FP16_OUT_BITS[i],
              "T1 fp16 0x%04x bits 0x%08x want 0x%08x",
              (unsigned)G_FP16_IN[i], (unsigned)fbits(got), (unsigned)G_FP16_OUT_BITS[i]);
    }

    // T2: hv_sqrtf golden table (bit-exact vs Python correctly-rounded sqrt)
    for (int i = 0; i < G_SQRT_N; i++) {
        float got = hv_sqrtf(G_SQRT_IN[i]);
        CHECK(fbits(got) == G_SQRT_OUT_BITS[i],
              "T2 sqrt[%d] bits 0x%08x want 0x%08x",
              i, (unsigned)fbits(got), (unsigned)G_SQRT_OUT_BITS[i]);
    }

    // T3: hsum_f32x4 exact sums (teeth: a lane-0-only sum would fail)
    {
        float v4[4]  __attribute__((aligned(16))) = { 1.0f, 2.0f, 3.0f, 4.0f };
        float v4b[4] __attribute__((aligned(16))) = { 0.5f, 0.25f, 0.125f, 0.0625f };
        CHECK(hsum_f32x4(vld1q_f32(v4))  == 10.0f,
              "T3 hsum int bits 0x%08x want 0x41200000", (unsigned)fbits(hsum_f32x4(vld1q_f32(v4))));
        CHECK(hsum_f32x4(vld1q_f32(v4b)) == 0.9375f,
              "T3 hsum frac bits 0x%08x want 0x3F700000", (unsigned)fbits(hsum_f32x4(vld1q_f32(v4b))));
    }

    // T4: dot_q4_K zero blocks (scales=0, qs=0) -> dot exactly 0
    for (int i = 0; i < T_NB; i++) {
        g_q4[i].d = 0x3C00; g_q4[i].dmin = 0x3800;
        hv_memset(g_q4[i].scales, 0, sizeof(g_q4[i].scales));
        hv_memset(g_q4[i].qs, 0, sizeof(g_q4[i].qs));
    }
    for (int i = 0; i < T_COLS; i++) g_x[i] = rng_f();
    {
        float dot = dot_q4_K_f32(g_q4, g_x, T_COLS);
        float ref = ref_dot_q4_K(g_q4, g_x, T_COLS);
        CHECK(dot == 0.0f && ref == 0.0f,
              "T4 q4_K zero dot 0x%08x ref 0x%08x want 0",
              (unsigned)fbits(dot), (unsigned)fbits(ref));
    }

    // T5: dot_q4_K three rounds -- qs=0 (min path), full random, qs=0xFF (max)
    for (int round = 0; round < 3; round++) {
        for (int i = 0; i < T_NB; i++) {
            g_q4[i].d = rng_fp16(); g_q4[i].dmin = rng_fp16();
            for (int s = 0; s < 12; s++) g_q4[i].scales[s] = rng_u8();
            if (round == 0) {
                hv_memset(g_q4[i].qs, 0, 128);
            } else if (round == 1) {
                for (int s = 0; s < 128; s++) g_q4[i].qs[s] = rng_u8();
            } else {
                hv_memset(g_q4[i].qs, 0xFF, 128);
            }
        }
        for (int i = 0; i < T_COLS; i++) g_x[i] = rng_f();
        float dot = dot_q4_K_f32(g_q4, g_x, T_COLS);
        float ref = ref_dot_q4_K(g_q4, g_x, T_COLS);
        CHECK(near_f(dot, ref, 1e-3f),
              "T5 q4_K round %d dot 0x%08x ref 0x%08x",
              round, (unsigned)fbits(dot), (unsigned)fbits(ref));
    }

    // T6: dot_q6_K zero (sc=0, d=1) -> 0 exact; then same three rounds
    for (int i = 0; i < T_NB; i++) {
        g_q6[i].d = 0x3C00;
        hv_memset(g_q6[i].ql, 0, 128);
        hv_memset(g_q6[i].qh, 0, 64);
        hv_memset(g_q6[i].scales, 0, 16);
    }
    {
        float dot = dot_q6_K_f32(g_q6, g_x, T_COLS);
        float ref = ref_dot_q6_K(g_q6, g_x, T_COLS);
        CHECK(dot == 0.0f && ref == 0.0f,
              "T6 q6_K zero dot 0x%08x ref 0x%08x want 0",
              (unsigned)fbits(dot), (unsigned)fbits(ref));
    }
    for (int round = 0; round < 3; round++) {
        for (int i = 0; i < T_NB; i++) {
            g_q6[i].d = rng_fp16();
            for (int s = 0; s < 16; s++) g_q6[i].scales[s] = (int8_t)rng_u8();
            if (round == 0) {
                hv_memset(g_q6[i].ql, 0, 128); hv_memset(g_q6[i].qh, 0, 64);
            } else if (round == 1) {
                for (int s = 0; s < 128; s++) g_q6[i].ql[s] = rng_u8();
                for (int s = 0; s < 64; s++)  g_q6[i].qh[s] = rng_u8();
            } else {
                hv_memset(g_q6[i].ql, 0xFF, 128); hv_memset(g_q6[i].qh, 0xFF, 64);
            }
        }
        for (int i = 0; i < T_COLS; i++) g_x[i] = rng_f();
        float dot = dot_q6_K_f32(g_q6, g_x, T_COLS);
        float ref = ref_dot_q6_K(g_q6, g_x, T_COLS);
        CHECK(near_f(dot, ref, 1e-3f),
              "T6 q6_K round %d dot 0x%08x ref 0x%08x",
              round, (unsigned)fbits(dot), (unsigned)fbits(ref));
    }

    // T7: rmsnorm -- exact ones case, random vs scalar reference, eps teeth
    for (int i = 0; i < 64; i++) { g_xn[i] = 1.0f; g_wn[i] = 1.0f; }
    rmsnorm(g_on, g_xn, g_wn, 64, 0.0f);
    {
        bool all_one = true;
        for (int i = 0; i < 64; i++) if (fbits(g_on[i]) != 0x3F800000u) all_one = false;
        CHECK(all_one, "T7 rmsnorm ones-exact (ss=1, inv=1)");
    }
    for (int i = 0; i < 64; i++) { g_xn[i] = rng_f(); g_wn[i] = rng_f(); }
    rmsnorm(g_on, g_xn, g_wn, 64, 1e-5f);
    ref_rmsnorm(g_oref, g_xn, g_wn, 64, 1e-5f);
    {
        int bad = 0;
        for (int i = 0; i < 64; i++) if (!near_f(g_on[i], g_oref[i], 1e-4f)) bad++;
        CHECK(bad == 0, "T7 rmsnorm random %d/64 mismatch", bad);
    }
    {
        rmsnorm(g_oref, g_xn, g_wn, 64, 1e-5f);   // save eps=1e-5 result
        rmsnorm(g_on,   g_xn, g_wn, 64, 1e-2f);   // eps teeth: must differ
        CHECK(fbits(g_on[0]) != fbits(g_oref[0]),
              "T7 eps teeth out[0] 0x%08x == 0x%08x",
              (unsigned)fbits(g_on[0]), (unsigned)fbits(g_oref[0]));
    }

    // T8: portable scalar helpers sanity (ride along unchanged; proves they
    // compile+run on ARM64 and silences unused-static warnings)
    CHECK(hv_expf(0.0f) == 1.0f, "T8 exp(0)");
    CHECK(near_f(hv_expf(1.0f), 2.7182818f, 1e-5f), "T8 exp(1)");
    { float s, c; hv_sincos_d(0.0, &s, &c);
      CHECK(s == 0.0f && c == 1.0f, "T8 sincos(0)"); }
    { float s, c; hv_sincos_d(1.5707963267948966, &s, &c);
      CHECK(near_f(s, 1.0f, 1e-5f) && c < 1e-5f && c > -1e-5f, "T8 sincos(pi/2)"); }
    CHECK(hv_log_d(1.0) == 0.0, "T8 log(1)");
    CHECK(near_f((float)hv_log_d(2.718281828459045), 1.0f, 1e-5f), "T8 log(e)");
    CHECK((float)hv_pow_d(2.0, 10.0) == 1024.0f, "T8 pow(2,10)");
    CHECK((float)hv_pow_d(3.0, 0.0) == 1.0f, "T8 pow(3,0)");
    {   // get_scale_min_k4 hand-checked samples (j<4 and j>=4 paths)
        uint8_t q[12] = { 0x05, 0xC0, 0x00, 0x00, 0x0A, 0xC0, 0x00, 0x00,
                          0x03, 0x12, 0x00, 0x00 };
        uint8_t d, m;
        get_scale_min_k4(0, q, &d, &m);
        CHECK(d == 0x05 && m == 0x0A, "T8 scale_min j=0 d=%u m=%u want 5/10", d, m);
        get_scale_min_k4(4, q, &d, &m);
        CHECK(d == 0x03 && m == 0x00, "T8 scale_min j=4 d=%u m=%u want 3/0", d, m);
        get_scale_min_k4(5, q, &d, &m);
        CHECK(d == 0x32 && m == 0x31, "T8 scale_min j=5 d=%u m=%u want 50/49", d, m);
    }

    // T9: dequant direct hand-computed samples (nibble-order teeth)
    {
        BlockQ4K b;
        b.d = 0x3C00; b.dmin = 0x0000;                 // d=1.0, min=0.0
        hv_memset(b.scales, 0, 12);
        b.scales[0] = 63; b.scales[1] = 63;            // sc1=sc2=63, m=0
        hv_memset(b.qs, 0, 128); b.qs[0] = 0x21;       // lo nibble 1, hi nibble 2
        float dst[256];
        dequant_row_q4k(&b, dst, 256);
        CHECK(dst[0] == 63.0f && dst[32] == 126.0f && dst[1] == 0.0f,
              "T9 dequant q4k dst0=0x%08x dst32=0x%08x dst1=0x%08x want 63/126/0",
              (unsigned)fbits(dst[0]), (unsigned)fbits(dst[32]), (unsigned)fbits(dst[1]));
    }
    {
        BlockQ6K b;
        b.d = 0x3C00;                                  // d=1.0
        hv_memset(b.ql, 0, 128); hv_memset(b.qh, 0, 64);
        hv_memset(b.scales, 0, 16); b.scales[0] = 2;
        b.ql[0] = 0x05;    // q1 = (5 & 0xF) | ((0>>0)&3)<<4 = 5 -> 5-32 = -27
        float dst[256];
        dequant_row_q6k(&b, dst, 256);
        CHECK(dst[0] == -54.0f,                        // 1.0 * 2 * (-27)
              "T9 dequant q6k dst0=0x%08x want 0xc2580000 (-54)",
              (unsigned)fbits(dst[0]));
    }

    // T10-T14: matmul (m130) -- the batched-prefill GEMM (matmul_batch_worker,
    // NEON) + the single-token worker, both Q4_K and Q6_K, zero-block exact +
    // random multi-block (nb=2) vs the scalar dequant+dot reference, plus the
    // dispatch routing branch.  Reference = ref_dot_q4_K/q6_K (dequant + scalar
    // dot); tolerance for the 4-lane vs scalar accumulation-order difference.
    {   // T10: matmul_run (single-token GEMV), Q4_K
        enum { M_ROWS = 3, M_NB = 2, M_COLS = M_NB * 256 };
        static BlockQ4K w[M_ROWS * M_NB];
        static float x[M_COLS] __attribute__((aligned(16)));
        float out[M_ROWS];
        R1MTensorDesc td = { .offset = 0, .dtype = R1M_DTYPE_Q4K,
                             .nbytes = (uint32_t)(M_ROWS * M_NB * sizeof(BlockQ4K)) };
        R1LlmState st = { .model_base = (const uint8_t *)w, .tdescs = &td };
        for (int i = 0; i < M_ROWS * M_NB; i++) {       // zero blocks -> exact 0
            w[i].d = 0x3C00; w[i].dmin = 0x3800;
            hv_memset(w[i].scales, 0, 12); hv_memset(w[i].qs, 0, 128);
        }
        for (int i = 0; i < M_COLS; i++) x[i] = rng_f();
        matmul_run(&st, 0, x, out, M_ROWS, M_COLS);
        { int bad = 0; for (int r = 0; r < M_ROWS; r++) if (out[r] != 0.0f) bad++;
          CHECK(bad == 0, "T10 q4_K zero out nonzero %d/%d", bad, M_ROWS); }
        for (int i = 0; i < M_ROWS * M_NB; i++) {       // random multi-block
            w[i].d = rng_fp16(); w[i].dmin = rng_fp16();
            for (int s = 0; s < 12; s++) w[i].scales[s] = rng_u8();
            for (int s = 0; s < 128; s++) w[i].qs[s] = rng_u8();
        }
        for (int i = 0; i < M_COLS; i++) x[i] = rng_f();
        matmul_run(&st, 0, x, out, M_ROWS, M_COLS);
        { int bad = 0;
          for (int r = 0; r < M_ROWS; r++)
              if (!near_f(out[r], ref_dot_q4_K(&w[r * M_NB], x, M_COLS), 1e-3f)) bad++;
          CHECK(bad == 0, "T10 q4_K random %d/%d mismatch", bad, M_ROWS); }
    }
    {   // T11: matmul_run (single-token GEMV), Q6_K
        enum { M_ROWS = 3, M_NB = 2, M_COLS = M_NB * 256 };
        static BlockQ6K w[M_ROWS * M_NB];
        static float x[M_COLS] __attribute__((aligned(16)));
        float out[M_ROWS];
        R1MTensorDesc td = { .offset = 0, .dtype = R1M_DTYPE_Q6K,
                             .nbytes = (uint32_t)(M_ROWS * M_NB * sizeof(BlockQ6K)) };
        R1LlmState st = { .model_base = (const uint8_t *)w, .tdescs = &td };
        for (int i = 0; i < M_ROWS * M_NB; i++) {
            w[i].d = 0x3C00;
            hv_memset(w[i].ql, 0, 128); hv_memset(w[i].qh, 0, 64);
            hv_memset(w[i].scales, 0, 16);
        }
        for (int i = 0; i < M_COLS; i++) x[i] = rng_f();
        matmul_run(&st, 0, x, out, M_ROWS, M_COLS);
        { int bad = 0; for (int r = 0; r < M_ROWS; r++) if (out[r] != 0.0f) bad++;
          CHECK(bad == 0, "T11 q6_K zero out nonzero %d/%d", bad, M_ROWS); }
        for (int i = 0; i < M_ROWS * M_NB; i++) {
            w[i].d = rng_fp16();
            for (int s = 0; s < 16; s++) w[i].scales[s] = (int8_t)rng_u8();
            for (int s = 0; s < 128; s++) w[i].ql[s] = rng_u8();
            for (int s = 0; s < 64; s++)  w[i].qh[s] = rng_u8();
        }
        for (int i = 0; i < M_COLS; i++) x[i] = rng_f();
        matmul_run(&st, 0, x, out, M_ROWS, M_COLS);
        { int bad = 0;
          for (int r = 0; r < M_ROWS; r++)
              if (!near_f(out[r], ref_dot_q6_K(&w[r * M_NB], x, M_COLS), 1e-3f)) bad++;
          CHECK(bad == 0, "T11 q6_K random %d/%d mismatch", bad, M_ROWS); }
    }
    {   // T12: matmul_batch_run (batched prefill GEMM), Q4_K, B=3 rows=2 nb=2
        enum { M_ROWS = 2, M_NB = 2, M_COLS = M_NB * 256, M_B = 3 };
        static BlockQ4K w[M_ROWS * M_NB];
        static float X[M_B * M_COLS] __attribute__((aligned(16)));
        static float Out[M_B * M_ROWS];
        R1MTensorDesc td = { .offset = 0, .dtype = R1M_DTYPE_Q4K,
                             .nbytes = (uint32_t)(M_ROWS * M_NB * sizeof(BlockQ4K)) };
        R1LlmState st = { .model_base = (const uint8_t *)w, .tdescs = &td };
        for (int i = 0; i < M_ROWS * M_NB; i++) {
            w[i].d = rng_fp16(); w[i].dmin = rng_fp16();
            for (int s = 0; s < 12; s++) w[i].scales[s] = rng_u8();
            for (int s = 0; s < 128; s++) w[i].qs[s] = rng_u8();
        }
        for (int i = 0; i < M_B * M_COLS; i++) X[i] = rng_f();
        matmul_batch_run(&st, 0, X, Out, M_B, M_ROWS, M_COLS);
        { int bad = 0;
          for (int b = 0; b < M_B; b++)
              for (int r = 0; r < M_ROWS; r++)
                  if (!near_f(Out[b * M_ROWS + r],
                              ref_dot_q4_K(&w[r * M_NB], X + b * M_COLS, M_COLS), 1e-3f)) bad++;
          CHECK(bad == 0, "T12 q4_K batch %d/%d mismatch", bad, M_B * M_ROWS); }
    }
    {   // T13: matmul_batch_run, Q6_K
        enum { M_ROWS = 2, M_NB = 2, M_COLS = M_NB * 256, M_B = 3 };
        static BlockQ6K w[M_ROWS * M_NB];
        static float X[M_B * M_COLS] __attribute__((aligned(16)));
        static float Out[M_B * M_ROWS];
        R1MTensorDesc td = { .offset = 0, .dtype = R1M_DTYPE_Q6K,
                             .nbytes = (uint32_t)(M_ROWS * M_NB * sizeof(BlockQ6K)) };
        R1LlmState st = { .model_base = (const uint8_t *)w, .tdescs = &td };
        for (int i = 0; i < M_ROWS * M_NB; i++) {
            w[i].d = rng_fp16();
            for (int s = 0; s < 16; s++) w[i].scales[s] = (int8_t)rng_u8();
            for (int s = 0; s < 128; s++) w[i].ql[s] = rng_u8();
            for (int s = 0; s < 64; s++)  w[i].qh[s] = rng_u8();
        }
        for (int i = 0; i < M_B * M_COLS; i++) X[i] = rng_f();
        matmul_batch_run(&st, 0, X, Out, M_B, M_ROWS, M_COLS);
        { int bad = 0;
          for (int b = 0; b < M_B; b++)
              for (int r = 0; r < M_ROWS; r++)
                  if (!near_f(Out[b * M_ROWS + r],
                              ref_dot_q6_K(&w[r * M_NB], X + b * M_COLS, M_COLS), 1e-3f)) bad++;
          CHECK(bad == 0, "T13 q6_K batch %d/%d mismatch", bad, M_B * M_ROWS); }
    }
    {   // T14: dispatch routing -- st->dispatch set must route through it and
        // match the inline (dispatch==NULL) path bit-for-bit.
        enum { M_ROWS = 2, M_NB = 1, M_COLS = M_NB * 256 };
        static BlockQ4K w[M_ROWS * M_NB];
        static float x[M_COLS] __attribute__((aligned(16)));
        float out_a[M_ROWS], out_b[M_ROWS];
        R1MTensorDesc td = { .offset = 0, .dtype = R1M_DTYPE_Q4K, .nbytes = 0 };
        R1LlmState st = { .model_base = (const uint8_t *)w, .tdescs = &td };
        for (int i = 0; i < M_ROWS * M_NB; i++) {
            w[i].d = rng_fp16(); w[i].dmin = rng_fp16();
            for (int s = 0; s < 12; s++) w[i].scales[s] = rng_u8();
            for (int s = 0; s < 128; s++) w[i].qs[s] = rng_u8();
        }
        for (int i = 0; i < M_COLS; i++) x[i] = rng_f();
        g_dispatch_calls = 0;
        st.dispatch = test_dispatch;
        matmul_run(&st, 0, x, out_a, M_ROWS, M_COLS);
        st.dispatch = NULL;
        matmul_run(&st, 0, x, out_b, M_ROWS, M_COLS);
        CHECK(g_dispatch_calls == 1, "T14 dispatch calls %d want 1", g_dispatch_calls);
        { int bad = 0; for (int r = 0; r < M_ROWS; r++) if (out_a[r] != out_b[r]) bad++;
          CHECK(bad == 0, "T14 dispatch vs inline %d/%d mismatch", bad, M_ROWS); }
    }

    // T15-T16: r1_llm_init + byte-level BPE tokenizer (m131 portable C, now
    // shared).  Synthetic minimal model (build_test_model): R1SURG01 header +
    // tdescs + vocab (token 0="a", 1="b", 2="ab"; merge (0,1)->2 rank 1).
    // Init verifies magic/pointer setup + 64-byte-aligned arena carve + RoPE
    // pos-0 table; tokenizer verifies merge lookup + encode (with/without a
    // merge rule) + piece decode.
    build_test_model();
    {   // T15: r1_llm_init
        R1LlmState st;
        bool ok = r1_llm_init(&st, g_model, g_arena, NULL);
        CHECK(ok && st.ready, "T15 init ok+ready");
        CHECK(st.hdr == (const R1MHeader *)g_model, "T15 hdr ptr");
        CHECK(st.tdescs == (const R1MTensorDesc *)(g_model + ((R1MHeader *)g_model)->tdesc_off),
              "T15 tdescs ptr");
        CHECK(((uintptr_t)st.x & 63) == 0 && ((uintptr_t)st.k_cache & 63) == 0,
              "T15 arena 64-aligned");
        CHECK(st.k_cache && st.v_cache && st.x && st.logits && st.k_cache != st.v_cache,
              "T15 buffers non-null distinct");
        CHECK(st.rope_cos[0] == 1.0f && st.rope_sin[0] == 0.0f,
              "T15 rope pos0 cos=1 sin=0");
        ((R1MHeader *)g_model)->magic[0] = 'X';          // negative: bad magic
        R1LlmState st2;
        CHECK(r1_llm_init(&st2, g_model, g_arena, NULL) == false, "T15 bad magic false");
        ((R1MHeader *)g_model)->magic[0] = 'R';          // restore
    }
    {   // T16: byte-level BPE tokenizer
        build_test_model();                              // fresh (independent of T15)
        R1LlmState st;
        r1_llm_init(&st, g_model, g_arena, NULL);
        uint32_t ids[16];
        int n = bpe_encode_text(&st, "ab", ids, 16);     // merge (0,1)->2
        CHECK(n == 1 && ids[0] == 2, "T16 encode 'ab'->[2] n=%d id=%u", n, n > 0 ? ids[0] : 0);
        n = bpe_encode_text(&st, "a", ids, 16);          // single, no merge
        CHECK(n == 1 && ids[0] == 0, "T16 encode 'a'->[0] n=%d", n);
        n = bpe_encode_text(&st, "ba", ids, 16);         // (1,0) is not a rule -> [1,0]
        CHECK(n == 2 && ids[0] == 1 && ids[1] == 0, "T16 encode 'ba'->[1,0] n=%d", n);
        uint32_t mid, rk;
        CHECK(bpe_lookup_merge(&st, 0, 1, &mid, &rk) && mid == 2 && rk == 1,
              "T16 lookup (0,1) found");
        CHECK(!bpe_lookup_merge(&st, 1, 0, &mid, &rk), "T16 lookup (1,0) absent");
        char buf[8];
        int dl = r1_llm_decode_piece(&st, 2, buf, sizeof(buf));
        CHECK(dl == 2 && buf[0] == 'a' && buf[1] == 'b' && buf[2] == '\0',
              "T16 decode 2 -> 'ab' dl=%d", dl);
        dl = r1_llm_decode_piece(&st, 0, buf, sizeof(buf));
        CHECK(dl == 1 && buf[0] == 'a', "T16 decode 0 -> 'a' dl=%d", dl);
    }

    kprintf("[llm-engine] %s (%d checks, %d fail)\n",
            g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
}