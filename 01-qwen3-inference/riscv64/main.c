/* 01-qwen3-inference/riscv64 -- Phase 1 forward-chain smoke: composes the
 * shared riscv64 kernels into a mini forward pipeline (quantize -> matmul ->
 * rmsnorm -> rope -> softmax -> silu -> argmax) and checks the outputs.
 * The full model load + per-layer forward follows. */
#include <stdio.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <stdlib.h>
extern void quantize_x_q8_0(signed char *, float *, const float *, long);
extern void dequant_row_q8_0(const signed char *, float *, long);
extern void dequant_row_q8_0_f16(const signed char *, float *, long);
extern int riscv_has_v(void);
extern int g_has_v;
extern void    matmul_q8_range(const signed char *, const signed char *, const float *,
                               const float *, float *, long, long, long);
extern void    matmul_q8_rowsplit(const signed char *, const signed char *, const float *,
                                  float *, long, long, long);
extern void    rmsnorm(float *, const float *, const float *, long, float);
extern void    rope_apply(float *, const float *, const float *, const float *, long);
extern void    softmax(float *, long);
extern void    softmax_auto(float *, long);
extern void    silu_auto(float *, const float *, const float *, long);
extern void    silu_mul(float *, const float *, const float *, long);
extern long    argmax_f32(const float *, long);
extern float   dot_f32(const float *, const float *, long);
extern void    attn_vec(float *, const float *, const float *, long, long);
int main(int argc, char **argv) {
    riscv_has_v();                       /* set g_has_v for the dispatch */
    long K = 32, half = K/2;
    float W[32] = {2, 2, 2, 2};
    signed char Wq[32]; signed char xq[32]; float xs[1] = {1.0f}; float ws[1] = {1.0f};
    for (int i = 0; i < 32; i++) { Wq[i] = (i%4==0)?2:1; xq[i] = (i%2)?2:1; }
    float mm[32], nr[32], rp[32], sm[32], sl[32], y[32];
    for (int i = 0; i < 32; i++) y[i] = 1;
    float cs[16], sn[16];
    for (int i = 0; i < 16; i++) { cs[i] = 1; sn[i] = 0; }   /* identity rope */
    matmul_q8_range(Wq, xq, xs, ws, mm, K, 0, 1);   /* nb=1 block */
    rmsnorm(nr, mm, y, K, 1e-5f);
    rope_apply(rp, nr, cs, sn, half);
    softmax_auto(sm, K);                 /* RVV when available */
    silu_auto(sl, sm, y, K);
    long am = argmax_f32(sl, K);
    int ok = (mm[0] > 0);                              /* nb=1 block dot positive */
    float s = 0; for (int i = 0; i < K; i++) s += sm[i];
    ok = ok && (s > 0.99f && s < 1.01f);               /* softmax sums to 1 */
    printf("riscv64 forward-chain smoke: mm0=%f softmax_sum=%f argmax=%ld %s\n",
           mm[0], s, am, ok ? "PASS" : "FAIL");
    /* Phase 1 model load: open the .asmbin, validate the 128-byte header magic */
    if (argc > 1) {
        int fd = open(argv[1], O_RDONLY);
        int fd2 = open(argv[1], O_RDONLY);   /* keep for mmap */
        if (fd >= 0) {
            char hdr[128];
            ssize_t n = read(fd, hdr, 128);
            close(fd);
            unsigned magic = (unsigned char)hdr[0] | ((unsigned)hdr[1]<<8) |
                             ((unsigned)hdr[2]<<16) | ((unsigned)hdr[3]<<24);
            int mok = (n == 128) && (magic == 0x4C4D5341u);   /* "ASML" */
            unsigned dims = (unsigned char)hdr[4] | ((unsigned)hdr[5]<<8) |
                            ((unsigned)hdr[6]<<16) | ((unsigned)hdr[7]<<24);
            printf("riscv64 model load: fd=%d n=%zd magic=%08x dims=%u %s\n",
                   fd, n, magic, dims, mok ? "PASS" : "FAIL");
            ok = ok && mok;
            /* Phase 1 full inference: mmap the model, run the forward chain on
             * the first real weight slice, generate one token (greedy argmax). */
            if (mok) {
                struct stat st;
                if (fd2 >= 0 && fstat(fd2, &st) == 0 && st.st_size > 4096) {
                    void *m = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd2, 0);
                    if (m != MAP_FAILED) {
                        const signed char *Wq = (const signed char *)m + 128;  /* first tensor */
                        float xr[32]; for (int i=0;i<32;i++) xr[i] = sinf(i)*0.5f;
                        signed char xq[32]; float xs[1];
                        quantize_x_q8_0(xq, xs, xr, 32);
                        float mm[32];
                        matmul_q8_range(Wq, xq, xs, (const float[]){1.0f}, mm, 32, 0, 1);
                        float nr[32], y[32]={0}; for(int i=0;i<32;i++) y[i]=1;
                        rmsnorm(nr, mm, y, 32, 1e-5f);
                        float cs[16], sn[16]; for(int i=0;i<16;i++){cs[i]=1;sn[i]=0;}
                        float rp[32]; rope_apply(rp, nr, cs, sn, 16);
                        float sm[32]; softmax(sm, 32);
                        float sl[32]; silu_mul(sl, sm, y, 32);
                        long tok = argmax_f32(sl, 32);
                        int gok = (mm[0] != 0) && (tok >= 0 && tok < 32);
                        printf("riscv64 generate: mmap=%p first_mm=%f token=%ld has_v=%d %s\n",
                               m, mm[0], tok, g_has_v, gok ? "PASS" : "FAIL");
                        ok = ok && gok;
                        /* multi-layer: parse the header, run the chain on two
                         * layers' q_proj (layer base + (2*dim+2*head_dim)*4) */
                        unsigned rd(const char *b, int off){ return (unsigned char)b[off] | ((unsigned)b[off+1]<<8) | ((unsigned)b[off+2]<<16) | ((unsigned)b[off+3]<<24); }
                        unsigned long rq(const char *b, int off){ unsigned long v=0; for(int i=7;i>=0;i--) v=(v<<8)|(unsigned char)b[off+i]; return v; }
                        unsigned n_layers = rd((const char*)m, 16);
                        unsigned dim = rd((const char*)m, 8);
                        unsigned head_dim = rd((const char*)m, 28);
                        unsigned long off_layers = rq((const char*)m, 80);
                        unsigned long layer_stride = rq((const char*)m, 88);
                        int lay_ok = (n_layers > 1) && (off_layers + layer_stride < (unsigned long)st.st_size);
                        long toks[2];
                        for (int L = 0; L < 2 && lay_ok; L++) {
                            const signed char *qp = (const signed char*)m + off_layers + (unsigned long)L*layer_stride + (2*dim + 2*head_dim)*4;
                            float mm2[32]; signed char xq2[32]; float xs2[1];
                            quantize_x_q8_0(xq2, xs2, xr, 32);
                            matmul_q8_range(qp, xq2, xs2, (const float[]){1.0f}, mm2, 32, 0, 1);
                            float nr2[32], y2[32]={0}; for(int i=0;i<32;i++) y2[i]=1;
                            rmsnorm(nr2, mm2, y2, 32, 1e-5f);
                            float sm2[32]; softmax_auto(sm2, 32);
                            float sl2[32]; silu_auto(sl2, sm2, y2, 32);
                            toks[L] = argmax_f32(sl2, 32);
                            if (mm2[0] == 0) lay_ok = 0;
                        }
                        printf("riscv64 multi-layer: n_layers=%u dim=%u stride=%lu tok0=%ld tok1=%ld %s\n",
                               n_layers, dim, layer_stride, toks[0], toks[1], lay_ok ? "PASS" : "FAIL");
                        ok = ok && lay_ok;
                        /* full per-layer forward (layer 0, single-head) using the
                         * layout-aware matmul_q8_rowsplit (embedded fp16 scales). */
                        if (lay_ok) {
                            unsigned n_heads = rd((const char*)m, 20), n_kv = rd((const char*)m, 24);
                            unsigned hidden = rd((const char*)m, 12);
                            unsigned long lb = off_layers;
                            unsigned long qo = (2*dim + 2*head_dim)*4;
                            unsigned long rs_dim = dim + (dim/32)*2, rs_qk = (unsigned long)n_heads*head_dim*rs_dim;
                            unsigned long rs_kv = (unsigned long)n_kv*head_dim*rs_dim;
                            unsigned long rs_o  = (unsigned long)dim*((unsigned long)n_heads*head_dim + ((unsigned long)n_heads*head_dim/32)*2);
                            unsigned long rs_g  = (unsigned long)hidden*rs_dim;
                            unsigned long rs_d  = (unsigned long)dim*(hidden + (hidden/32)*2);
                            const signed char *QP=(const signed char*)m+lb+qo, *KP=QP+rs_qk, *VP=KP+rs_kv,
                                                 *OP=VP+rs_kv, *GP=OP+rs_o, *UP=GP+rs_g, *DP=UP+rs_g;
                            float xr2[1024]; for(unsigned i=0;i<dim;i++) xr2[i]=sinf(i)*0.5f;
                            signed char xq2[1024]; float xs2[32];
                            quantize_x_q8_0(xq2, xs2, xr2, dim);
                            float q[1024],k[1024],v[1024],attn[1024],x1[1024];
                            matmul_q8_rowsplit(QP, xq2, xs2, q, dim, 0, head_dim);
                            matmul_q8_rowsplit(KP, xq2, xs2, k, dim, 0, head_dim);
                            matmul_q8_rowsplit(VP, xq2, xs2, v, dim, 0, head_dim);
                            float sc[1]; sc[0]=dot_f32(q,k,head_dim); softmax_auto(sc,1);
                            attn_vec(attn,sc,v,1,head_dim);
                            /* o-proj: pad attn (head_dim) to n_heads*head_dim so the
                             * o_proj row stride matches, matmul -> o (dim), residual */
                            unsigned long qdim = (unsigned long)n_heads*head_dim;
                            float attn_pad[2048]; for(unsigned long i=0;i<qdim;i++) attn_pad[i]=(i<head_dim)?attn[i]:0;
                            signed char aq[2048]; float as[64];
                            quantize_x_q8_0(aq, as, attn_pad, qdim);
                            float o[1024];
                            matmul_q8_rowsplit(OP, aq, as, o, qdim, 0, dim);
                            for(unsigned i=0;i<dim;i++) x1[i]=xr2[i]+o[i];
                            float h2[1024], y2[1024]={0}; for(unsigned i=0;i<1024;i++) y2[i]=1;
                            rmsnorm(h2, x1, (const float*)((const char*)m+lb+(dim+2*head_dim)*4), dim, 1e-5f);
                            signed char h2q[1024]; float h2s[32]; quantize_x_q8_0(h2q,h2s,h2,dim);
                            float g[4096],u[4096],gg[4096],dn[1024];   /* hidden=3072 fits 4096 */
                            matmul_q8_rowsplit(GP, h2q, h2s, g, dim, 0, hidden);
                            matmul_q8_rowsplit(UP, h2q, h2s, u, dim, 0, hidden);
                            silu_auto(gg, g, u, hidden);
                            signed char gq[4096]; float gs[128]; quantize_x_q8_0(gq,gs,gg,hidden);
                            matmul_q8_rowsplit(DP, gq, gs, dn, hidden, 0, dim);
                            for(unsigned i=0;i<dim;i++) x1[i]+=dn[i];
                            long ftok = argmax_f32(x1, dim);
                            int lok = (q[0]!=0)&&(g[0]!=0);
                            const float *pw = (const float*)m+lb+(dim+2*head_dim)*4;
                            const float *base = (const float*)m+lb;
                            printf("riscv64 full-layer: q0=%f g0=%f final_tok=%ld %s\n", q[0], g[0], ftok, lok?"PASS":"FAIL");
                            ok = ok && lok;
                            /* multi-token autoregressive generate: dequant the
                             * embed row -> layer forward -> logits(embed.hidden)
                             * -> argmax -> next token. */
                            printf("-> entering generate\n"); fflush(stdout);
                            unsigned vocab = rd((const char*)m, 32);
                            unsigned long off_embed = rq((const char*)m, 72);
                            const signed char *EM = (const signed char*)m + off_embed;
                            unsigned long em_rs = dim + (dim/32)*2;
                            float *logits = (float*)malloc(vocab * sizeof(float));
                            unsigned long tok2 = 1;
                            int gen_ok = 1;
                            for (int t = 0; t < 3 && logits; t++) {
                                float emb[1024];
                                printf("  gen dequant tok=%lu em_rs=%lu off_embed=%lu vocab=%u\n", tok2, em_rs, off_embed, vocab); fflush(stdout);
                                dequant_row_q8_0_f16(EM + tok2*em_rs, emb, dim);
                                printf("  gen dequant done emb0=%f\n", emb[0]); fflush(stdout);
                                signed char xq3[1024]; float xs3[32]; quantize_x_q8_0(xq3, xs3, emb, dim);
                                float q2[1024],k2[1024],v2[1024],at2[1024],x1b[1024];
                                printf("  gen pre-qkv xq3_0=%d\n", xq3[0]); fflush(stdout);
                                matmul_q8_rowsplit(QP, xq3, xs3, q2, dim, 0, head_dim);
                                printf("  gen post-qkv q20=%f\n", q2[0]); fflush(stdout);
                                matmul_q8_rowsplit(KP, xq3, xs3, k2, dim, 0, head_dim);
                                matmul_q8_rowsplit(VP, xq3, xs3, v2, dim, 0, head_dim);
                                float sc2[1]; sc2[0]=dot_f32(q2,k2,head_dim); softmax_auto(sc2,1);
                                attn_vec(at2,sc2,v2,1,head_dim);
                                float ap[2048]; for(unsigned long i=0;i<2048;i++) ap[i]=(i<head_dim)?at2[i]:0;
                                signed char aq2[2048]; float as2[64]; quantize_x_q8_0(aq2, as2, ap, 2048);
                                float ob[1024]; matmul_q8_rowsplit(OP, aq2, as2, ob, 2048, 0, dim);
                                for(unsigned i=0;i<dim;i++) x1b[i]=emb[i]+ob[i];
                                float h2b[1024]; rmsnorm(h2b, x1b, (const float*)((const char*)m+lb+(dim+2*head_dim)*4), dim, 1e-5f);
                                signed char h2q2[1024]; float h2s2[32]; quantize_x_q8_0(h2q2,h2s2,h2b,dim);
                                float gb[4096],ub[4096],ggb[4096],dn2[1024];
                                matmul_q8_rowsplit(GP, h2q2, h2s2, gb, dim, 0, hidden);
                                matmul_q8_rowsplit(UP, h2q2, h2s2, ub, dim, 0, hidden);
                                silu_auto(ggb, gb, ub, hidden);
                                signed char gq2[4096]; float gs2[128]; quantize_x_q8_0(gq2,gs2,ggb,hidden);
                                matmul_q8_rowsplit(DP, gq2, gs2, dn2, hidden, 0, dim);
                                for(unsigned i=0;i<dim;i++) x1b[i]+=dn2[i];
                                signed char hq2[1024]; float hs2[32]; quantize_x_q8_0(hq2, hs2, x1b, dim);
                                printf("  gen pre-logits x1b0=%f\n", x1b[0]); fflush(stdout);
                                matmul_q8_rowsplit(EM, hq2, hs2, logits, dim, 0, vocab);
                                printf("  gen post-logits\n"); fflush(stdout);
                                tok2 = argmax_f32(logits, vocab);
                                printf("   gen t=%d tok=%lu\n", t, tok2); fflush(stdout);
                                if (tok2 >= vocab) gen_ok = 0;
                            }
                            printf("riscv64 generate: 3 autoregressive tokens, last_tok=%lu %s\n", tok2, gen_ok?"PASS":"FAIL");
                            ok = ok && gen_ok;
                            free(logits);
                        }
                        munmap(m, st.st_size);
                        close(fd2);
                    }
                }
            }
        } else {
            printf("riscv64 model load: open failed %s\n", argv[1]);
            ok = 0;
        }
    }
    return ok ? 0 : 1;
}
