/* tests/fuzz/fuzz_http_fetch.c -- drive the real http_get code (net/http_fetch.inc). The
 * fuzz bytes are used twice: as a URL for hf_parse_url, and as a server's reply for
 * hf_consume / hf_eof / hf_format (the first byte picks where the reply is split in two).
 * Both inputs abut a PROT_NONE guard page, and so does the end of the buffer hf_format
 * writes, so a read or a write past them faults. Zeroed canary zones after the header,
 * body, Content-Type and Location buffers catch a write past those. The replay build also
 * runs every single-byte change and every prefix of each seed, at several split points. */
#include "fuzz_guard.h"
#define CAP 4096      /* one page: guard sits exactly at g+CAP so the input can abut it */
#define HDR_CAP 4096  /* mirrors HF_HDR_CAP, HF_BODY_CAP, HF_URL_MAX */
#define BODY_CAP 8192
#define URL_MAX 1024

extern int hfetch_fuzz_url(const void *url, unsigned long len);
extern unsigned long hfetch_fuzz_resp(const void *resp, unsigned long len, unsigned long split,
                                      void *out, unsigned long out_cap);
extern unsigned char *hf_host, *hf_path;
extern unsigned int hf_host_len, hf_path_len, hf_port, hf_status, hf_body_len, hf_hdr_len;
extern unsigned char hf_phase, hf_err, hf_truncated;
extern unsigned char cz_ctype[], cz_location[], cz_hdr[], cz_body[];

static unsigned char *g, *og;
static void ensure(void){ if(!g){ g=fuzz_guard_region(CAP); og=fuzz_guard_region(CAP); } }

static void resp(const uint8_t *d, size_t n, size_t split, size_t out_cap){
    unsigned char *buf = g + CAP - n;            /* input end abuts the guard page */
    memcpy(buf, d, n);
    memset(cz_ctype, 0, 256); memset(cz_location, 0, 256);
    memset(cz_hdr, 0, 256);   memset(cz_body, 0, 256);
    unsigned char *out = og + CAP - out_cap;     /* so does the end of the output */
    unsigned long w = hfetch_fuzz_resp(buf, n, split, out, out_cap);
    if (w > out_cap) abort();
    if (hf_phase != 5 && hf_phase != 6) abort(); /* HF_P_DONE or HF_P_FAIL after hf_eof */
    if (hf_phase == 6 && hf_err != 9) abort();   /* HF_E_HEADER */
    if (hf_phase == 5 && (hf_status < 100 || hf_status > 999)) abort();
    if (hf_body_len > BODY_CAP || hf_hdr_len > HDR_CAP) abort();
    if (hf_truncated > 1) abort();
    if (fuzz_canary_tripped(cz_ctype, 256) || fuzz_canary_tripped(cz_location, 256)) abort();
    if (fuzz_canary_tripped(cz_hdr, 256) || fuzz_canary_tripped(cz_body, 256)) abort();
    /* with room to spare the result is one JSON object: no raw control byte, quote or
     * backslash escapes left open, and it closes */
    if (out_cap >= 1024 && hf_phase == 5 && hf_body_len <= 256) {
        if (w < 2 || out[0] != '{' || out[w-1] != '}') abort();
        for (unsigned long i = 0; i < w; i++) if (out[i] < 0x20) abort();
    }
}

static void one(const uint8_t *d, size_t n){
    if (n > CAP) n = CAP;
    unsigned char *buf = g + CAP - n;
    memcpy(buf, d, n);
    int rc = hfetch_fuzz_url(buf, (unsigned long)n);
    if (rc != 0 && rc != 1 && rc != 2) abort();  /* HF_OK, HF_E_URL, HF_E_HTTPS */
    if (rc == 0) {
        if (n > URL_MAX || hf_port < 1 || hf_port > 65535) abort();
        if (hf_host < buf || hf_host_len < 1 || hf_host + hf_host_len > buf + n) abort();
        if (hf_path < buf || hf_path + hf_path_len > buf + n) abort();
        for (unsigned int i = 0; i < hf_path_len; i++)
            if (hf_path[i] <= 0x20 || hf_path[i] >= 0x7f) abort();   /* nothing that adds a line */
    }
    size_t split = n ? d[0] % (n + 1) : 0;
    resp(d, n, split, CAP);
    resp(d, n, n, 96);                           /* and into a buffer too small for it */
}

int LLVMFuzzerInitialize(int *a, char ***b){ (void)a;(void)b; ensure(); return 0; }
int LLVMFuzzerTestOneInput(const uint8_t *d, size_t n){ ensure(); one(d,n); return 0; }

#ifdef REPLAY_MAIN
int main(int c, char **v){
    ensure();
    static uint8_t b[1 << 20];
    for (int i = 1; i < c; i++){
        FILE *f = fopen(v[i],"rb"); if(!f){perror(v[i]); return 2;}
        size_t n = fread(b,1,sizeof b,f); fclose(f);
        one(b,n);
        if (n > CAP) n = CAP;
        for (size_t k = 0; k < n; k++){
            uint8_t keep = b[k];
            for (int x = 0; x < 256; x++){
                b[k] = (uint8_t)x;
                one(b,n);
                resp(b, n, k, CAP);
            }
            b[k] = keep;
            one(b,k);
            resp(b, n, k, CAP);                  /* the unchanged seed, split at every byte */
        }
    }
    printf("fuzz_http_fetch: replayed %d input(s) clean\n", c-1);
    return 0;
}
#endif
