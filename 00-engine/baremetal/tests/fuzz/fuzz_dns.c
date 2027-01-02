/* tests/fuzz/fuzz_dns.c -- drive the real DNS codec (net/dns.inc). The fuzz bytes are used
 * twice: as a reply for dns_parse_reply and as a host name for dns_build_query. Both inputs
 * abut a PROT_NONE guard page (reads past them fault). A zeroed canary zone after the query
 * buffer catches a write past it, and the query length is checked against the longest
 * message a 253-byte name can make. The replay build also runs every single-byte change
 * and every prefix of each seed. */
#include "fuzz_guard.h"
#define CAP 4096      /* one page: guard sits exactly at g+CAP so the input can abut it */

extern int dns_fuzz_parse(const void *msg, unsigned long len);
extern int dns_fuzz_build(const void *name, unsigned long len);
extern unsigned char cz_dnsout[];

static unsigned char *g;
static void ensure(void){ if(!g) g=fuzz_guard_region(CAP); }

static void one(const uint8_t *d, size_t n){
    if (n > CAP) n = CAP;
    unsigned char *buf = g + CAP - n;            /* input end abuts the guard page */
    memcpy(buf, d, n);
    int rc = dns_fuzz_parse(buf, (unsigned long)n);
    if (rc < 0 || rc > 6) abort();               /* DNS_OK .. DNS_E_BAD */
    memset(cz_dnsout, 0, 256);
    int len = dns_fuzz_build(buf, (unsigned long)n);
    if (len != 0 && (len < 12 + 3 + 4 || len > 12 + 255 + 4)) abort();
    if (len != 0 && n > 254) abort();            /* 253 bytes and one trailing dot */
    if (fuzz_canary_tripped(cz_dnsout, 256)) abort();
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
        /* libFuzzer gets no coverage from the assembly, so it rarely stays near a valid
         * message. Sweep the neighbours of each seed here: every byte at every value, and
         * every prefix. */
        if (n > CAP) n = CAP;
        for (size_t i = 0; i < n; i++){
            uint8_t keep = b[i];
            for (int v = 0; v < 256; v++){ b[i] = (uint8_t)v; one(b,n); }
            b[i] = keep;
            one(b,i);
        }
    }
    printf("fuzz_dns: replayed %d input(s) clean\n", c-1);
    return 0;
}
#endif
