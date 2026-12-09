/* test_npt.c -- m125: runtime proof that the ARM64 NPT/guest-memory helpers
 * (npt.c) work under qemu.  Two halves:
 *   (a) guest_gva_to_gpa / guest_read_gva / guest_write_gva -- build a
 *       synthetic stage-1 table (L1->L2->L3 page) mapping a known GVA->GPA,
 *       walk it, and read/write through the mapping byte-wise.
 *   (b) npt_init -- build the guest-facing stage-2 and verify the L1 table
 *       descriptors, a 2 MiB block mapping, and the HV/LLM arena punch-out
 *       (the Ring -1 isolated memory the x86 NPT also removes from Linux).
 *
 * Teeth: each check distinguishes a correct descriptor encoding from a broken
 * one -- the walk fails if the L1/L2/L3 type bits or OA masks are wrong, the
 * arena checks fail if npt_init mapped a punched-out block or left a mapped
 * block zero.
 *
 * Build + run: see the test-npt target in ../arm64/Makefile. */
#include "types.h"
#include "svm.h"

/* Synthetic stage-1 tables (the test builds its own guest page table). */
static uint64_t t_l1[512] __attribute__((aligned(4096)));
static uint64_t t_l2[512] __attribute__((aligned(4096)));
static uint64_t t_l3[512] __attribute__((aligned(4096)));

/* Scratch GPA region read/written through the mapping (physical, <4 GiB). */
static uint8_t g_test_gpa[64] __attribute__((aligned(16)));

/* Stage-1 descriptor bits (Linux pgtable-hwdef.h parity, 02 boot.S 0x445 family) */
#define D_TABLE  0x3ULL          /* bits[1:0]=0b11: table (->next) / page (L3) */
#define D_BLOCK  0x1ULL          /* bits[1:0]=0b01: block */
#define D_AF     (1ULL << 10)
#define D_AP_EL1 (1ULL << 6)     /* AP=0b01 EL1 rw */
#define D_ATTR1  (1ULL << 2)     /* AttrIndx=1 */
#define S1_PAGE  (D_AF | D_AP_EL1 | D_ATTR1 | D_TABLE)
#define S1_BLOCK (D_AF | D_AP_EL1 | D_ATTR1 | D_BLOCK)

void test_npt_main(void) {
    enable_avx2_cpu();

    /* ---- (a) stage-1 walk: L1[0]->L2[0]->L3[0] -> page at g_test_gpa ---- */
    hv_memset(t_l1, 0, sizeof(t_l1));
    hv_memset(t_l2, 0, sizeof(t_l2));
    hv_memset(t_l3, 0, sizeof(t_l3));
    uint64_t page_pa = (uint64_t)(uintptr_t)g_test_gpa & ~0xFFFULL;
    t_l1[0] = (uint64_t)(uintptr_t)t_l2 | D_TABLE;
    t_l2[0] = (uint64_t)(uintptr_t)t_l3 | D_TABLE;
    t_l3[0] = page_pa | S1_PAGE;
    uint64_t ttbr = (uint64_t)(uintptr_t)t_l1;

    uint64_t gpa = 0;
    bool ok = guest_gva_to_gpa(ttbr, 0x123, &gpa);
    int walk_ok = ok && (gpa == page_pa + 0x123);

    for (int i = 0; i < 16; i++) g_test_gpa[i] = (uint8_t)(i * 7 + 1);
    uint8_t rb[16] = {0};
    int rw_ok = guest_read_gva(ttbr, 0, rb, 16);
    for (int i = 0; i < 16; i++) if (rb[i] != (uint8_t)(i * 7 + 1)) rw_ok = 0;

    uint8_t wb[16];
    for (int i = 0; i < 16; i++) wb[i] = (uint8_t)(0xA0 + i);
    int ww_ok = guest_write_gva(ttbr, 0, wb, 16);
    for (int i = 0; i < 16; i++) if (g_test_gpa[i] != (uint8_t)(0xA0 + i)) ww_ok = 0;

    /* ---- (b) npt_init stage-2: L1 table descriptors + arena punch-out ---- */
    uint64_t npt = npt_init(0, 0);
    const uint64_t *l1 = (const uint64_t *)(uintptr_t)npt;
    int npt_l1_ok = 1;
    for (int g = 0; g < 4; g++)  if ((l1[g] & 0b11) != 0b11) npt_l1_ok = 0;  /* table */
    for (int g = 4; g < 512; g++) if (l1[g] != 0) npt_l1_ok = 0;             /* >4 GiB unmapped */

    /* L1[0] -> L2 table.  HV_ARENA (0x200000..0x400000) is the 2 MiB block at
     * L2 index 1 -> must be 0; block index 0 (pa 0) must be a mapped block. */
    const uint64_t *l2 = (const uint64_t *)(uintptr_t)(l1[0] & ~0xFFFULL);
    int arena_ok  = (l2[1] == 0);
    int mapped_ok = (l2[0] & 0b11) == 0b01 && (l2[0] & ~0x1FFFFFULL) == 0;

    /* L1[1] -> L2 table.  LLM_ARENA (0x70000000..0x74000000, 64 MiB) is L2
     * indices 384..415 within the 1-2 GiB entry -> all 32 must be 0; index 383
     * (pa 0x6FE00000, just below) must still be a mapped block. */
    const uint64_t *l2b = (const uint64_t *)(uintptr_t)(l1[1] & ~0xFFFULL);
    int llm_ok = 1;
    for (int i = 384; i < 416; i++) if (l2b[i] != 0) llm_ok = 0;
    if ((l2b[383] & 0b11) != 0b01) llm_ok = 0;

    int pass = walk_ok && rw_ok && ww_ok && npt_l1_ok && arena_ok && mapped_ok && llm_ok;

    kprintf("[npt] m125 ARM64 NPT/guest-memory test\n");
    kprintf("  guest_gva_to_gpa L1->L2->L3 page walk: %s\n", walk_ok ? "ok" : "FAIL");
    kprintf("  guest_read_gva / guest_write_gva:      %s / %s\n",
            rw_ok ? "ok" : "FAIL", ww_ok ? "ok" : "FAIL");
    kprintf("  npt_init L1 table descriptors:         %s\n", npt_l1_ok ? "ok" : "FAIL");
    kprintf("  npt_init HV_ARENA punched / blk map:   %s / %s\n",
            arena_ok ? "ok" : "FAIL", mapped_ok ? "ok" : "FAIL");
    kprintf("  npt_init LLM_ARENA punched (32 blk):   %s\n", llm_ok ? "ok" : "FAIL");
    kprintf("[npt] %s\n", pass ? "PASS" : "FAIL");
}