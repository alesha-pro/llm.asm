#include "svm.h"

#define HV_ARENA_START   0x00200000ULL
#define HV_ARENA_END     0x00400000ULL
#define LLM_ARENA_START  0x70000000ULL
#define LLM_ARENA_END    0x74000000ULL
/* Capy #1 (HIGH): the linked HV image sits at 0x40080000 (linker.ld), OUTSIDE
 * HV_ARENA (0x200000..0x400000), so the identity stage-2 map left the EL2 code/
 * state/data guest-writable.  Protect the whole linked image instead, derived
 * from the linker's kernel_end symbol. */
#define HV_IMG_START     0x40080000ULL
extern char kernel_end[];                 /* linker.ld: end of the HV image */
#define HV_IMG_END       ((uint64_t)(uintptr_t)kernel_end)

#if defined(__x86_64__)
#define PT_P   (1ULL << 0)
#define PT_W   (1ULL << 1)
#define PT_U   (1ULL << 2)
#define PT_PS  (1ULL << 7)

extern uint64_t host_pml4[512];
extern uint64_t host_pdpt[512];
extern uint64_t host_pd[8][512];
extern uint64_t host_pd_high[512];

static uint64_t npt_pml4[512]    __attribute__((aligned(4096)));
static uint64_t npt_pdpt[512]    __attribute__((aligned(4096)));
static uint64_t npt_pd[4][512]   __attribute__((aligned(4096)));
static uint64_t npt_pd_high[512] __attribute__((aligned(4096)));

void host_ensure_mapped(uint64_t phys_addr, uint64_t size) {
    if (phys_addr + size <= 0x200000000ULL) return; // boot.asm maps 0..8 GiB!
    uint64_t gb_idx = (phys_addr >> 30) & 0x1FFULL;
    uint64_t base_1g = phys_addr & ~0x3FFFFFFFULL;
    for (uint64_t i = 0; i < 512; i++) {
        host_pd_high[i] = (base_1g + (i << 21)) | PT_P | PT_W | PT_PS;
    }
    host_pdpt[gb_idx] = (uint64_t)(uintptr_t)host_pd_high | PT_P | PT_W;
    flush_host_tlb();
}

uint64_t npt_init(uint64_t fb_addr, uint64_t fb_size) {
    hv_memset(npt_pml4, 0, sizeof(npt_pml4));
    hv_memset(npt_pdpt, 0, sizeof(npt_pdpt));
    hv_memset(npt_pd, 0, sizeof(npt_pd));
    hv_memset(npt_pd_high, 0, sizeof(npt_pd_high));

    npt_pml4[0] = (uint64_t)(uintptr_t)npt_pdpt | PT_P | PT_W | PT_U;

    // Map ONLY 0..4 GiB to guest (4..6 GiB NVDIMM model weights stay UNMAPPED in NPT!)
    for (uint64_t g = 0; g < 4; g++) {
        npt_pdpt[g] = (uint64_t)(uintptr_t)npt_pd[g] | PT_P | PT_W | PT_U;
        for (uint64_t i = 0; i < 512; i++) {
            uint64_t pa = (g << 30) | (i << 21);
            if ((pa >= HV_ARENA_START && pa < HV_ARENA_END) ||
                (pa >= LLM_ARENA_START && pa < LLM_ARENA_END) ||
                (pa >= HV_IMG_START && pa < HV_IMG_END)) {
                npt_pd[g][i] = 0; // Isolated Ring -1 memory: UNMAPPED from Linux!
            } else {
                npt_pd[g][i] = pa | PT_P | PT_W | PT_U | PT_PS;
            }
        }
    }

    if (fb_addr != 0 && (fb_addr + fb_size) > 0x100000000ULL) {
        host_ensure_mapped(fb_addr, fb_size);
        uint64_t gb_idx = (fb_addr >> 30) & 0x1FFULL;
        uint64_t base_1g = fb_addr & ~0x3FFFFFFFULL;
        for (uint64_t i = 0; i < 512; i++) {
            npt_pd_high[i] = (base_1g + (i << 21)) | PT_P | PT_W | PT_U | PT_PS;
        }
        npt_pdpt[gb_idx] = (uint64_t)(uintptr_t)npt_pd_high | PT_P | PT_W | PT_U;
    }

    return (uint64_t)(uintptr_t)npt_pml4;
}

bool guest_gva_to_gpa(uint64_t guest_cr3, uint64_t gva, uint64_t *gpa_out) {
    uint64_t pml4_pa = guest_cr3 & 0x000FFFFFFFFFF000ULL;
    uint64_t i4 = (gva >> 39) & 0x1FFULL;
    uint64_t i3 = (gva >> 30) & 0x1FFULL;
    uint64_t i2 = (gva >> 21) & 0x1FFULL;
    uint64_t i1 = (gva >> 12) & 0x1FFULL;

    if (pml4_pa >= 0x100000000ULL) return false;
    uint64_t pml4e = ((const uint64_t *)(uintptr_t)pml4_pa)[i4];
    if (!(pml4e & PT_P)) return false;

    uint64_t pdpt_pa = pml4e & 0x000FFFFFFFFFF000ULL;
    if (pdpt_pa >= 0x100000000ULL) return false;
    uint64_t pdpte = ((const uint64_t *)(uintptr_t)pdpt_pa)[i3];
    if (!(pdpte & PT_P)) return false;
    if (pdpte & PT_PS) {
        *gpa_out = (pdpte & 0x000FFFFFC0000000ULL) | (gva & 0x3FFFFFFFULL);
        return true;
    }

    uint64_t pd_pa = pdpte & 0x000FFFFFFFFFF000ULL;
    if (pd_pa >= 0x100000000ULL) return false;
    uint64_t pde = ((const uint64_t *)(uintptr_t)pd_pa)[i2];
    if (!(pde & PT_P)) return false;
    if (pde & PT_PS) {
        *gpa_out = (pde & 0x000FFFFFFFE00000ULL) | (gva & 0x1FFFFFULL);
        return true;
    }

    uint64_t pt_pa = pde & 0x000FFFFFFFFFF000ULL;
    if (pt_pa >= 0x100000000ULL) return false;
    uint64_t pte = ((const uint64_t *)(uintptr_t)pt_pa)[i1];
    if (!(pte & PT_P)) return false;

    *gpa_out = (pte & 0x000FFFFFFFFFF000ULL) | (gva & 0xFFFULL);
    return true;
}

#elif defined(__aarch64__)
/* m125: AArch64 NPT = stage-2 page table (the ARM counterpart of SVM's nested
 * paging; x86 NPT <-> ARM stage-2, as boot.S M4 documents).  Descriptor bits
 * at Linux pgtable-hwdef.h parity: bits[1:0] type (0b01 block, 0b11 table at
 * L0-L2 / page at L3), bits[4:2] MemAttr index, bits[9:8] SH, bit[10] AF,
 * bits[7:6] S2AP.  The OA field layout matches x86 for the 4 KiB granule
 * (bits[47:12] table/page, bits[47:30] 1 GiB block, bits[47:21] 2 MiB block),
 * so the same address masks the x86 walk uses are reused below.
 *
 * The guest runs EL1 with a 39-bit VA (TCR.T0SZ=39, the 02/04 boot.S setup),
 * so guest_gva_to_gpa walks L1->L2->L3 -- ONE level fewer than x86's
 * PML4->PDPT->PD->PT chain (x86 PML4 covers 512 GiB per entry; AArch64 L1
 * already covers 1 GiB per entry, so 0..4 GiB is L1[0..3]->L2, two levels).
 *
 * npt_init builds the guest-facing stage-2 with 2 MiB L2 blocks (not boot.S's
 * 1 GiB L1 identity blocks) precisely so HV_ARENA (2 MiB) and LLM_ARENA
 * (64 MiB) can be punched out of the guest view -- the x86 NPT isolates them
 * the same way with 2 MiB PD pages.  boot.S's own stage-2 (0..37 GiB identity)
 * is what the hypervisor itself runs under; npt_init's table is what a guest
 * VMCB/VTTBR would load. */
#define D_TABLE   0x3ULL          /* bits[1:0]=0b11: table descriptor (->next level) */
/* Stage-2 block descriptor attributes: AF | S2AP=0b11(RW) | SH=0b11(Inner) |
 * MemAttr=0b111(Normal WB) | type=0b01(block) = 0x4FD -- exactly the encoding
 * boot.S uses for its stage-2 L1 blocks.  The caller ORs in the 2 MiB-aligned
 * output address (bits[47:21]). */
#define S2_BLOCK  0x4FDULL

static uint64_t npt_l1[512]       __attribute__((aligned(4096)));
static uint64_t npt_l2[4][512]    __attribute__((aligned(4096)));

void host_ensure_mapped(uint64_t phys_addr, uint64_t size) {
    /* x86: boot.asm maps only 0..8 GiB, so this extends the host tables past
     * 8 GiB via host_pd_high.  AArch64: boot.S stage-2 already maps 0..37 GiB
     * identity (1 GiB L1 blocks), so there is nothing to extend -- the whole
     * >8 GiB path is a no-op on AArch64. */
    (void) phys_addr; (void) size;
}

uint64_t npt_init(uint64_t fb_addr, uint64_t fb_size) {
    hv_memset(npt_l1, 0, sizeof(npt_l1));
    for (int t = 0; t < 4; t++) hv_memset(npt_l2[t], 0, sizeof(npt_l2[t]));

    /* Map 0..4 GiB to guest as an L1->L2 identity stage-2 with 2 MiB blocks,
     * punching out HV_ARENA + LLM_ARENA (the Ring -1 isolated memory).  L1[g]
     * is a table descriptor -> npt_l2[g]; each L2 entry is a 2 MiB block
     * descriptor (pa | S2_BLOCK) or 0 (unmapped from the guest). */
    for (uint64_t g = 0; g < 4; g++) {
        npt_l1[g] = (uint64_t)(uintptr_t)npt_l2[g] | D_TABLE;
        for (uint64_t i = 0; i < 512; i++) {
            uint64_t pa = (g << 30) | (i << 21);
            if ((pa >= HV_ARENA_START && pa < HV_ARENA_END) ||
                (pa >= LLM_ARENA_START && pa < LLM_ARENA_END)) {
                npt_l2[g][i] = 0;   // isolated Ring -1 memory: UNMAPPED from guest
            } else {
                npt_l2[g][i] = pa | S2_BLOCK;
            }
        }
    }

    /* Framebuffer above 4 GiB: the x86 path extends the NPT via npt_pd_high;
     * on AArch64 boot.S stage-2 already covers 0..37 GiB and the qemu virt
     * framebuffer lives below 4 GiB, so host_ensure_mapped is a no-op here.
     * Branch kept structural (mirrors x86) for the >4 GiB case. */
    if (fb_addr != 0 && (fb_addr + fb_size) > 0x100000000ULL) {
        host_ensure_mapped(fb_addr, fb_size);
    }

    return (uint64_t)(uintptr_t)npt_l1;   /* VTTBR_EL2 base (VMID=0 in [63:48]) */
}

bool guest_gva_to_gpa(uint64_t guest_cr3, uint64_t gva, uint64_t *gpa_out) {
    /* Output-address masks for the 4 KiB granule (bits[47:N]); computed as bit
     * expressions to stay unambiguous.  Same field layout the x86 walk above
     * uses, so a 1 GiB / 2 MiB block and a 4 KiB page all decode identically. */
    const uint64_t LO48 = (1ULL << 48) - 1;
    const uint64_t M_4K = LO48 & ~((1ULL << 12) - 1);   /* bits[47:12] */
    const uint64_t M_1G = LO48 & ~((1ULL << 30) - 1);   /* bits[47:30] */
    const uint64_t M_2M = LO48 & ~((1ULL << 21) - 1);   /* bits[47:21] */

    uint64_t l1_pa = guest_cr3 & M_4K;
    uint64_t i1 = (gva >> 30) & 0x1FFULL;   /* L1 index, bits[38:30] */
    uint64_t i2 = (gva >> 21) & 0x1FFULL;   /* L2 index, bits[29:21] */
    uint64_t i3 = (gva >> 12) & 0x1FFULL;   /* L3 index, bits[20:12] */

    if (l1_pa >= 0x100000000ULL) return false;
    uint64_t e1 = ((const uint64_t *)(uintptr_t)l1_pa)[i1];
    if ((e1 & 0b11) == 0b00) return false;          /* invalid */
    if ((e1 & 0b11) == 0b01) {                      /* L1 block: 1 GiB */
        *gpa_out = (e1 & M_1G) | (gva & 0x3FFFFFFFULL);
        return true;
    }
    /* table descriptor -> L2 */
    uint64_t l2_pa = e1 & M_4K;
    if (l2_pa >= 0x100000000ULL) return false;
    uint64_t e2 = ((const uint64_t *)(uintptr_t)l2_pa)[i2];
    if ((e2 & 0b11) == 0b00) return false;
    if ((e2 & 0b11) == 0b01) {                      /* L2 block: 2 MiB */
        *gpa_out = (e2 & M_2M) | (gva & 0x1FFFFFULL);
        return true;
    }
    /* table descriptor -> L3 */
    uint64_t l3_pa = e2 & M_4K;
    if (l3_pa >= 0x100000000ULL) return false;
    uint64_t e3 = ((const uint64_t *)(uintptr_t)l3_pa)[i3];
    if ((e3 & 0b11) != 0b11) return false;          /* L3 page: 4 KiB */
    *gpa_out = (e3 & M_4K) | (gva & 0xFFFULL);
    return true;
}
#endif

/* ----- portable (both arches): byte-wise guest memory accessors over the
 * GVA->GPA walk above.  The guest_cr3/gva contract is arch-neutral; only
 * guest_gva_to_gpa differs.  The <4 GiB GPA guard mirrors the x86 NPT window
 * (npt_init maps 0..4 GiB); AArch64 guests below 4 GiB satisfy it too. ----- */
bool guest_read_gva(uint64_t guest_cr3, uint64_t gva, void *dst, size_t len) {
    uint8_t *out = (uint8_t *)dst;
    for (size_t i = 0; i < len; i++) {
        uint64_t gpa = 0;
        if (!guest_gva_to_gpa(guest_cr3, gva + i, &gpa)) return false;
        if (gpa >= 0x100000000ULL) return false;
        out[i] = *(const volatile uint8_t *)(uintptr_t)gpa;
    }
    return true;
}

bool guest_write_gva(uint64_t guest_cr3, uint64_t gva, const void *src, size_t len) {
    const uint8_t *in = (const uint8_t *)src;
    for (size_t i = 0; i < len; i++) {
        uint64_t gpa = 0;
        if (!guest_gva_to_gpa(guest_cr3, gva + i, &gpa)) return false;
        if (gpa >= 0x100000000ULL) return false;
        *(volatile uint8_t *)(uintptr_t)gpa = in[i];
    }
    return true;
}