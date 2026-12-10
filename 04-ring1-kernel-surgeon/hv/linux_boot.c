#include "linux_boot.h"

#if defined(__x86_64__)
/* m128: x86-64 multiboot2 guest discovery -- the original flow, byte-identical
 * under the guard (clang --target=x86_64 regression per retro #687). */

#define HV_ARENA_START 0x00200000ULL
#define HV_ARENA_END   0x00400000ULL

#define BOOT_PARAMS_PA 0x00600000ULL
#define CMDLINE_PA     0x00601000ULL
#define RSDP_COPY_PA   0x00602000ULL
#define GUEST_GDT_PA   0x00603000ULL
#define GUEST_STACK_PA 0x0060F000ULL
#define GUEST_PT_BASE  0x00610000ULL  // PML4 + PDPT + 4x PD = 6 pages (24 KiB)

#define INITRD_DEST_PA 0x08000000ULL  // 128 MiB
#define BOUNCE_BASE_PA 0x18000000ULL  // 384 MiB (safe temporary bounce area)

typedef struct __attribute__((packed)) {
    uint32_t type;
    uint32_t size;
} Mb2Tag;

typedef struct __attribute__((packed)) {
    uint32_t type;
    uint32_t size;
    uint32_t mod_start;
    uint32_t mod_end;
    char     cmdline[];
} Mb2TagModule;

typedef struct __attribute__((packed)) {
    uint32_t type;
    uint32_t size;
    uint32_t entry_size;
    uint32_t entry_version;
} Mb2TagMmap;

typedef struct __attribute__((packed)) {
    uint64_t addr;
    uint64_t len;
    uint32_t type;
    uint32_t zero;
} Mb2MmapEntry;

typedef struct __attribute__((packed)) {
    uint32_t type;
    uint32_t size;
    uint64_t fb_addr;
    uint32_t fb_pitch;
    uint32_t fb_width;
    uint32_t fb_height;
    uint8_t  fb_bpp;
    uint8_t  fb_type;
    uint16_t reserved;
    // RGB fields when fb_type == 1
    uint8_t  red_pos;
    uint8_t  red_mask_size;
    uint8_t  green_pos;
    uint8_t  green_mask_size;
    uint8_t  blue_pos;
    uint8_t  blue_mask_size;
} Mb2TagFb;

static bool str_contains(const char *hay, const char *needle) {
    size_t nlen = hv_strlen(needle);
    if (nlen == 0) return true;
    for (size_t i = 0; hay[i]; i++) {
        if (hv_strncmp(hay + i, needle, nlen) == 0) return true;
    }
    return false;
}

bool mb2_parse(uint64_t magic, uint64_t mbi_addr, BootAssets *out) {
    hv_memset(out, 0, sizeof(*out));
    if ((uint32_t)magic != MB2_BOOTLOADER_MAGIC) {
        kprintf("[MB2] ERROR: bad magic 0x%lx (expected 0x%x)\n", magic, MB2_BOOTLOADER_MAGIC);
        return false;
    }

    uint32_t total_size = *(const uint32_t *)(uintptr_t)mbi_addr;
    uint64_t cur = mbi_addr + 8;
    uint64_t end = mbi_addr + total_size;
    int mod_idx = 0;

    while (cur < end) {
        const Mb2Tag *tag = (const Mb2Tag *)(uintptr_t)cur;
        if (tag->type == 0) break;

        if (tag->type == 3) {
            // Module
            const Mb2TagModule *m = (const Mb2TagModule *)tag;
            uint32_t sz = m->mod_end - m->mod_start;
            kprintf("[MB2] Module %d: 0x%x..0x%x (%u bytes) \"%s\"\n",
                    mod_idx, m->mod_start, m->mod_end, sz, m->cmdline);
            if (str_contains(m->cmdline, "vmlinuz") || str_contains(m->cmdline, "kernel") ||
                (mod_idx == 0 && out->vmlinuz_addr == 0)) {
                out->vmlinuz_addr = m->mod_start;
                out->vmlinuz_size = sz;
            } else if (str_contains(m->cmdline, "initr") || mod_idx == 1) {
                out->initrd_addr = m->mod_start;
                out->initrd_size = sz;
            }
            mod_idx++;
        } else if (tag->type == 6) {
            // Memory map
            const Mb2TagMmap *mm = (const Mb2TagMmap *)tag;
            uint64_t ecur = cur + sizeof(Mb2TagMmap);
            uint64_t eend = cur + tag->size;
            while (ecur + sizeof(Mb2MmapEntry) <= eend && out->mmap_count < 64) {
                const Mb2MmapEntry *e = (const Mb2MmapEntry *)(uintptr_t)ecur;
                out->mmap[out->mmap_count].addr = e->addr;
                out->mmap[out->mmap_count].len  = e->len;
                out->mmap[out->mmap_count].type = e->type;
                out->mmap_count++;
                ecur += mm->entry_size;
            }
        } else if (tag->type == 8) {
            // Framebuffer
            const Mb2TagFb *fb = (const Mb2TagFb *)tag;
            out->fb.addr       = fb->fb_addr;
            out->fb.pitch      = fb->fb_pitch;
            out->fb.width      = fb->fb_width;
            out->fb.height     = fb->fb_height;
            out->fb.bpp        = fb->fb_bpp;
            if (fb->fb_type == 1) {
                out->fb.red_pos    = fb->red_pos;
                out->fb.red_size   = fb->red_mask_size;
                out->fb.green_pos  = fb->green_pos;
                out->fb.green_size = fb->green_mask_size;
                out->fb.blue_pos   = fb->blue_pos;
                out->fb.blue_size  = fb->blue_mask_size;
            }
            kprintf("[MB2] Framebuffer: %ux%ux%u pitch=%u @ 0x%lx (R:%u/%u G:%u/%u B:%u/%u)\n",
                    out->fb.width, out->fb.height, out->fb.bpp, out->fb.pitch, out->fb.addr,
                    out->fb.red_pos, out->fb.red_size,
                    out->fb.green_pos, out->fb.green_size,
                    out->fb.blue_pos, out->fb.blue_size);
        } else if (tag->type == 14 || tag->type == 15) {
            // ACPI RSDP (14 = v1 20B, 15 = v2 36B; prefer v2 if both present)
            uint32_t plen = tag->size - 8;
            if (tag->type == 15 || out->acpi_rsdp_src == 0) {
                out->acpi_rsdp_src = cur + 8;
                out->acpi_rsdp_len = plen;
                kprintf("[MB2] ACPI RSDP (tag %u, %u bytes) @ 0x%lx\n", tag->type, plen, out->acpi_rsdp_src);
            }
        }

        cur += (tag->size + 7U) & ~7U;
    }

    return out->vmlinuz_addr != 0 && out->vmlinuz_size > 1024;
}

typedef struct __attribute__((packed)) {
    uint64_t addr;
    uint64_t size;
    uint32_t type;
} E820Entry;

static void e820_push(E820Entry *tbl, uint8_t *cnt, uint64_t addr, uint64_t size, uint32_t type) {
    if (size == 0 || *cnt >= 126) return;
    tbl[*cnt].addr = addr;
    tbl[*cnt].size = size;
    tbl[*cnt].type = type;
    (*cnt)++;
}

static void e820_add_carved(E820Entry *tbl, uint8_t *cnt, uint64_t addr, uint64_t size, uint32_t type,
                            uint64_t cut_start, uint64_t cut_end, uint32_t cut_type) {
    uint64_t end = addr + size;
    if (type != 1 || end <= cut_start || addr >= cut_end) {
        e820_push(tbl, cnt, addr, size, type);
        return;
    }
    if (addr < cut_start) {
        e820_push(tbl, cnt, addr, cut_start - addr, type);
    }
    uint64_t cs = (addr > cut_start) ? addr : cut_start;
    uint64_t ce = (end < cut_end) ? end : cut_end;
    e820_push(tbl, cnt, cs, ce - cs, cut_type);
    if (end > cut_end) {
        e820_push(tbl, cnt, cut_end, end - cut_end, type);
    }
}

bool linux_prepare_guest(const BootAssets *assets, LinuxGuestInit *init_out) {
    // 1. Copy both Multiboot2 modules into a safe bounce area first so nothing overlaps
    uint64_t vml_bounce = BOUNCE_BASE_PA;
    uint64_t ird_bounce = (BOUNCE_BASE_PA + assets->vmlinuz_size + 0xFFFULL) & ~0xFFFULL;
    hv_memmove((void *)(uintptr_t)vml_bounce, (const void *)(uintptr_t)assets->vmlinuz_addr, assets->vmlinuz_size);
    if (assets->initrd_addr && assets->initrd_size) {
        hv_memmove((void *)(uintptr_t)ird_bounce, (const void *)(uintptr_t)assets->initrd_addr, assets->initrd_size);
    }

    const uint8_t *bz = (const uint8_t *)(uintptr_t)vml_bounce;
    if (*(const uint32_t *)(bz + 0x202) != 0x53726448U) { // "HdrS"
        kprintf("[LINUX] ERROR: invalid bzImage magic (expected HdrS)\n");
        return false;
    }

    uint16_t boot_proto = *(const uint16_t *)(bz + 0x206);
    uint8_t  setup_sects = bz[0x1F1];
    if (setup_sects == 0) setup_sects = 4;
    uint32_t payload_off = ((uint32_t)setup_sects + 1U) * 512U;
    uint32_t payload_len = assets->vmlinuz_size - payload_off;
    uint64_t pref_addr   = *(const uint64_t *)(bz + 0x258);
    uint32_t init_size   = *(const uint32_t *)(bz + 0x260);
    if (pref_addr == 0) pref_addr = 0x01000000ULL;

    kprintf("[LINUX] bzImage proto=0x%x setup_sects=%u payload=%u B pref_addr=0x%lx init_size=0x%x\n",
            boot_proto, setup_sects, payload_len, pref_addr, init_size);

    // 2. Copy protected-mode kernel payload to pref_addr (0x01000000) and initramfs to 0x08000000
    hv_memmove((void *)(uintptr_t)pref_addr, bz + payload_off, payload_len);
    if (assets->initrd_size) {
        hv_memmove((void *)(uintptr_t)INITRD_DEST_PA, (const void *)(uintptr_t)ird_bounce, assets->initrd_size);
    }

    // 3. Build boot_params ("zero page") at BOOT_PARAMS_PA (0x00600000)
    uint8_t *bp = (uint8_t *)(uintptr_t)BOOT_PARAMS_PA;
    hv_memset(bp, 0, 4096);

    // Copy setup_header [0x1F1 .. hdr_end)
    uint32_t hdr_end = 0x202U + bz[0x201];
    if (hdr_end < 0x268U) hdr_end = 0x268U;
    if (hdr_end > 0x290U) hdr_end = 0x290U;
    hv_memcpy(bp + 0x1F1, bz + 0x1F1, hdr_end - 0x1F1);

    // Command line at CMDLINE_PA (0x00601000)
    const char *cmdline =
        "console=tty0 console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 "
        "nokaslr nr_cpus=1 nosmp noapic_debug rdinit=/init";
    char *cmd_dst = (char *)(uintptr_t)CMDLINE_PA;
    hv_memset(cmd_dst, 0, 4096);
    hv_memcpy(cmd_dst, cmdline, hv_strlen(cmdline) + 1);

    // Patch boot_params.hdr fields (verified against linux-headers-5.15.0-185-generic)
    bp[0x210] = 0xFF;                                     // type_of_loader = undefined/custom
    bp[0x211] = (uint8_t)((bp[0x211] | 0x81) & ~0x20);    // LOADED_HIGH | CAN_USE_HEAP, clear QUIET
    *(uint32_t *)(bp + 0x218) = (uint32_t)INITRD_DEST_PA; // ramdisk_image
    *(uint32_t *)(bp + 0x21C) = assets->initrd_size;      // ramdisk_size
    *(uint32_t *)(bp + 0x228) = (uint32_t)CMDLINE_PA;     // cmd_line_ptr

    // 4. Populate screen_info (offset 0x000) for Linux built-in efifb!
    if (assets->fb.ready) {
        bp[0x07] = 80;                                    // orig_video_cols
        bp[0x0E] = 25;                                    // orig_video_lines
        bp[0x0F] = 0x70;                                  // orig_video_isVGA = VIDEO_TYPE_EFI
        *(uint16_t *)(bp + 0x12) = (uint16_t)assets->fb.width;
        *(uint16_t *)(bp + 0x14) = (uint16_t)assets->fb.height;
        *(uint16_t *)(bp + 0x16) = (uint16_t)assets->fb.bpp;
        *(uint32_t *)(bp + 0x18) = (uint32_t)assets->fb.addr;
        *(uint32_t *)(bp + 0x1C) = assets->fb.pitch * assets->fb.height; // lfb_size in bytes (EFI)
        *(uint16_t *)(bp + 0x24) = (uint16_t)assets->fb.pitch;
        bp[0x26] = assets->fb.red_size;
        bp[0x27] = assets->fb.red_pos;
        bp[0x28] = assets->fb.green_size;
        bp[0x29] = assets->fb.green_pos;
        bp[0x2A] = assets->fb.blue_size;
        bp[0x2B] = assets->fb.blue_pos;
        bp[0x2C] = 8;
        bp[0x2D] = 24;
        uint32_t caps = 0x01; // VIDEO_CAPABILITY_SKIP_QUIRKS
        if (assets->fb.addr >> 32) {
            caps |= 0x02;     // VIDEO_CAPABILITY_64BIT_BASE
            *(uint32_t *)(bp + 0x3A) = (uint32_t)(assets->fb.addr >> 32);
        }
        *(uint32_t *)(bp + 0x36) = caps;
    }

    // 5. Copy ACPI RSDP to safe guest-accessible page (RSDP_COPY_PA = 0x00602000)
    if (assets->acpi_rsdp_src && assets->acpi_rsdp_len > 0 && assets->acpi_rsdp_len <= 4096) {
        hv_memset((void *)(uintptr_t)RSDP_COPY_PA, 0, 4096);
        hv_memcpy((void *)(uintptr_t)RSDP_COPY_PA,
                  (const void *)(uintptr_t)assets->acpi_rsdp_src,
                  assets->acpi_rsdp_len);
        *(uint64_t *)(bp + 0x070) = RSDP_COPY_PA; // boot_params.acpi_rsdp_addr
    }

    // 6. Populate E820 table (offset 0x2D0), carving out Ring -1 arena (0x00200000..0x00600000)
    //    as E820_RESERVED (type 2) and RSDP copy (0x00602000..0x00603000) as E820_ACPI (type 3)
    E820Entry tmp1[128], tmp2[128];
    uint8_t tmp1_cnt = 0, tmp2_cnt = 0;
    for (uint32_t i = 0; i < assets->mmap_count; i++) {
        // Hide >= 4 GiB (2 GiB NVDIMM holding MiniCPM5-2B weights!) completely from Linux E820
        if (assets->mmap[i].addr >= 0x100000000ULL) continue;
        e820_add_carved(tmp1, &tmp1_cnt,
                        assets->mmap[i].addr, assets->mmap[i].len, assets->mmap[i].type,
                        HV_ARENA_START, HV_ARENA_END, 2);
    }
    // Also carve 64 MiB Ring -1 LLM runtime arena (0x70000000..0x73FFFFFF) as E820_RESERVED
    for (uint8_t i = 0; i < tmp1_cnt; i++) {
        e820_add_carved(tmp2, &tmp2_cnt,
                        tmp1[i].addr, tmp1[i].size, tmp1[i].type,
                        0x70000000ULL, 0x74000000ULL, 2);
    }
    E820Entry *e820 = (E820Entry *)(bp + 0x2D0);
    uint8_t final_cnt = 0;
    for (uint8_t i = 0; i < tmp2_cnt; i++) {
        e820_add_carved(e820, &final_cnt,
                        tmp2[i].addr, tmp2[i].size, tmp2[i].type,
                        RSDP_COPY_PA, RSDP_COPY_PA + 0x1000ULL, 3);
    }
    bp[0x1E8] = final_cnt;
    kprintf("[LINUX] E820 entries=%u (Ring -1 0x%lx..0x%lx marked RESERVED)\n",
            final_cnt, HV_ARENA_START, HV_ARENA_END);

    // 7. Build clean guest GDT at GUEST_GDT_PA (0x00603000)
    uint64_t *ggdt = (uint64_t *)(uintptr_t)GUEST_GDT_PA;
    hv_memset(ggdt, 0, 4096);
    ggdt[0] = 0x0000000000000000ULL; // 0x00 null
    ggdt[1] = 0x00AF9A000000FFFFULL; // 0x08 64-bit code
    ggdt[2] = 0x00CF92000000FFFFULL; // 0x10 64-bit data
    ggdt[3] = 0x00008B0000000067ULL; // 0x18 64-bit TSS (busy)
    ggdt[4] = 0x0000000000000000ULL;

    // 8. Build initial 64-bit identity guest page tables (0..4 GiB via 2 MiB pages) at GUEST_PT_BASE
    uint64_t *gpml4 = (uint64_t *)(uintptr_t)(GUEST_PT_BASE + 0x0000);
    uint64_t *gpdpt = (uint64_t *)(uintptr_t)(GUEST_PT_BASE + 0x1000);
    uint64_t *gpd   = (uint64_t *)(uintptr_t)(GUEST_PT_BASE + 0x2000);
    hv_memset(gpml4, 0, 6 * 4096);

    gpml4[0] = (uint64_t)(uintptr_t)gpdpt | 0x03ULL;
    for (uint64_t g = 0; g < 4; g++) {
        uint64_t *pd = gpd + g * 512;
        gpdpt[g] = (uint64_t)(uintptr_t)pd | 0x03ULL;
        for (uint64_t i = 0; i < 512; i++) {
            pd[i] = ((g << 30) | (i << 21)) | 0x83ULL;
        }
    }

    init_out->entry_rip        = pref_addr + 0x200ULL; // Linux 64-bit startup_64!
    init_out->boot_params_pa   = BOOT_PARAMS_PA;
    init_out->guest_cr3        = (uint64_t)(uintptr_t)gpml4;
    init_out->guest_gdtr_base  = GUEST_GDT_PA;
    init_out->guest_gdtr_limit = 5 * 8 - 1;
    init_out->guest_rsp        = GUEST_STACK_PA;
    return true;
}

#elif defined(__aarch64__)
/* =====================================================================
 * m128: ARM64 guest-boot assets -- DTB + kernel Image discovery.
 *
 * The x86 original discovers the guest via multiboot2.  ARM64 has no
 * multiboot2: the caller (boot.S / future hv_main) supplies the DTB address
 * (qemu -kernel passes it in x0, or a synthesized blob) and the guest Image
 * address/size.  This file verifies the Image header, walks the DTB for
 * /memory and /chosen initrd, and computes the guest initial state for
 * ERET-to-EL1 entry.
 *
 * Image header (Documentation/arm64/booting.rst; little-endian on the wire):
 *   0x00 "MZ" (PE/EFI header) or code0;  0x08 text_offset (u32);
 *   0x10 image_size (u64);  0x18 flags (u64);  0x38 magic "ARM\x64" (u32).
 * Entry (qemu in_asm trace on the real 05 vmlinuz): ERET to image_base + 0 --
 * the MZ bytes decode as ccmp and fall through to a branch at offset 4 into
 * the kernel entry stub.  DTB is big-endian (fdt spec); x0=dtb, x1-x3=0.
 * ===================================================================== */

#define FDT_MAGIC        0xD00DFEEDU
#define FDT_BEGIN_NODE   0x1U
#define FDT_END_NODE     0x2U
#define FDT_PROP         0x3U
#define FDT_NOP          0x4U
#define FDT_END          0x9U

#define ARM64_IMG_MAGIC  0x644D5241U   /* "ARM\x64" at Image offset 0x38 */

/* Fallback RAM map when no usable DTB /memory: qemu -M virt DRAM. */
#define ARM64_RAM_BASE   0x40000000ULL
#define ARM64_RAM_SIZE   0x20000000ULL /* 512 MiB (matches the test -m 512M) */

/* m136: the guest's usable RAM starts ABOVE the hypervisor image+.bss (which
 * ends at kernel_end ~ 0x402a2000).  Handing Linux the low range makes it
 * place its boot stack on npt_l2 -- the stage-2 L2 table -- and corrupt the
 * guest's paging, so the DTB /memory excludes the hypervisor. */
#define GUEST_MEM_BASE   0x40300000ULL

/* DTB fields are big-endian; the host is little-endian. */
static uint32_t fdt_rd32(const void *p) {
    uint32_t v; hv_memcpy(&v, p, 4); return __builtin_bswap32(v);
}
static uint64_t fdt_rd64(const void *p) {
    uint64_t v; hv_memcpy(&v, p, 8); return __builtin_bswap64(v);
}

/* ----- m136: synthesize the guest DTB when qemu -kernel delivered x0=0.
 * qemu 10.0.13 (Debian) boots an ELF -kernel with x0=0 and leaves no DTB in
 * RAM (`-dtb FILE`, `dumpdtb=` behave identically), so the real guest has
 * nothing to walk and faults on its first linear-map access.  These helpers
 * build the nodes `qemu -M virt,dumpdtb` emits (linux,dummy-virt): /memory,
 * /psci, the PL011 console, the GICv2, /cpus, the arch timer, the fixed clock
 * the UART `clocks` phandle needs, /aliases, /chosen/stdout-path.  Layout:
 * 40-byte header at 0, empty reservation block at 0x28, property-name strings
 * at 0x30, then the struct block.  Cells big-endian (fdt spec).  Returns the
 * DTB address (== (uintptr_t)g_synth_dtb). ----- */
#define SYNTH_DTB_CAP 8192
static uint8_t g_synth_dtb[SYNTH_DTB_CAP] __attribute__((aligned(8)));

#define FDT_PH_CLK 0x8000u   /* apb-pclk fixed-clock phandle */
#define FDT_PH_CPU 0x8001u   /* boot cpu phandle */
#define FDT_PH_GIC 0x8002u   /* GICv2 phandle (root interrupt-parent) */

static void fdt_wr32(uint8_t *p, uint32_t v) {
    uint32_t b = __builtin_bswap32(v);
    hv_memcpy(p, &b, 4);
}
/* FDT_BEGIN_NODE (0x1) + inline NUL-padded node name. */
static uint8_t *fdt_node(uint8_t *p, const char *name) {
    fdt_wr32(p, 0x1u); p += 4;
    while (*name) *p++ = (uint8_t)*name++;
    *p++ = 0;
    while ((uintptr_t)p & 3u) *p++ = 0;
    return p;
}
static uint8_t *fdt_endn(uint8_t *p) { fdt_wr32(p, 0x2u); return p + 4; }
/* FDT_PROP (0x3): len, nameoff, value (padded to 4). */
static uint8_t *fdt_prop_blob(uint8_t *p, uint32_t nameoff,
                              const void *data, uint32_t len) {
    fdt_wr32(p, 0x3u); fdt_wr32(p + 4, len); fdt_wr32(p + 8, nameoff);
    p += 12;
    hv_memcpy(p, data, len); p += len;
    while ((uintptr_t)p & 3u) *p++ = 0;
    return p;
}
static uint8_t *fdt_prop_str(uint8_t *p, uint32_t nameoff, const char *s) {
    uint32_t len = 0;
    while (s[len]) len++;
    return fdt_prop_blob(p, nameoff, s, len + 1);
}
static uint8_t *fdt_prop_u32(uint8_t *p, uint32_t nameoff,
                             const uint32_t *vals, uint32_t n) {
    /* m136: DTB numeric values are big-endian, but fdt_prop_blob's raw
     * hv_memcpy copied them host-endian (LE on this Pi4 host) -- tokens/len/
     * nameoff went through fdt_wr32 (bswap) while the values did not, so the
     * kernel read every u32/u64 byte-swapped (#address-cells=0x02000000,
     * reg cells garbage).  Emit header + each value via fdt_wr32.  n*4 is
     * always 4-aligned, so no value padding is needed. */
    fdt_wr32(p, 0x3u); fdt_wr32(p + 4, n * 4u); fdt_wr32(p + 8, nameoff);
    p += 12;
    for (uint32_t i = 0; i < n; i++) {
        fdt_wr32(p, vals[i]);
        p += 4;
    }
    return p;
}
static uint8_t *fdt_prop_empty(uint8_t *p, uint32_t nameoff) {
    return fdt_prop_blob(p, nameoff, "", 0);
}
/* append a NUL-terminated string to the strings block; returns new cursor */
static uint8_t *fdt_addstr(uint8_t *dst, const char *s) {
    while (*s) *dst++ = (uint8_t)*s++;
    *dst++ = 0;
    return dst;
}

/* m137: guest initrd.  qemu -device loader places the Debian modules
 * initramfs (05-ebpf-jev/testbed/initrd, cpio newc) at GUEST_INITRD_PA --
 * guest RAM above the kernel image and clear of the guest stack -- and
 * fdt_build_synth advertises it through linux,initrd-start/end so the kernel
 * unpacks it; init=/jev-init on the virtio-blk root.ext4 then reaches
 * userspace.  Size is the file's byte count (qemu loads exactly it). */
#define GUEST_INITRD_PA    0x5A000000ULL
#define GUEST_INITRD_SIZE  37173289u

static uint64_t fdt_build_synth(void) {
    uint8_t *dtb = g_synth_dtb;
    /* m136: memreserve map lives at 0x28 (one 16-byte {0,0} terminator, so
     * 0x28..0x38); strings must start at 0x38 or they clobber the terminator's
     * size field and the kernel's elfcorehdr fdt_mem_rsv scan reads string
     * bytes as a giant reservation and never sees size==0. */
    uint8_t *str = dtb + 0x38;
    /* --- property-name strings; FDT_PROP nameoff is relative to the strings
     * block (off_dt_strings == 0x38) --- */
#define S(field, lit) uint32_t field = (uint32_t)(str - (dtb + 0x38)); \
                      str = fdt_addstr(str, lit);
    S(o_acells,   "#address-cells");
    S(o_scells,   "#size-cells");
    S(o_iparent,  "interrupt-parent");
    S(o_dmacoh,   "dma-coherent");
    S(o_compat,   "compatible");
    S(o_model,    "model");
    S(o_method,   "method");
    S(o_migrate,  "migrate");
    S(o_con,      "cpu_on");
    S(o_coff,     "cpu_off");
    S(o_csusp,    "cpu_suspend");
    S(o_reg,      "reg");
    S(o_dtype,    "device_type");
    S(o_intr,     "interrupts");
    S(o_clknmes,  "clock-names");
    S(o_clks,     "clocks");
    S(o_phnd,     "phandle");
    S(o_icells,   "#interrupt-cells");
    S(o_intrctl,  "interrupt-controller");
    S(o_ranges,   "ranges");
    S(o_alwayson, "always-on");
    S(o_clkout,   "clock-output-names");
    S(o_clkmfrq,  "clock-frequency");
    S(o_ccells,   "#clock-cells");
    S(o_serial0,  "serial0");
    S(o_stdout,   "stdout-path");
    S(o_irdstart, "linux,initrd-start");
    S(o_irdend,   "linux,initrd-end");
    S(o_bootargs, "bootargs");
#undef S
    uint32_t size_strings = (uint32_t)(str - (dtb + 0x38));
    /* DTB spec: off_dt_struct must be a multiple of 4.  The struct block
     * follows the strings block, so round the strings size up; the extra NUL
     * bytes are never read as property names. */
    size_strings = (size_strings + 3u) & ~3u;

    /* --- struct block (right after the strings) --- */
    uint8_t *p = dtb + 0x38 + size_strings;
    const uint32_t ac2[1] = {2}, sc2[1] = {2}, ac1[1] = {1}, sc0[1] = {0};
    const uint32_t ic3[1] = {3}, cc0[1] = {0}, cpu_reg[1] = {0};
    const uint32_t gic_ph = FDT_PH_GIC, cpu_ph = FDT_PH_CPU, clk_ph = FDT_PH_CLK;
    const uint32_t mem_reg[4] = {0, (uint32_t)GUEST_MEM_BASE, 0,
                                 (uint32_t)(ARM64_RAM_BASE + ARM64_RAM_SIZE
                                            - GUEST_MEM_BASE)};
    const uint32_t uart_reg[4] = {0, 0x9000000u, 0, 0x1000u};
    const uint32_t uart_irq[3] = {0, 1, 4};
    const uint32_t gic_irq[3]  = {1, 9, 4};
    const uint32_t clk2[2]     = {clk_ph, clk_ph};
    const uint32_t gic_reg[16] = {0,0x8000000u,0,0x10000u, 0,0x8010000u,0,0x10000u,
                                  0,0x8030000u,0,0x10000u, 0,0x8040000u,0,0x10000u};
    const uint32_t timer_irq[12] = {1,0x0d,0x104, 1,0x0e,0x104,
                                    1,0x0b,0x104, 1,0x0a,0x104};
    const uint32_t clk_mfrq[1] = {0x16e3600u};
    const uint32_t psci_on[1]   = {0xc4000003u}, psci_off[1] = {0x84000002u};
    const uint32_t psci_susp[1] = {0xc4000001u}, psci_mig[1] = {0xc4000005u};
    static const char psci_compat[]   = "arm,psci-1.0\0arm,psci-0.2\0arm,psci";
    static const char pl011_compat[]  = "arm,pl011\0arm,primecell";
    static const char timer_compat[]  = "arm,armv8-timer\0arm,armv7-timer";
    static const char clk_names[]     = "uartclk\0apb_pclk";

    /* root */
    p = fdt_node(p, "");
    p = fdt_prop_u32(p, o_acells,  ac2, 1);
    p = fdt_prop_u32(p, o_scells,  sc2, 1);
    p = fdt_prop_u32(p, o_iparent, &gic_ph, 1);
    p = fdt_prop_empty(p, o_dmacoh);
    p = fdt_prop_str(p, o_compat, "linux,dummy-virt");
    p = fdt_prop_str(p, o_model,  "linux,dummy-virt");

    /* /psci */
    p = fdt_node(p, "psci");
    p = fdt_prop_str(p, o_method, "smc");
    p = fdt_prop_blob(p, o_compat, psci_compat, sizeof(psci_compat));
    p = fdt_prop_u32(p, o_migrate, psci_mig,  1);
    p = fdt_prop_u32(p, o_con,     psci_on,   1);
    p = fdt_prop_u32(p, o_coff,    psci_off,  1);
    p = fdt_prop_u32(p, o_csusp,   psci_susp, 1);
    p = fdt_endn(p);

    /* /memory@40300000 -- starts above the hypervisor (GUEST_MEM_BASE) */
    p = fdt_node(p, "memory@40300000");
    p = fdt_prop_u32(p, o_reg,    mem_reg, 4);
    p = fdt_prop_str(p, o_dtype, "memory");
    p = fdt_endn(p);

    /* /pl011@9000000 */
    p = fdt_node(p, "pl011@9000000");
    p = fdt_prop_blob(p, o_compat, pl011_compat, sizeof(pl011_compat));
    p = fdt_prop_u32(p, o_reg,    uart_reg, 4);
    p = fdt_prop_u32(p, o_intr,   uart_irq, 3);
    p = fdt_prop_blob(p, o_clknmes, clk_names, sizeof(clk_names));
    p = fdt_prop_u32(p, o_clks,   clk2, 2);
    p = fdt_endn(p);

    /* /intc@8000000 (GICv2) */
    p = fdt_node(p, "intc@8000000");
    p = fdt_prop_str(p, o_compat, "arm,cortex-a15-gic");
    p = fdt_prop_u32(p, o_reg,    gic_reg, 16);
    p = fdt_prop_u32(p, o_intr,   gic_irq, 3);
    p = fdt_prop_u32(p, o_phnd,   &gic_ph, 1);
    p = fdt_prop_u32(p, o_acells, ac2, 1);
    p = fdt_prop_u32(p, o_scells, sc2, 1);
    p = fdt_prop_u32(p, o_icells, ic3, 1);
    p = fdt_prop_empty(p, o_intrctl);
    p = fdt_prop_empty(p, o_ranges);
    p = fdt_endn(p);

    /* /cpus */
    p = fdt_node(p, "cpus");
    p = fdt_prop_u32(p, o_acells, ac1, 1);
    p = fdt_prop_u32(p, o_scells, sc0, 1);
    p = fdt_node(p, "cpu@0");
    p = fdt_prop_str(p, o_dtype,  "cpu");
    p = fdt_prop_u32(p, o_reg,    cpu_reg, 1);
    p = fdt_prop_str(p, o_compat, "arm,cortex-a72");
    p = fdt_prop_u32(p, o_phnd,   &cpu_ph, 1);
    p = fdt_endn(p);
    p = fdt_endn(p);

    /* /timer */
    p = fdt_node(p, "timer");
    p = fdt_prop_blob(p, o_compat, timer_compat, sizeof(timer_compat));
    p = fdt_prop_u32(p, o_intr,   timer_irq, 12);
    p = fdt_prop_empty(p, o_alwayson);
    p = fdt_endn(p);

    /* /apb-pclk */
    p = fdt_node(p, "apb-pclk");
    p = fdt_prop_str(p, o_compat, "fixed-clock");
    p = fdt_prop_u32(p, o_ccells, cc0, 1);
    p = fdt_prop_u32(p, o_clkmfrq, clk_mfrq, 1);
    p = fdt_prop_str(p, o_clkout, "clk24mhz");
    p = fdt_prop_u32(p, o_phnd,   &clk_ph, 1);
    p = fdt_endn(p);

    /* /aliases */
    p = fdt_node(p, "aliases");
    p = fdt_prop_str(p, o_serial0, "/pl011@9000000");
    p = fdt_endn(p);

    /* m138: virtio-mmio transports for the guest's virtio-blk (root.ext4) and
     * virtio-9p (workspace) devices.  qemu -device virtio-*-device attach to
     * the virtio-mmio buses in DECREASING-base order (hw/arm/virt.c
     * create_virtio_devices: first -device -> highest bus), so blk -> i=31
     * (0x0a003e00, SPI 16+31=47) and 9p -> i=30 (0x0a003c00, SPI 46).  Node
     * format replicates create_fdt (compatible/reg/interrupts/dma-coherent,
     * SPI type 0 + EDGE_LO_HI flag 4); interrupt-parent is inherited from the
     * root's <&gic>.  Without these nodes the synth DTB described no virtio
     * device, the guest's virtio_mmio driver never bound, /dev/vda never
     * appeared, and the initramfs init panicked ("ALERT! /dev/vda does not
     * exist") into the panic=1 reboot loop. */
    {
        const uint32_t blk_reg[4] = {0, 0x0a003e00u, 0, 0x200u};
        const uint32_t blk_irq[3] = {0, 47, 4};
        const uint32_t p9_reg[4]  = {0, 0x0a003c00u, 0, 0x200u};
        const uint32_t p9_irq[3]  = {0, 46, 4};
        p = fdt_node(p, "virtio_mmio@0a003e00");
        p = fdt_prop_str(p, o_compat, "virtio,mmio");
        p = fdt_prop_u32(p, o_reg, blk_reg, 4);
        p = fdt_prop_u32(p, o_intr, blk_irq, 3);
        p = fdt_prop_empty(p, o_dmacoh);
        p = fdt_endn(p);
        p = fdt_node(p, "virtio_mmio@0a003c00");
        p = fdt_prop_str(p, o_compat, "virtio,mmio");
        p = fdt_prop_u32(p, o_reg, p9_reg, 4);
        p = fdt_prop_u32(p, o_intr, p9_irq, 3);
        p = fdt_prop_empty(p, o_dmacoh);
        p = fdt_endn(p);
    }

    /* /chosen */
    p = fdt_node(p, "chosen");
    p = fdt_prop_str(p, o_stdout, "/pl011@9000000");
    /* m136: linux,initrd-start/end = 0 (no initrd).  Two jobs: (a) the
     * kernel reads start==end==0 as "no initrd"; (b) each is an 8-byte zero
     * value, giving the struct block the 8-consecutive-zero-byte window the
     * kernel's elfcorehdr reservation scan needs to terminate -- that scan
     * walks the struct block one byte at a time checking 16-byte windows and
     * stops at the first whose high 8 bytes are zero; the synth DTB's
     * longest zero run was 7 bytes, so it ran off the end and looped forever
     * (the m136 silent-hang). */
    /* m137: real initrd (GUEST_INITRD_PA).  Each u64 is two big-endian u32
     * cells, high first.  bootargs mirrors testbed/run_vm.sh minus the 9p
     * share: serial console + virtio-blk root + explicit init + boot job. */
    const uint32_t ird_start[2] = {0, (uint32_t)GUEST_INITRD_PA};
    const uint32_t ird_end[2] =
        {0, (uint32_t)(GUEST_INITRD_PA + GUEST_INITRD_SIZE)};
    p = fdt_prop_u32(p, o_irdstart, ird_start, 2);
    p = fdt_prop_u32(p, o_irdend,   ird_end,   2);
    p = fdt_prop_str(p, o_bootargs,
                     "console=ttyAMA0 root=/dev/vda rw init=/jev-init "
                     "jev_job=boot panic=1");
    p = fdt_endn(p);

    p = fdt_endn(p);                 /* root */
    fdt_wr32(p, 0x9u); p += 4;        /* FDT_END */

    uint32_t off_struct = 0x38 + size_strings;
    uint32_t size_struct = (uint32_t)(p - (dtb + off_struct));
    fdt_wr32(dtb + 0x00, 0xD00DFEEDu);          /* magic */
    fdt_wr32(dtb + 0x04, off_struct + size_struct); /* totalsize */
    fdt_wr32(dtb + 0x08, off_struct);           /* off_dt_struct */
    fdt_wr32(dtb + 0x0C, 0x38);                 /* off_dt_strings */
    fdt_wr32(dtb + 0x10, 0x28);                 /* off_mem_rsvmap */
    fdt_wr32(dtb + 0x14, 0x11);                 /* version */
    fdt_wr32(dtb + 0x18, 0x10);                 /* last_comp_version */
    fdt_wr32(dtb + 0x1C, 0);                    /* boot_cpuid_phys */
    fdt_wr32(dtb + 0x20, size_strings);         /* size_dt_strings */
    fdt_wr32(dtb + 0x24, size_struct);          /* size_dt_struct */
    fdt_wr32(dtb + 0x28, 0); fdt_wr32(dtb + 0x2C, 0); /* empty resv block */
    fdt_wr32(dtb + 0x30, 0); fdt_wr32(dtb + 0x34, 0); /* (size field too) */
    return (uint64_t)(uintptr_t)dtb;
}

/* Walk the DTB struct block; fill mmap (/memory reg) + initrd (/chosen).
 * True = structurally valid (magic ok, walked to FDT_END); a valid DTB with
 * no /memory leaves mmap_count == 0 and the caller falls back.  Cell widths
 * come from the root node's #address-cells/#size-cells (default 2/2, what
 * qemu virt and the test's synthetic DTB both use). */
static bool fdt_scan(uint64_t dtb, BootAssets *out) {
    const uint8_t *b = (const uint8_t *)(uintptr_t)dtb;
    uint32_t magic = fdt_rd32(b);
    if (magic != FDT_MAGIC) {
        kprintf("[LBOOT] DTB bad magic 0x%08x at 0x%lx\n", magic, dtb);
        return false;
    }
    uint32_t totalsize = fdt_rd32(b + 0x04);
    uint32_t off_str   = fdt_rd32(b + 0x0C);
    uint32_t sz_struct = fdt_rd32(b + 0x24);
    if (totalsize < 40 || sz_struct == 0 || off_str == 0) {
        kprintf("[LBOOT] DTB bad sizes (total=%u struct=%u strings=%u)\n",
                totalsize, sz_struct, off_str);
        return false;
    }
    const uint8_t *st   = b + fdt_rd32(b + 0x08);
    const uint8_t *send = st + sz_struct;
    const uint8_t *strs = b + off_str;

    uint32_t depth = 0, acells = 2, scells = 2;
    bool at_root = false, at_memory = false, at_chosen = false;

    const uint8_t *p = st;
    while (p + 4 <= send) {
        uint32_t tok = fdt_rd32(p); p += 4;
        if (tok == FDT_BEGIN_NODE) {
            const char *name = (const char *)p;
            size_t nlen = hv_strlen(name);
            p += (uint32_t)((nlen + 1 + 3) & ~3U);            /* NUL + 4-align */
            depth++;
            at_root   = (depth == 1 && name[0] == '\0');      /* root node: "" */
            /* DTB memory nodes carry a unit address ("memory@40300000");
             * match the name prefix so the synthesized node is recognized. */
            at_memory = (depth == 2 && hv_strncmp(name, "memory", 6) == 0 &&
                         (name[6] == '\0' || name[6] == '@'));
            at_chosen = (depth == 2 && hv_strcmp(name, "chosen") == 0);
        } else if (tok == FDT_END_NODE) {
            if (depth > 0) depth--;
            at_root = at_memory = at_chosen = false;
        } else if (tok == FDT_PROP) {
            if (p + 8 > send) break;
            uint32_t plen = fdt_rd32(p);
            uint32_t poff = fdt_rd32(p + 4);
            p += 8;
            const char *pname = (const char *)(strs + poff);
            if (at_root && hv_strcmp(pname, "#address-cells") == 0 && plen >= 4) {
                acells = fdt_rd32(p);
            } else if (at_root && hv_strcmp(pname, "#size-cells") == 0 && plen >= 4) {
                scells = fdt_rd32(p);
            } else if (at_memory && hv_strcmp(pname, "reg") == 0) {
                uint32_t stride = (acells + scells) * 4;
                for (uint32_t o = 0; stride && o + stride <= plen &&
                                 out->mmap_count < 64; o += stride) {
                    uint64_t addr = 0, len = 0;
                    for (uint32_t c = 0; c < acells; c++)
                        addr = (addr << 32) | fdt_rd32(p + o + c * 4);
                    for (uint32_t c = 0; c < scells; c++)
                        len = (len << 32) | fdt_rd32(p + o + acells * 4 + c * 4);
                    out->mmap[out->mmap_count].addr = addr;
                    out->mmap[out->mmap_count].len  = len;
                    out->mmap[out->mmap_count].type = 1;      /* available */
                    out->mmap_count++;
                }
            } else if (at_chosen && hv_strcmp(pname, "linux,initrd-start") == 0) {
                out->initrd_addr = (plen >= 8) ? fdt_rd64(p) : fdt_rd32(p);
            } else if (at_chosen && hv_strcmp(pname, "linux,initrd-end") == 0) {
                uint64_t end = (plen >= 8) ? fdt_rd64(p) : fdt_rd32(p);
                if (end >= out->initrd_addr)
                    out->initrd_size = (uint32_t)(end - out->initrd_addr);
            }
            p += (plen + 3) & ~3U;
        } else if (tok == FDT_END) {
            return true;
        } else if (tok == FDT_NOP) {
            continue;
        } else {
            kprintf("[LBOOT] DTB unknown token 0x%x at struct+0x%lx\n",
                    tok, (uint64_t)(p - st - 4));
            return false;
        }
    }
    kprintf("[LBOOT] DTB struct block ended without FDT_END\n");
    return false;
}

bool linux_boot_init(uint64_t dtb_addr, uint64_t image_addr, uint32_t image_size,
                     BootAssets *out) {
    hv_memset(out, 0, sizeof(*out));
    /* m136: qemu -kernel delivered x0=0 (no DTB in RAM on this qemu build);
     * synthesize the machine description so the guest has one to walk. */
    if (dtb_addr == 0) {
        dtb_addr = fdt_build_synth();
        const uint8_t *h = (const uint8_t *)(uintptr_t)dtb_addr;
        uint32_t os = fdt_rd32(h + 8);
        kprintf("[LBOOT] synth dtb @0x%lx magic=%08x struct@0x%x str@0x%x "
                "szstr=%u szstruct=%u tok0=%08x tok8=%08x\n",
                dtb_addr, fdt_rd32(h), os, fdt_rd32(h + 0xC),
                fdt_rd32(h + 0x20), fdt_rd32(h + 0x24),
                fdt_rd32(h + os), fdt_rd32(h + os + 8));
    }
    out->dtb_addr = dtb_addr;

    /* 1. guest kernel Image: verify the header, record addr/size.
     * image_size: caller-known size, or 0 to take it from the header
     * (>= 64 readable bytes must exist at image_addr). */
    if (image_addr == 0 || (image_size != 0 && image_size < 64)) {
        kprintf("[LBOOT] ERROR: no guest Image (addr=0x%lx size=%u)\n",
                image_addr, image_size);
        return false;
    }
    const uint8_t *img = (const uint8_t *)(uintptr_t)image_addr;
    uint32_t magic, text_offset;
    uint64_t img_size, flags;
    hv_memcpy(&magic,       img + 0x38, 4);      /* Image header is LE */
    hv_memcpy(&text_offset, img + 0x08, 4);
    hv_memcpy(&img_size,    img + 0x10, 8);
    hv_memcpy(&flags,       img + 0x18, 8);
    if (magic != ARM64_IMG_MAGIC) {
        kprintf("[LBOOT] ERROR: bad Image magic 0x%08x (expected ARM\\x64)\n", magic);
        return false;
    }
    bool pe = (img[0] == 'M' && img[1] == 'Z');
    kprintf("[LBOOT] Image @0x%lx: %s text_offset=0x%x image_size=%lx flags=0x%lx\n",
            image_addr, pe ? "PE" : "raw", text_offset, img_size, flags);
    if (img_size != 0 && image_size != 0 && (uint64_t)image_size != img_size)
        kprintf("[LBOOT] WARN: caller size %u != header image_size %lx\n",
                image_size, img_size);
    out->vmlinuz_addr = image_addr;
    out->vmlinuz_size = image_size ? image_size : (uint32_t)img_size;

    /* 2. memory map + initrd from the DTB (qemu-generated or synthesized). */
    if (dtb_addr != 0)
        fdt_scan(dtb_addr, out);

    /* 3. fallback: no usable /memory -> qemu virt DRAM defaults. */
    if (out->mmap_count == 0) {
        kprintf("[LBOOT] WARN: no DTB /memory -- falling back to virt RAM "
                "0x%lx+0x%lx\n", ARM64_RAM_BASE, ARM64_RAM_SIZE);
        out->mmap[0].addr = ARM64_RAM_BASE;
        out->mmap[0].len  = ARM64_RAM_SIZE;
        out->mmap[0].type = 1;
        out->mmap_count   = 1;
    }
    return true;
}

bool linux_prepare_guest(const BootAssets *assets, LinuxGuestInit *init_out) {
    if (assets->vmlinuz_addr == 0) {
        kprintf("[LBOOT] ERROR: linux_prepare_guest with no vmlinuz\n");
        return false;
    }
    /* Entry: image base + 0 (code0).  MZ decodes as ccmp and falls through to
     * the branch at offset 4 -> kernel entry stub (qemu in_asm proven).
     * x0=dtb, x1-x3=0 per booting.rst; the guest head.S raises EL1 itself. */
    init_out->entry    = assets->vmlinuz_addr;
    init_out->dtb_addr = assets->dtb_addr;

    /* Guest SP_EL1: top of the last RAM entry minus one page -- program-
     * derived so it tracks any -m size.  The kernel leaves the entry stack
     * early in head.S; the full-boot milestone verifies no memblock clash. */
    if (assets->mmap_count > 0) {
        uint32_t last = assets->mmap_count - 1;
        init_out->guest_sp = assets->mmap[last].addr + assets->mmap[last].len
                             - 0x10000ULL;
    } else {
        init_out->guest_sp = ARM64_RAM_BASE + ARM64_RAM_SIZE - 0x10000ULL;
    }
    kprintf("[LBOOT] guest ready: entry=0x%lx dtb=0x%lx sp=0x%lx (x1-x3=0)\n",
            init_out->entry, init_out->dtb_addr, init_out->guest_sp);
    return true;
}

#endif /* __x86_64__ multiboot2 / __aarch64__ DTB+Image */
