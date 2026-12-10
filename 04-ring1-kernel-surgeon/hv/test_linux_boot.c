/* test_linux_boot.c -- m128: ARM64 linux_boot rewrite test.
 *
 * Verifies, against the REAL 64-byte guest Image header (generated from
 * 05-ebpf-jev/testbed/vmlinuz, see test_linux_boot_image.h) and a synthetic
 * big-endian DTB:
 *   T1  Image header parse: magic/text_offset/image_size; vmlinuz_size echoed
 *       from the header (expectation read from the same bytes -- #316 rule)
 *   T2  mutation: corrupted magic rejected (test must have teeth, #302)
 *   T3  truncated image (< 64 B) rejected
 *   T4  synthetic DTB round-trip: /memory reg -> mmap, /chosen initrd,
 *       root #address-cells/#size-cells honored, dtb_addr plumbed
 *   T5  real qemu DTB from x0 (when qemu passed one): RAM base == 0x40000000
 *   T6  linux_prepare_guest contract: entry == image base, dtb plumbed,
 *       guest_sp derived from last mmap entry; empty assets rejected
 * The no-DTB fallback map is exercised by T1b (bad-magic DTB -> fdt_scan
 * rejects -> virt-RAM fallback); T1 (dtb_addr == 0) synthesizes a valid DTB
 * whose /memory now parses (m136 endianness fix), so it no longer falls back.
 */
#include "linux_boot.h"
#include "test_linux_boot_image.h"

/* Saved x0 (qemu -kernel DTB per booting.rst) by test_linux_boot_start.S. */
extern uint64_t g_dtb_from_stub;

/* Test fixtures (the builder's inputs; the parser must echo them back). */
#define T_RAM_BASE   0x40000000ULL   /* qemu virt DRAM base */
#define T_RAM_SIZE   0x10000000ULL   /* 256 MiB -- deliberately != the 512 MiB
                                      * no-DTB fallback, so T4 distinguishes a
                                      * real DTB parse from the fallback (#302) */
#define T_INITRD     0x48000000ULL
#define T_INITRD_SZ  0x01000000ULL

static int g_fails, g_checks;
#define CHECK(cond, ...) do { g_checks++; if (!(cond)) { g_fails++; \
    kprintf("  FAIL @line %d: ", __LINE__); kprintf(__VA_ARGS__); kprintf("\n"); } } while (0)

static void fdt_put32(unsigned char *p, uint32_t v) {
    uint32_t b = __builtin_bswap32(v); hv_memcpy(p, &b, 4);
}
static void fdt_put64(unsigned char *p, uint64_t v) {
    uint64_t b = __builtin_bswap64(v); hv_memcpy(p, &b, 8);
}

/* Minimal big-endian FDT per the DTB spec: header(40) + rsvmap(16, empty
 * terminator) + struct block + strings block.  root: #address-cells=2,
 * #size-cells=2; /memory: reg = <T_RAM_BASE T_RAM_SIZE>; /chosen:
 * linux,initrd-start/end.  Node names NUL-padded to 4, props to 4. */
static unsigned char g_fdt[512] __attribute__((aligned(8)));

static uint64_t build_fdt(void) {
    hv_memset(g_fdt, 0, sizeof(g_fdt));
    static const char *strs[] = { "#address-cells", "#size-cells", "memory",
                                  "reg", "chosen", "linux,initrd-start",
                                  "linux,initrd-end" };
    uint32_t soff[7], stotal = 1;                 /* offset 0 = empty string */
    for (int i = 0; i < 7; i++) { soff[i] = stotal; stotal += (uint32_t)hv_strlen(strs[i]) + 1; }

    unsigned char *st = g_fdt + 64;               /* struct block, 8-aligned */
    unsigned char *p = st;
    fdt_put32(p, 0x1); p += 4;                    /* BEGIN_NODE token */
    p += 4;                                       /* root name "" = 4 zero bytes
                                                     (m128 debug: omitting this
                                                     desynced the parser walk by
                                                     4 bytes -- depth +1 phantom) */
    fdt_put32(p, 0x3); fdt_put32(p+4, 4); fdt_put32(p+8, soff[0]); fdt_put32(p+12, 2); p += 16;
    fdt_put32(p, 0x3); fdt_put32(p+4, 4); fdt_put32(p+8, soff[1]); fdt_put32(p+12, 2); p += 16;
    fdt_put32(p, 0x1); p += 4; hv_memcpy(p, "memory", 7); p += 8;
    fdt_put32(p, 0x3); fdt_put32(p+4, 16); fdt_put32(p+8, soff[3]); p += 12;
    fdt_put64(p, T_RAM_BASE); fdt_put64(p+8, T_RAM_SIZE); p += 16;
    fdt_put32(p, 0x2); p += 4;                    /* END_NODE memory */
    fdt_put32(p, 0x1); p += 4; hv_memcpy(p, "chosen", 7); p += 8;
    fdt_put32(p, 0x3); fdt_put32(p+4, 8); fdt_put32(p+8, soff[5]); p += 12;
    fdt_put64(p, T_INITRD); p += 8;
    fdt_put32(p, 0x3); fdt_put32(p+4, 8); fdt_put32(p+8, soff[6]); p += 12;
    fdt_put64(p, T_INITRD + T_INITRD_SZ); p += 8;
    fdt_put32(p, 0x2); p += 4;                    /* END_NODE chosen */
    fdt_put32(p, 0x2); p += 4;                    /* END_NODE root */
    fdt_put32(p, 0x9); p += 4;                    /* FDT_END */
    uint32_t struct_len = (uint32_t)(p - st);

    unsigned char *sb = st + ((struct_len + 3) & ~3U);
    sb[0] = 0;
    uint32_t cur = 1;
    for (int i = 0; i < 7; i++) {
        uint32_t n = (uint32_t)hv_strlen(strs[i]);
        hv_memcpy(sb + cur, strs[i], n); cur += n + 1;
    }
    uint32_t strings_len = cur;

    fdt_put32(g_fdt + 0x00, 0xD00DFEEDU);                           /* magic */
    fdt_put32(g_fdt + 0x04, (uint32_t)(sb + strings_len - g_fdt));  /* totalsize */
    fdt_put32(g_fdt + 0x08, 64);                                    /* off_dt_struct */
    fdt_put32(g_fdt + 0x0C, (uint32_t)(sb - g_fdt));                /* off_dt_strings */
    fdt_put32(g_fdt + 0x10, 40);                                    /* off_mem_rsvmap */
    fdt_put32(g_fdt + 0x14, 17);                                    /* version */
    fdt_put32(g_fdt + 0x18, 16);                                    /* last_comp_version */
    fdt_put32(g_fdt + 0x1C, 0);                                     /* boot_cpuid_phys */
    fdt_put32(g_fdt + 0x20, strings_len);                           /* size_dt_strings */
    fdt_put32(g_fdt + 0x24, struct_len);                            /* size_dt_struct */
    /* rsvmap @40: 16 zero bytes = one empty terminator entry */
    return (uint64_t)(uintptr_t)g_fdt;
}

void test_linux_boot_main(void) {
    enable_avx2_cpu();   /* kprintf variadic q0-q7 save -- m122 lesson */
    kprintf("[linux-boot] ARM64 linux_boot test (m128)\n");

    uint64_t img = (uint64_t)(uintptr_t)g_img_hdr;
    BootAssets a;

    /* T1: real Image header, no DTB.  qemu -kernel ELF passes x0=0, so
     * linux_boot_init synthesizes the DTB (fdt_build_synth) and fdt_scan
     * parses its /memory@40300000 node -- m136 endianness fix (fdt_prop_u32
     * now emits big-endian values) is what makes the synth /memory parse at
     * all; before it the reg cells read byte-swapped and the scan fell back.
     * Expectation = the synth node, not the virt-RAM fallback. */
    bool ok = linux_boot_init(0, img, 0, &a);
    CHECK(ok, "linux_boot_init rejected the real header");
    CHECK(a.vmlinuz_addr == img, "vmlinuz_addr 0x%lx != 0x%lx", a.vmlinuz_addr, img);
    uint64_t expect_size; hv_memcpy(&expect_size, g_img_hdr + 0x10, 8);  /* LE = native */
    CHECK(a.vmlinuz_size == (uint32_t)expect_size,
          "vmlinuz_size %u != header %lx", a.vmlinuz_size, expect_size);
    CHECK(a.mmap_count == 1 && a.mmap[0].addr == 0x40300000ULL &&
          a.mmap[0].len == 0x1fd00000ULL,
          "synth-DTB /memory wrong (count=%u addr=0x%lx len=0x%lx)",
          a.mmap_count, a.mmap_count ? a.mmap[0].addr : 0,
          a.mmap_count ? a.mmap[0].len : 0);

    /* T1b: DTB with bad magic -> fdt_scan rejects it -> virt-RAM fallback.
     * Keeps the fallback branch (mmap_count==0) exercised now that T1's
     * dtb==0 path synthesizes a valid /memory instead (#302 teeth). */
    static const uint32_t bad_dtb[4] = {0x12345678u, 0, 0, 0};  /* != FDT_MAGIC */
    BootAssets f;
    ok = linux_boot_init((uint64_t)(uintptr_t)bad_dtb, img, 0, &f);
    CHECK(ok, "bad-magic DTB init rejected (should fall back)");
    CHECK(f.mmap_count == 1 && f.mmap[0].addr == 0x40000000ULL &&
          f.mmap[0].len == 0x20000000ULL,
          "bad-magic DTB fallback wrong (count=%u addr=0x%lx len=0x%lx)",
          f.mmap_count, f.mmap_count ? f.mmap[0].addr : 0,
          f.mmap_count ? f.mmap[0].len : 0);

    /* T2: mutation -- flip a magic byte, parser must reject (#302 teeth) */
    unsigned char bad[64]; hv_memcpy(bad, g_img_hdr, 64); bad[0x38] ^= 0xFF;
    BootAssets b;
    CHECK(!linux_boot_init(0, (uint64_t)(uintptr_t)bad, 64, &b),
          "corrupted magic accepted");

    /* T3: truncated image rejected */
    CHECK(!linux_boot_init(0, img, 63, &b), "short image (63 B) accepted");

    /* T4: synthetic DTB round-trip */
    uint64_t fdt = build_fdt();
    BootAssets c;
    ok = linux_boot_init(fdt, img, 0, &c);
    CHECK(ok, "synthetic DTB init rejected");
    CHECK(c.dtb_addr == fdt, "dtb_addr not plumbed");
    CHECK(c.mmap_count == 1, "mmap_count %u != 1", c.mmap_count);
    if (c.mmap_count == 1)
        CHECK(c.mmap[0].addr == T_RAM_BASE && c.mmap[0].len == T_RAM_SIZE,
              "reg echo: 0x%lx+0x%lx", c.mmap[0].addr, c.mmap[0].len);
    CHECK(c.initrd_addr == T_INITRD && c.initrd_size == T_INITRD_SZ,
          "initrd echo: 0x%lx+0x%x", c.initrd_addr, c.initrd_size);

    /* T5: real qemu DTB from x0, when qemu passed one */
    if (g_dtb_from_stub != 0) {
        uint32_t m; hv_memcpy(&m, (const void *)(uintptr_t)g_dtb_from_stub, 4);
        m = __builtin_bswap32(m);
        kprintf("[linux-boot] x0 DTB @0x%lx magic=0x%08x\n", g_dtb_from_stub, m);
        if (m == 0xD00DFEEDU) {
            BootAssets d;
            ok = linux_boot_init(g_dtb_from_stub, img, 0, &d);
            CHECK(ok, "real DTB init rejected");
            CHECK(d.mmap_count >= 1, "real DTB yielded no /memory");
            if (d.mmap_count >= 1)
                CHECK(d.mmap[0].addr == T_RAM_BASE,
                      "real DTB RAM base 0x%lx != 0x%lx", d.mmap[0].addr, T_RAM_BASE);
        }
    }

    /* T6: linux_prepare_guest contract */
    LinuxGuestInit gi;
    CHECK(linux_prepare_guest(&c, &gi), "prepare_guest failed on valid assets");
    CHECK(gi.entry == img, "entry 0x%lx != image base 0x%lx", gi.entry, img);
    CHECK(gi.dtb_addr == fdt, "dtb not plumbed to guest init");
    CHECK(gi.guest_sp == T_RAM_BASE + T_RAM_SIZE - 0x10000ULL,
          "guest_sp 0x%lx not derived from last mmap", gi.guest_sp);
    BootAssets e; hv_memset(&e, 0, sizeof(e));
    CHECK(!linux_prepare_guest(&e, &gi), "prepare_guest accepted empty assets");

    kprintf("[linux-boot] %s (%d checks, %d fail)\n",
            g_fails ? "FAIL" : "PASS", g_checks, g_fails);
}