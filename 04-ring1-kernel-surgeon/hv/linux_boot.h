#pragma once
#include "types.h"
#include "fb.h"

/* m128: the guest-boot asset layer splits by arch at the discovery entry:
 * x86 finds the guest via multiboot2 (mb2_parse, GRUB/qemu -kernel bzImage);
 * ARM64 is handed a DTB and the kernel Image by the caller (linux_boot_init).
 * linux_prepare_guest keeps one name and signature for both arches with an
 * arch-guarded body; BootAssets/LinuxGuestInit carry arch-specific fields
 * under the same guards (svm.h m125 pattern). */

#if defined(__x86_64__)
#define MB2_BOOTLOADER_MAGIC 0x36D76289U
#endif

typedef struct {
    FbInfo   fb;
    uint64_t vmlinuz_addr;
    uint32_t vmlinuz_size;
    uint64_t initrd_addr;
    uint32_t initrd_size;
#if defined(__x86_64__)
    uint64_t acpi_rsdp_src;         // x86: ACPI RSDP from the multiboot2 block
    uint32_t acpi_rsdp_len;
#elif defined(__aarch64__)
    uint64_t dtb_addr;              // m128: DTB handed to the guest (x0); 0 = none
#endif
    // Parsed memory map (x86: multiboot2 E820; ARM64: DTB /memory reg)
    struct {
        uint64_t addr;
        uint64_t len;
        uint32_t type;
    } mmap[64];
    uint32_t mmap_count;
} BootAssets;

#if defined(__x86_64__)
typedef struct {
    uint64_t entry_rip;
    uint64_t boot_params_pa;
    uint64_t guest_cr3;
    uint64_t guest_gdtr_base;
    uint32_t guest_gdtr_limit;
    uint64_t guest_rsp;
} LinuxGuestInit;

bool mb2_parse(uint64_t magic, uint64_t mbi_addr, BootAssets *out);

#elif defined(__aarch64__)
/* m128: ARM64 guest initial state for ERET-to-EL1 entry.  Entry convention
 * (qemu in_asm trace on the real 05 vmlinuz + booting.rst): PC = image base
 * + 0 -- the "MZ" DOS header decodes as a harmless ccmp and falls through to
 * a branch at offset 4 that reaches the kernel entry; the PE header's
 * AddressOfEntryPoint is the UEFI efi_stub_entry path, not raw boot.
 * Registers: x0 = dtb, x1-x3 = 0. */
typedef struct {
    uint64_t entry;      // guest PC (image base; code0 fallthrough)
    uint64_t dtb_addr;   // guest x0 (0 = no DTB)
    uint64_t guest_sp;   // guest SP_EL1 at entry
} LinuxGuestInit;

bool linux_boot_init(uint64_t dtb_addr, uint64_t image_addr, uint32_t image_size,
                     BootAssets *out);
#endif

bool linux_prepare_guest(const BootAssets *assets, LinuxGuestInit *init_out);