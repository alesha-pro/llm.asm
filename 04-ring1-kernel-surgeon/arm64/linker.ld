/* 04 Ring -1 arm64 — flat image at 0x40080000 (qemu -machine virt -kernel).
 * Mirrors 02-baremetal-os/arm64/linker.ld.  M4 adds the .pgtab section: the
 * stage-2 (NPT counterpart) L1 identity block table the hypervisor builds at
 * runtime — NOBITS, 4 KiB aligned, exactly like 02's stage-1 tables. */
OUTPUT_FORMAT("elf64-littleaarch64")
ENTRY(_start)
SECTIONS {
    . = 0x40080000;
    .text : ALIGN(4096) { *(.text .text.*) }
    .rodata : ALIGN(64) { *(.rodata .rodata.*) }
    .data : ALIGN(4096) { *(.data .data.*) }
    .bss : ALIGN(4096) {
        bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        bss_end = .;
    }
    /* M4: stage-2 (NPT) page tables — NOBITS, built at runtime by boot.S.
     * Kept OUT of .bss on purpose: 02 learned that a table inside .bss gets
     * wiped when the zeroing loop's end symbol moves (see 02 linker.ld note). */
    .pgtab : ALIGN(4096) { *(.pgtab) }
    . = ALIGN(4096);
    kernel_end = .;
    /DISCARD/ : { *(.comment) *(.eh_frame) *(.eh_frame_hdr) *(.note .note.*) }
}
