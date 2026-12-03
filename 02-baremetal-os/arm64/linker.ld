/* arm64 bare-metal linker script: flat image at 0x40080000 (qemu -machine virt) */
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
    . = ALIGN(4096);
    /* Page tables: NOBITS, outside the boot zero-loop. Note the loop covers
       [bss_start, bss_end] which for a NOBITS .bss starts at the aligned
       section address — a plain ALIGN(4096) after bss_end can land the tables
       INSIDE that page (bss_end rounds up), so keep a full page of slack. */
    /* SUBALIGN(64): boot.o's layout is [par(2*8B aligned) | PGD(align16 -> 64) |
       L1(align16 -> 64)]; without SUBALIGN ld would align each input section to
       its own (max) section alignment = 4 KiB, pushing L1 one page past where
       the code thinks it is. The explicit slack keeps the whole region clear
       of the [bss_start, bss_end) boot zero-loop whatever bss grows to. NOTE:
       no . += slack — the section's own ALIGN(4096) keeps TTBR0's table 4 KiB
       aligned (TTBR base low bits are ignored by the walker — a silent killer
       discovered via AT S1E1R self-test). */
    .pgtab : ALIGN(4096) { *(.pgtab) }
    . = ALIGN(4096);
    kernel_end = .;
    /DISCARD/ : { *(.comment) *(.eh_frame) *(.eh_frame_hdr) *(.note .note.*) }
}
