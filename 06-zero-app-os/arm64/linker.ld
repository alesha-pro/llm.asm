/* 06 Zero-App Ephemeral OS — arm64 bare-metal linker (milestone 1).
 * Flat image at 0x40080000 (qemu -M virt -kernel). Adapted from 02.
 * No .pgtab yet — MMU is off for the boot milestone; the kernel port
 * adds the identity-mapped page-table section. */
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
    kernel_end = .;
    /DISCARD/ : { *(.comment) *(.eh_frame) *(.eh_frame_hdr) *(.note .note.*) }
}
