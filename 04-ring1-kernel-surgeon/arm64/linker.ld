/* 04 Ring -1 arm64 — flat image at 0x40080000 (qemu -machine virt -kernel).
 * Mirrors 02-baremetal-os/arm64/linker.ld minus the page-table section
 * (milestone 1 runs MMU-off; stage-2 tables come with the hypervisor). */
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
