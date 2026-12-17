# shared/fs

`fat32.asm` finds where a file in the root directory of a FAT32 disk lives, as a list of
sector ranges. It is for bare-metal code that wants to keep data on a disk a PC can read,
without carrying a filesystem driver: make the file on the PC, at the size you want, then
read and write its sectors in place. No FAT or directory sector ever has to change.

It has no dependencies, no global state and no I/O of its own. You pass a function that
reads a sector and 1696 bytes of scratch memory.

## Use

```nasm
%include "fat32.inc"
extern fat32_find
extern fat32_map

; int first_sector(rdi = read function, rsi = its ctx, rdx = uint64 *lba)
;     int read(uint64 ctx, uint64 lba, uint32 count, void *buf)    0 = ok
; Stores the disk sector where DATA.BIN starts, if it may be written. -> eax 0 = ok
global first_sector
section .text
first_sector:
    push    rbx
    mov     rbx, rdx
    lea     rdx, [rel name]
    lea     rcx, [rel file]
    lea     r8, [rel work]
    call    fat32_find
    test    eax, eax                ; anything but FAT32_OK: do not write
    jnz     .out
    lea     rdi, [rel file]
    xor     esi, esi                ; sector 0 of the file
    call    fat32_map               ; rax = LBA, edx = sectors contiguous from there
    mov     [rbx], rax
    test    rax, rax
    setz    al                      ; 0 = the file is shorter than one sector
    movzx   eax, al
.out:
    pop     rbx
    ret

section .rodata
name:   db "DATA    BIN"            ; 8.3, space padded, no dot

section .bss
alignb 8
file:   resb FAT32_FILE_SIZE
work:   resb FAT32_WORK_SIZE
```

## Results

| `fat32_find` returns | | May read | May write |
|---|---|---|---|
| 0 `FAT32_OK` | found | yes | yes |
| 4 `FAT32_READONLY` | found, the file has the read-only attribute | yes | no |
| 1 `FAT32_NOVOL` | no FAT32 volume on the disk | | |
| 2 `FAT32_NOFILE` | no such file in any FAT32 volume | | |
| 3 `FAT32_UNUSABLE` | damaged, or more than 64 fragments | | |
| -1 `FAT32_IOERR` | the read function failed | | |

After 0 or 4, every reported sector is in the data area of the volume and inside its
partition, is reported once, and is not part of the root directory.

## What it does not do

- Create, grow, shrink, rename or delete files.
- Long file names, subdirectories: 8.3 names in the root directory only.
- GPT or logical partitions: the whole disk, or the four primary entries of an MBR.
- Sectors other than 512 bytes, FAT12, FAT16, exFAT.
- Check the whole volume. A file cross-linked with *another file's* or a subdirectory's
  clusters is not detected; that takes a full scan, which is `fsck.fat`'s job.

## Test

`make test-fat32` runs it on the host (nasm, ld, python3; mtools and dosfstools add the
tests on real images).
