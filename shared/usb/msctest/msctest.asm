; msctest: a boot image that only tests USB memory sticks (multiboot 1, no model needed).
; It reads every stick it finds, and writes only to one whose first sector begins with
; "llm.asm msctest": give it a stick whose contents do not matter. Works under BIOS GRUB
; (VGA text) and UEFI GRUB (GOP framebuffer). `make msctest`; build with -DNOVIDEO for
; QEMU -kernel (no video request, mirrored on COM1). See README.md.
global _start
global pml4_table
global xhci_drivers
extern xhci_start
extern msc_probe, msc_count, msc_open, msc_sectors, msc_read, msc_write, msc_flush

%define TEST_LBA    2048                ; where a marked stick is written
%define TEST_COUNT  37                  ; sectors: several commands, the last one partial

section .multiboot align=8
%ifdef NOVIDEO
    dd 0x1BADB002, 0x00000003, -(0x1BADB002 + 3)
%else
    dd 0x1BADB002, 0x00000007, -(0x1BADB002 + 7)
    dd 0, 0, 0, 0, 0
    dd 1, 80, 25, 0                 ; EGA text preferred; UEFI GRUB hands over a framebuffer
%endif

section .text
bits 32
default abs
_start:
    cli
    mov     esp, stack_top
    mov     [mbi_ptr], ebx
    mov     eax, pdpt
    or      eax, 3
    mov     [pml4_table], eax
    xor     ecx, ecx
.p: mov     eax, ecx
    shl     eax, 12
    add     eax, pds
    or      eax, 3
    mov     [pdpt + ecx*8], eax
    inc     ecx
    cmp     ecx, 4
    jb      .p
    xor     ecx, ecx
.d: mov     eax, ecx
    shl     eax, 21
    or      eax, 0x83
    mov     [pds + ecx*8], eax
    mov     dword [pds + ecx*8 + 4], 0
    inc     ecx
    cmp     ecx, 2048
    jb      .d
    mov     eax, pml4_table
    mov     cr3, eax
    mov     eax, cr4
    or      eax, 0x20
    mov     cr4, eax
    mov     ecx, 0xC0000080
    rdmsr
    or      eax, 0x100
    wrmsr
    mov     eax, cr0
    or      eax, 0x80000000
    mov     cr0, eax
    lgdt    [gdtp]
    jmp     0x08:lm
bits 64
lm:
    mov     ax, 0x10
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     rsp, stack_top
    call    main
.h: hlt
    jmp     .h

; ---------------------------------------------------------------------------
; console
; ---------------------------------------------------------------------------
con_init:
    mov     dword [fb_type], 2
    mov     qword [fb_base], 0xB8000
    mov     dword [cols], 80
    mov     dword [rows], 25
    mov     eax, [mbi_ptr]
    test    eax, eax
    jz      .r
    test    dword [rax], 1 << 12
    jz      .r
    movzx   ecx, byte [rax + 109]
    mov     rdx, [rax + 88]
    cmp     ecx, 2
    jne     .notxt
    mov     [fb_base], rdx
    mov     ecx, [rax + 100]
    mov     [cols], ecx
    mov     ecx, [rax + 104]
    mov     [rows], ecx
    ret
.notxt:
    cmp     ecx, 1
    jne     .r
    cmp     byte [rax + 108], 32
    jne     .r
    mov     [fb_base], rdx
    mov     ecx, [rax + 96]
    mov     [fb_pitch], ecx
    mov     ecx, [rax + 100]
    shr     ecx, 3
    mov     [cols], ecx
    mov     ecx, [rax + 104]
    shr     ecx, 4
    mov     [rows], ecx
    mov     dword [fb_type], 1
.r: ret

con_clear:
    mov     rdi, [fb_base]
    cmp     dword [fb_type], 2
    jne     .g
    mov     eax, [cols]
    imul    eax, [rows]
    mov     ecx, eax
    mov     ax, 0x0720
    rep     stosw
    jmp     .z
.g: mov     eax, [rows]
    shl     eax, 4
    imul    eax, [fb_pitch]
    shr     eax, 2
    mov     ecx, eax
    xor     eax, eax
    rep     stosd
.z: mov     dword [cur_row], 0
    mov     dword [cur_col], 0
    ret

goto:                                   ; edi = row, esi = col
    mov     [cur_row], edi
    mov     [cur_col], esi
    ret

putc:                                   ; al = char (preserves all but flags)
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
%ifdef NOVIDEO
    push    rax
    mov     dx, 0x3FD
    mov     ecx, 100000
.sw:in      al, dx
    test    al, 0x20
    jnz     .sr
    dec     ecx
    jnz     .sw
.sr:pop     rax
    mov     dx, 0x3F8
    out     dx, al
%endif
    cmp     al, 10
    je      .nl
    cmp     al, 0x20
    jb      .q
    cmp     al, 0x7E
    jbe     .ok
.q: mov     al, '?'
.ok:
    movzx   ebx, al
    cmp     dword [fb_type], 2
    jne     .gfx
    mov     eax, [cur_row]
    imul    eax, [cols]
    add     eax, [cur_col]
    mov     rdi, [fb_base]
    or      ebx, 0x0700
    mov     [rdi + rax*2], bx
    jmp     .adv
.gfx:
    lea     rsi, [font]
    sub     ebx, 0x20
    shl     ebx, 3
    add     rsi, rbx
    mov     rdi, [fb_base]
    mov     eax, [cur_row]
    shl     eax, 4
    imul    eax, [fb_pitch]
    add     rdi, rax
    mov     eax, [cur_col]
    shl     eax, 5
    add     rdi, rax
    mov     ecx, 8
.row:
    lodsb
    mov     dl, al
    mov     r9d, 2
.dup:
    push    rdi
    mov     r10d, 8
    mov     r11b, dl
.px:xor     eax, eax
    test    r11b, 1
    jz      .bg
    mov     eax, 0x00E0E0E0
.bg:mov     [rdi], eax
    add     rdi, 4
    shr     r11b, 1
    dec     r10d
    jnz     .px
    pop     rdi
    mov     eax, [fb_pitch]
    add     rdi, rax
    dec     r9d
    jnz     .dup
    dec     ecx
    jnz     .row
.adv:
    inc     dword [cur_col]
    mov     eax, [cur_col]
    cmp     eax, [cols]
    jb      .done
.nl:
    mov     dword [cur_col], 0
    inc     dword [cur_row]
    mov     eax, [cur_row]
    cmp     eax, [rows]
    jb      .done
    mov     dword [cur_row], 0
.done:
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
    ret

puts:                                   ; rsi = zstring
    push    rax
.l: lodsb
    test    al, al
    jz      .r
    call    putc
    jmp     .l
.r: pop     rax
    ret

pad:                                    ; print ecx spaces
    push    rax
.l: test    ecx, ecx
    jz      .r
    mov     al, ' '
    call    putc
    dec     ecx
    jmp     .l
.r: pop     rax
    ret

hex:                                    ; edi = value, esi = digit count
    push    rax
    push    rcx
    push    rdx
    push    r8
    mov     r8d, esi
.l: lea     ecx, [r8*4 - 4]
    mov     eax, edi
    shr     eax, cl
    and     eax, 0xF
    lea     rdx, [hexd]
    mov     al, [rdx + rax]
    call    putc
    dec     r8d
    jnz     .l
    pop     r8
    pop     rdx
    pop     rcx
    pop     rax
    ret

pdec:                                   ; edi = signed value
    push    rax
    push    rcx
    push    rdx
    push    r8
    mov     eax, edi
    test    eax, eax
    jns     .p
    push    rax
    mov     al, '-'
    call    putc
    pop     rax
    neg     eax
.p: mov     ecx, 10
    xor     r8d, r8d
.a: xor     edx, edx
    div     ecx
    push    rdx
    inc     r8d
    test    eax, eax
    jnz     .a
.b: pop     rax
    add     al, '0'
    call    putc
    dec     r8d
    jnz     .b
    pop     r8
    pop     rdx
    pop     rcx
    pop     rax
    ret


; ---------------------------------------------------------------------------
; the test
; ---------------------------------------------------------------------------
pattern:                                ; fill buf: dword i of sector s = ~(s * 128 + i)
    lea     rdi, [buf]
    mov     eax, TEST_LBA * 128
    mov     ecx, TEST_COUNT * 128
.l: mov     edx, eax
    not     edx
    mov     [rdi], edx
    add     rdi, 4
    inc     eax
    dec     ecx
    jnz     .l
    ret

main:
    call    con_init
    call    con_clear
    lea     rsi, [s_title]
    call    puts
    xor     edi, edi                    ; clock rate not measured
    call    xhci_start
    call    msc_count
    mov     r13d, eax
    test    eax, eax
    jnz     .some
    lea     rsi, [s_none]
    call    puts
.some:
    xor     r12d, r12d                  ; drive index
.drive:
    cmp     r12d, r13d
    jae     .done
    lea     rsi, [s_drive]
    call    puts
    mov     edi, r12d
    call    pdec
    lea     rsi, [s_colon]
    call    puts
    mov     edi, r12d
    call    msc_open
    lea     rsi, [s_noopen]
    test    eax, eax
    jnz     .say
    mov     edi, r12d
    call    msc_sectors
    mov     r14, rax
    mov     edi, eax
    call    pdec
    lea     rsi, [s_sectors]
    call    puts

    mov     edi, r12d
    xor     esi, esi
    mov     edx, 1
    lea     rcx, [buf]
    call    msc_read
    lea     rsi, [s_noread]
    test    eax, eax
    jnz     .say
    lea     rsi, [buf]
    lea     rdi, [s_marker]
    mov     ecx, s_marker_len
    repe    cmpsb
    lea     rsi, [s_unmarked]
    jne     .say
    lea     rsi, [s_small]
    cmp     r14, TEST_LBA + TEST_COUNT
    jb      .say

    call    pattern
    mov     edi, r12d
    mov     esi, TEST_LBA
    mov     edx, TEST_COUNT
    lea     rcx, [buf]
    call    msc_write
    lea     rsi, [s_nowrite]
    test    eax, eax
    jnz     .say
    lea     rsi, [s_wrote]
    call    puts

    mov     edi, r12d
    call    msc_flush
    lea     rsi, [s_noflush]
    test    eax, eax
    jnz     .say
    lea     rsi, [s_flushed]
    call    puts

    lea     rdi, [buf]
    xor     eax, eax
    mov     ecx, TEST_COUNT * 512 / 8
    cld
    rep     stosq
    mov     edi, r12d
    mov     esi, TEST_LBA
    mov     edx, TEST_COUNT
    lea     rcx, [buf]
    call    msc_read
    lea     rsi, [s_noread]
    test    eax, eax
    jnz     .say
    lea     rdi, [buf]
    mov     eax, TEST_LBA * 128
    mov     ecx, TEST_COUNT * 128
.cmp:
    mov     edx, eax
    not     edx
    lea     rsi, [s_differs]
    cmp     [rdi], edx
    jne     .say
    add     rdi, 4
    inc     eax
    dec     ecx
    jnz     .cmp
    lea     rsi, [s_readback]
    call    puts

    ; the last sector is there, the one after it is not, and a write across the end is refused
    mov     edi, r12d
    lea     rsi, [r14 - 1]
    mov     edx, 1
    lea     rcx, [buf]
    call    msc_read
    lea     rsi, [s_nolast]
    test    eax, eax
    jnz     .say
    mov     edi, r12d
    mov     rsi, r14
    mov     edx, 1
    lea     rcx, [buf]
    call    msc_read
    lea     rsi, [s_noend]
    test    eax, eax
    jz      .say
    mov     edi, r12d
    lea     rsi, [r14 - 1]
    mov     edx, 2
    lea     rcx, [buf]
    call    msc_write
    lea     rsi, [s_noend]
    test    eax, eax
    jz      .say
    lea     rsi, [s_pass]
.say:
    call    puts
    inc     r12d
    jmp     .drive
.done:
    lea     rsi, [s_done]
    call    puts
.halt:
    hlt
    jmp     .halt

section .rodata
align 8
xhci_drivers:
    dq      msc_probe, 0
    dq      0, 0
hexd:       db "0123456789abcdef"
s_marker:   db "llm.asm msctest"
s_marker_len equ $ - s_marker
s_title:    db "msctest: USB memory sticks", 10, 0
s_none:     db "no USB memory stick found", 10, 0
s_drive:    db "drive ", 0
s_colon:    db ": ", 0
s_sectors:  db " sectors", 10, 0
s_noopen:   db "not usable (not ready, or not 512-byte sectors)", 10, 0
s_noread:   db "  FAIL read", 10, 0
s_unmarked: db "  read ok; no marker, not written", 10, 0
s_small:    db "  FAIL marked, but too small for the test", 10, 0
s_nowrite:  db "  FAIL write", 10, 0
s_wrote:    db "  write ok", 10, 0
s_noflush:  db "  FAIL flush", 10, 0
s_flushed:  db "  flush ok", 10, 0
s_differs:  db "  FAIL read back differs", 10, 0
s_readback: db "  read back ok", 10, 0
s_nolast:   db "  FAIL read of the last sector", 10, 0
s_noend:    db "  FAIL access past the end was not refused", 10, 0
s_pass:     db "  PASS", 10, 0
s_done:     db "msctest: done", 10, 0
align 8
font:
%include "font8x8.inc"
align 8
gdt: dq 0, 0x00AF9A000000FFFF, 0x00CF92000000FFFF
gdtp: dw 23
      dd gdt

section .bss
align 4096
pml4_table: resb 4096
pdpt:       resb 4096
pds:        resb 4 * 4096
buf:        resb TEST_COUNT * 512
mbi_ptr:    resd 1
fb_base:    resq 1
fb_pitch:   resd 1
fb_type:    resd 1
cols:       resd 1
rows:       resd 1
cur_row:    resd 1
cur_col:    resd 1
            resb 16384
stack_top:
