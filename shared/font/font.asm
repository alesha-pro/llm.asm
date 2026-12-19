; shared/font/font.asm - console font: validate, keep and look up glyphs.
;
; Knows the "AFNT" format (font.inc) and nothing about where the blob came from or how it
; is drawn: a Multiboot module under GRUB, a file read by another loader, or data linked
; in all work, as long as the caller passes the blob's start and end. The caller draws
; (it gets a glyph pointer from font_find) and decides whether the cells fit its screen.
;
;   int  font_load(start rdi, end rsi, max cell width r8d, max cell height r9d)
;        -> eax = 1 if the blob passed every check, was copied and is now in use, else 0
;   int  font_width(code point edx) -> eax = cells (1 or 2), 0 = no font / no glyph
;   font_find(code point eax) -> rsi = glyph, ecx = cells (0 = none)   [internal to drawers]
;   g_font_on, font_cw, font_ch: set once font_load returns 1
; Needs nothing else: no kernel symbols.

%include "font.inc"

default rel
bits 64

global font_load
global font_find
global font_width
global g_font_on
global font_cw
global font_ch
global font_data

section .text

; font_load(start in rdi, end in rsi, max cell width in r8d, max cell height in r9d)
; Checks the span, the magic number and everything the draw path relies on and copies the font into .bss. A font that
; fails a check, lacks a glyph for any of U+0020..U+007E, or whose cells are larger than the limits, is left unused (eax = 0);
; every check comes before the copy, so a refused font changes nothing.
font_load:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r10d, r8d                   ; the cell limits (r8 is used below)
    mov     r11d, r9d
    mov     rax, rsi                    ; nothing of the blob is read before these three checks
    sub     rax, rdi
    jb      .out                        ; end before start
    cmp     rax, FONT_HDR
    jb      .out                        ; no room for the header
    cmp     dword [rdi], FONT_MAGIC
    jne     .out
    mov     r12d, [rdi + FONT_SIZE]
    sub     rsi, rdi
    cmp     r12, rsi                    ; declared size inside the module
    ja      .out
    cmp     r12, FONT_MAX
    ja      .out
    cmp     dword [rdi + 4], 1          ; version
    jne     .out
    mov     r13d, [rdi + FONT_CW]
    mov     r14d, [rdi + FONT_CH]
    lea     eax, [r13 - 6]
    cmp     eax, 16 - 6
    ja      .out
    lea     eax, [r14 - 8]
    cmp     eax, 32 - 8
    ja      .out
    mov     r15d, [rdi + FONT_NRANGES]
    test    r15d, r15d
    jz      .out
    cmp     r15d, FONT_MAX / 16
    ja      .out
    mov     eax, r15d
    shl     eax, 4
    add     eax, FONT_HDR
    cmp     rax, r12
    ja      .out
    lea     rbx, [rdi + FONT_HDR]
    xor     r8d, r8d                    ; lowest code point the next range may start at
    mov     esi, 0x20                   ; first printable ASCII character not yet seen in a range
    mov     ecx, r15d
.range:
    mov     eax, [rbx]
    cmp     eax, r8d
    jb      .out                        ; unsorted or overlapping
    cmp     eax, 0x110000               ; (and first + count below must not wrap)
    ja      .out
    mov     edx, [rbx + 4]
    test    edx, edx
    jz      .out
    cmp     edx, 0x110000
    ja      .out
    add     eax, edx
    cmp     eax, 0x110000
    ja      .out
    mov     r8d, eax
    mov     r9d, [rbx]                  ; the ranges are sorted, so U+0020..U+007E is covered iff
    cmp     esi, r9d                    ; esi gets past U+007E: each range that holds esi moves it
    jb      .cov_done                   ; to its end (a gap leaves it behind)
    cmp     esi, r8d
    jae     .cov_done
    mov     esi, r8d
.cov_done:
    mov     eax, [rbx + 8]
    dec     eax
    cmp     eax, 1
    ja      .out                        ; cells must be 1 or 2
    jb      .cells_ok
    cmp     dword [rbx], 0x7E           ; printable ASCII always takes one cell (the
    ja      .cells_ok                   ; ASCII fast path in vga_putc_utf8 relies on it)
    cmp     r8d, 0x20
    ja      .out                        ; a two-cell range that overlaps U+0020..U+007E
.cells_ok:
    inc     eax
    imul    eax, r13d
    add     eax, 7
    shr     eax, 3                      ; bytes per row
    imul    eax, r14d
    imul    rax, rdx
    mov     edx, [rbx + 12]
    add     rax, rdx
    add     rax, 4                      ; a row is read as a dword
    cmp     rax, r12
    ja      .out
    add     rbx, 16
    dec     ecx
    jnz     .range

    cmp     esi, 0x7F
    jb      .out                        ; a printable ASCII character has no glyph: the console
                                        ; draws bytes and '?' with them, so it would show blanks
    cmp     r13d, r10d                  ; do the cells fit the caller's screen?
    ja      .out
    cmp     r14d, r11d
    ja      .out

    mov     rsi, rdi
    lea     rdi, [rel font_data]
    mov     rcx, r12
    cld
    rep     movsb
    mov     [rel font_cw], r13d
    mov     [rel font_ch], r14d

    mov     byte [rel g_font_on], 1
    mov     eax, 1
    jmp     .ret
.out:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: font_find(code point in eax) -> rsi = its glyph, ecx = its cells, or ecx = 0.
; Clobbers rax, rdx, r8-r11.
font_find:
    lea     r8, [rel font_data]
    xor     r9d, r9d                    ; lo
    mov     r10d, [r8 + FONT_NRANGES]   ; hi (exclusive)
.lp:
    cmp     r9d, r10d
    jae     .none
    lea     edx, [r9 + r10]
    shr     edx, 1
    mov     r11d, edx
    shl     r11d, 4
    add     r11, r8
    add     r11, FONT_HDR
    mov     ecx, eax
    sub     ecx, [r11]
    jb      .left
    cmp     ecx, [r11 + 4]
    jb      .hit
    lea     r9d, [rdx + 1]
    jmp     .lp
.left:
    mov     r10d, edx
    jmp     .lp
.hit:
    mov     edx, ecx
    mov     ecx, [r11 + 8]
    mov     eax, ecx
    imul    eax, [rel font_cw]
    add     eax, 7
    shr     eax, 3
    imul    eax, [rel font_ch]
    imul    rax, rdx
    mov     esi, [r11 + 12]
    add     rsi, rax
    add     rsi, r8
    ret
.none:
    xor     ecx, ecx
    ret

; int font_width(uint32 code point in edx) -> eax = cells the font draws it in, 0 if there
; is no font or no glyph. Preserves every other register.
font_width:
    xor     eax, eax
    cmp     byte [rel g_font_on], 0
    je      .ret
    push    rcx
    push    rdx
    push    rsi
    push    r8
    push    r9
    push    r10
    push    r11
    mov     eax, edx
    call    font_find
    mov     eax, ecx
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rsi
    pop     rdx
    pop     rcx
.ret:
    ret

section .bss
alignb 8
g_font_on:      resb 1
alignb 8
font_cw:        resd 1
font_ch:        resd 1
alignb 16
font_data:      resb FONT_MAX
