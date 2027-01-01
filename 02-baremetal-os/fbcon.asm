; ============================================================================
; os/fbcon.asm — Linear framebuffer text console (UEFI GOP via GRUB Multiboot 1)
;
; GRUB on UEFI has no VGA text mode, so the 80x25 console at 0xB8000 shows
; nothing. The Multiboot header asks for EGA text first; GRUB-EFI then falls
; back to a GOP framebuffer and reports it in the Multiboot info (flags bit 12).
;
; When a direct-RGB framebuffer is offered, fb_init points the VGA text
; driver at an 80x25 cell shadow buffer in .bss and this module draws each cell
; (24 or 32 bpp) with an 8x8 public-domain font, doubled vertically to 8x16, scaled 1x or 2x
; and centred. Otherwise nothing changes: BIOS boots keep real VGA text mode.
;
; A font can be loaded as an extra Multiboot module (tools/mkfont.py makes one; the file
; format is described there). It is found by its magic number, so it can be listed before
; or after the model. With a font the cells take the font's size and every code point it
; has is drawn, in one or two cells. The console asks font_width() how wide a code point
; is and stores it in fb_cp, next to the 16-bit cell; nothing else knows about the font.
; ============================================================================

%include "os_constants.inc"
%ifndef FBFONT
%define FBFONT 0
%endif

extern g_mb_magic
extern g_mb_info
%if FBFONT
extern g_font_on
extern font_cw
extern font_ch
extern font_load
extern font_find
extern font_width
%endif
extern g_vga_base

global fb_init
global fb_draw_cell
global fb_redraw
global g_fb_on
%if FBFONT
global fb_modules
global fb_cp

%include "font.inc"
%endif

section .text

; void fb_init(void)
; Enables framebuffer mode if GRUB passed a usable framebuffer. Preserves
; callee-saved registers (SysV).
fb_init:
    push    rbx
    cmp     dword [rel g_mb_magic], MB_BOOTLOADER_MAGIC
    jne     .done
    mov     esi, [rel g_mb_info]
    test    dword [rsi + MBI_FLAGS], MBI_FLAG_FRAMEBUFFER
    jz      .done
    cmp     byte [rsi + MBI_FB_TYPE], MBI_FB_TYPE_RGB
    jne     .done
    movzx   eax, byte [rsi + MBI_FB_BPP]    ; 24 or 32 bpp (GOP modes vary)
    cmp     eax, 32
    je      .bpp_ok
    cmp     eax, 24
    jne     .done
.bpp_ok:
    shr     eax, 3
    mov     [rel fb_bpp_bytes], eax
    cmp     byte [rsi + MBI_FB_RED_SIZE], 8
    jne     .done
    cmp     byte [rsi + MBI_FB_GREEN_SIZE], 8
    jne     .done
    cmp     byte [rsi + MBI_FB_BLUE_SIZE], 8
    jne     .done

    mov     r8d, [rsi + MBI_FB_WIDTH]
    mov     r9d, [rsi + MBI_FB_HEIGHT]
    mov     r10d, [rsi + MBI_FB_PITCH]
    cmp     r8d, FB_GRID_W
    jb      .done
    cmp     r9d, FB_GRID_H
    jb      .done
    mov     eax, r8d                    ; pitch must hold a full row of pixels
    imul    eax, [rel fb_bpp_bytes]
    cmp     r10d, eax
    jb      .done

    ; Framebuffer must sit inside the 0..4 GiB identity map built in boot.asm
    mov     rdi, [rsi + MBI_FB_ADDR]
    test    rdi, rdi
    jz      .done
    mov     eax, r9d
    imul    rax, r10                    ; rax = pitch * height (bytes)
    mov     rbx, rax
    add     rax, rdi
    jc      .done
    mov     rdx, FB_MAP_LIMIT
    cmp     rax, rdx
    ja      .done

    ; scale = min(width / 640, height / 400), clamped to 1..FB_MAX_SCALE
    xor     edx, edx
    mov     eax, r8d
    mov     ecx, FB_GRID_W
    div     ecx
    mov     r11d, eax
    xor     edx, edx
    mov     eax, r9d
    mov     ecx, FB_GRID_H
    div     ecx
    cmp     eax, r11d
    cmovb   r11d, eax
    cmp     r11d, FB_MAX_SCALE
    jbe     .scale_ok
    mov     r11d, FB_MAX_SCALE
.scale_ok:
    mov     [rel fb_scale], r11d
    lea     eax, [r11 * 2]
    mov     [rel fb_line_reps], eax     ; each 8x8 glyph row covers 2*scale lines
    mov     [rel fb_pitch], r10
    mov     eax, r11d
    shl     eax, 3                      ; 8 px * bytes per pixel * scale
    imul    eax, [rel fb_bpp_bytes]
    mov     [rel fb_col_bytes], rax
    mov     eax, r11d
    shl     eax, 4                      ; 16 lines * scale
    imul    rax, r10
    mov     [rel fb_row_bytes], rax

    ; origin = addr + ((h - 400*s) / 2) * pitch + ((w - 640*s) / 2) * Bpp
    imul    eax, r11d, FB_GRID_H
    mov     ecx, r9d
    sub     ecx, eax
    shr     ecx, 1
    imul    rcx, r10
    imul    eax, r11d, FB_GRID_W
    mov     edx, r8d
    sub     edx, eax
    shr     edx, 1
    imul    edx, [rel fb_bpp_bytes]
    add     rcx, rdx
    add     rcx, rdi
    mov     [rel fb_origin], rcx
%if FBFONT
    mov     [rel fb_base], rdi              ; for font_load, which changes the cell size
    mov     [rel fb_size], rbx
    mov     [rel fb_width], r8d
    mov     [rel fb_height], r9d
%endif

    ; Clear the whole framebuffer (GRUB leaves its menu there)
    ; rdi = framebuffer base, rbx = pitch * height
    mov     rcx, rbx
    shr     rcx, 2
    xor     eax, eax
    rep     stosd

    ; Build the 16-colour CGA palette in the framebuffer's pixel layout
    movzx   r8d, byte [rsi + MBI_FB_RED_POS]
    movzx   r9d, byte [rsi + MBI_FB_GREEN_POS]
    movzx   r10d, byte [rsi + MBI_FB_BLUE_POS]
    lea     rsi, [rel cga_rgb]
    lea     r11, [rel fb_palette]
    xor     edx, edx
.pal:
    movzx   eax, byte [rsi]
    mov     ecx, r8d
    shl     eax, cl
    movzx   ebx, byte [rsi + 1]
    mov     ecx, r9d
    shl     ebx, cl
    or      eax, ebx
    movzx   ebx, byte [rsi + 2]
    mov     ecx, r10d
    shl     ebx, cl
    or      eax, ebx
    mov     [r11 + rdx * 4], eax
    add     rsi, 3
    inc     edx
    cmp     edx, 16
    jb      .pal

    ; The cleared screen equals all-blank cells: record that so the first
    ; redraw only paints cells that hold something.
    lea     rdi, [rel fb_drawn]
    mov     eax, FB_BLANK_CELL | (FB_BLANK_CELL << 16)
    mov     ecx, (VGA_COLS * VGA_ROWS) / 2
    rep     stosd

    lea     rax, [rel fb_shadow]
    mov     [rel g_vga_base], rax
    mov     byte [rel g_fb_on], 1
.done:
    pop     rbx
    ret

%if FBFONT
; void *fb_modules(const void *mbi in rdi)
; Walks the Multiboot modules: loads the first usable font (framebuffer console only) and
; returns the first module that is not a font, which is the model, or 0. Must run before
; mem_init: the heap may cover any module but the model, so the font is copied out here.
fb_modules:
    push    rbx
    push    r12
    push    r13
    xor     r13d, r13d                  ; the model's module entry
    mov     ebx, [rdi + MBI_MODS_ADDR]
    mov     r12d, [rdi + MBI_MODS_COUNT]
.lp:
    test    r12d, r12d
    jz      .out
    mov     edi, [rbx + MB_MOD_START]
    mov     esi, [rbx + MB_MOD_END]
    mov     eax, esi
    sub     eax, edi
    jb      .other
    cmp     eax, 4
    jb      .other                      ; too short to hold a magic number
    cmp     dword [rdi], FONT_MAGIC
    jne     .other
    cmp     eax, FONT_HDR
    jb      .next                       ; a font with a cut-off header: never the model
    cmp     byte [rel g_fb_on], 0
    je      .next
    cmp     byte [rel g_font_on], 0
    jne     .next
    call    fb_font_load
    jmp     .next
.other:
    test    r13, r13
    cmovz   r13, rbx
.next:
    add     ebx, 16
    dec     r12d
    jmp     .lp
.out:
    mov     rax, r13
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: fb_font_apply - the font just loaded sets the cell size: rescale, recentre
; and repaint what is already on the console.
fb_font_apply:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    imul    ebx, [rel font_cw], VGA_COLS
    imul    r15d, [rel font_ch], VGA_ROWS
    xor     edx, edx
    mov     eax, [rel fb_width]
    div     ebx
    mov     ecx, eax
    xor     edx, edx
    mov     eax, [rel fb_height]
    div     r15d
    cmp     eax, ecx
    cmovb   ecx, eax
    cmp     ecx, FB_MAX_SCALE
    jbe     .scale_ok
    mov     ecx, FB_MAX_SCALE
.scale_ok:
    mov     [rel fb_scale], ecx
    mov     eax, [rel font_cw]
    imul    eax, ecx
    imul    eax, [rel fb_bpp_bytes]
    mov     [rel fb_col_bytes], rax
    mov     eax, [rel font_ch]
    imul    eax, ecx
    imul    rax, [rel fb_pitch]
    mov     [rel fb_row_bytes], rax
    imul    r15d, ecx                   ; grid height in screen pixels
    imul    ebx, ecx                    ; grid width
    mov     eax, [rel fb_height]
    sub     eax, r15d
    shr     eax, 1
    imul    rax, [rel fb_pitch]
    mov     edx, [rel fb_width]
    sub     edx, ebx
    shr     edx, 1
    imul    edx, [rel fb_bpp_bytes]
    add     rax, rdx
    add     rax, [rel fb_base]
    mov     [rel fb_origin], rax

    ; repaint what is already on the console in the new cells
    mov     rdi, [rel fb_base]
    mov     rcx, [rel fb_size]
    shr     rcx, 2
    xor     eax, eax
    rep     stosd
    lea     rdi, [rel fb_drawn]
    mov     eax, FB_BLANK_CELL | (FB_BLANK_CELL << 16)
    mov     ecx, (VGA_COLS * VGA_ROWS) / 2
    rep     stosd
    call    fb_redraw
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Internal: fb_font_load(start in rdi, end in rsi): font_load with this screen's limit
; (an 80x25 grid of the font's cells must fit), then fb_font_apply.
fb_font_load:
    mov     eax, [rel fb_width]
    xor     edx, edx
    mov     ecx, VGA_COLS
    div     ecx
    mov     r8d, eax
    mov     eax, [rel fb_height]
    xor     edx, edx
    mov     ecx, VGA_ROWS
    div     ecx
    mov     r9d, eax
    call    font_load
    test    eax, eax
    jz      .r
    call    fb_font_apply
.r:
    ret



; Internal: draws one cell with the loaded font. rdi = top-left pixel, eax = fb_cp entry,
; bl = the cell's byte, r8d / r9d = foreground / background, r15d = bytes per pixel.
; Clobbers everything fb_draw_cell saves.
fb_draw_font:
    xor     r14d, r14d                  ; first glyph column to draw
    test    eax, eax
    jns     .lead
    mov     r14d, [rel font_cw]         ; right half of a wide character
    and     eax, 0x7FFFFFFF
.lead:
    test    eax, eax
    jnz     .find
    movzx   eax, bl
    cmp     eax, 0x80
    jb      .find
    mov     eax, '?'                    ; a byte glyph from before the font was loaded
.find:
    push    r8
    push    r9
    call    font_find
    pop     r9
    pop     r8
    xor     r12d, r12d                  ; bytes per glyph row
    test    ecx, ecx
    jz      .rows
    mov     r12d, ecx
    imul    r12d, [rel font_cw]
    add     r12d, 7
    shr     r12d, 3
.rows:
    mov     r13d, ecx                   ; 0: no glyph, paint background only
    mov     r10d, [rel font_ch]
.row:
    xor     r11d, r11d
    test    r13d, r13d
    jz      .bits
    mov     r11d, [rsi]
    mov     ecx, r14d
    shr     r11d, cl
    add     rsi, r12
.bits:
    mov     ebx, [rel fb_scale]
.line:
    push    rbx
    mov     rdx, rdi
    mov     eax, r11d
    mov     ecx, [rel font_cw]
.px:
    push    r10
    mov     r10d, r9d
    test    eax, 1
    cmovnz  r10d, r8d
    shr     eax, 1
    mov     ebx, [rel fb_scale]
.rep:
    mov     [rdx], r10w
    ror     r10d, 16
    mov     [rdx + 2], r10b
    cmp     r15d, 4
    jne     .next
    mov     byte [rdx + 3], 0
.next:
    ror     r10d, 16
    add     rdx, r15
    dec     ebx
    jnz     .rep
    pop     r10
    dec     ecx
    jnz     .px
    add     rdi, [rel fb_pitch]
    pop     rbx
    dec     ebx
    jnz     .line
    dec     r10d
    jnz     .row
    ret

%endif                                  ; FBFONT

; void fb_draw_cell(uint32 index in ecx)
; Draws one 80x25 shadow cell. Preserves every general-purpose register.
fb_draw_cell:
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
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r15d, [rel fb_bpp_bytes]
    lea     rsi, [rel fb_shadow]
    movzx   ebx, word [rsi + rcx * 2]   ; bl = char, bh = attribute
    lea     rsi, [rel fb_drawn]
    mov     [rsi + rcx * 2], bx
%if FBFONT
    lea     rsi, [rel fb_cp]
    mov     r14d, [rsi + rcx * 4]
    lea     rsi, [rel fb_drawn_cp]
    mov     [rsi + rcx * 4], r14d
%endif

    mov     eax, ecx
    xor     edx, edx
    mov     ecx, VGA_COLS
    div     ecx                         ; eax = row, edx = column
    imul    rax, [rel fb_row_bytes]
    imul    rdx, [rel fb_col_bytes]
    mov     rdi, [rel fb_origin]
    add     rdi, rax
    add     rdi, rdx

    lea     r11, [rel fb_palette]
    movzx   eax, bh
    and     eax, 0x0F
    mov     r8d, [r11 + rax * 4]        ; foreground
    movzx   eax, bh
    shr     eax, 4
    and     eax, 0x0F
    mov     r9d, [r11 + rax * 4]        ; background

%if FBFONT
    cmp     byte [rel g_font_on], 0
    je      .builtin
    mov     eax, r14d
    call    fb_draw_font
    jmp     .drawn
.builtin:
%endif
    movzx   eax, bl
    sub     eax, 0x20
    cmp     eax, 0xFF - 0x20
    jbe     .glyph_ok
    xor     eax, eax                    ; anything else draws as a space
.glyph_ok:
    lea     rsi, [rel fb_font]
    lea     rsi, [rsi + rax * 8]

    mov     r10d, 8                     ; glyph rows
.row:
    movzx   r11d, byte [rsi]
    inc     rsi
    mov     ebx, [rel fb_line_reps]
.line:
    mov     rdx, rdi
    mov     eax, r11d
    mov     ecx, 8                      ; pixels per glyph row
.px:
    mov     r12d, r9d
    test    eax, 1                      ; bit 0 is the leftmost pixel
    cmovnz  r12d, r8d
    shr     eax, 1
    mov     r14d, r12d
    shr     r14d, 16                    ; third byte for 24 bpp
    mov     r13d, [rel fb_scale]
.rep:
    cmp     r15d, 4
    jne     .rgb24
    mov     [rdx], r12d
    jmp     .next
.rgb24:
    mov     [rdx], r12w
    mov     [rdx + 2], r14b
.next:
    add     rdx, r15
    dec     r13d
    jnz     .rep
    dec     ecx
    jnz     .px
    add     rdi, [rel fb_pitch]
    dec     ebx
    jnz     .line
    dec     r10d
    jnz     .row
.drawn:

    pop     r15
    pop     r14
    pop     r13
    pop     r12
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

; void fb_redraw(void) — repaint every cell whose content differs from what
; is on screen (after clear or scroll). Preserves every GPR.
fb_redraw:
    push    rax
    push    rcx
    push    rsi
    push    rdi
    lea     rsi, [rel fb_shadow]
    lea     rdi, [rel fb_drawn]
    xor     ecx, ecx
.lp:
    movzx   eax, word [rsi + rcx * 2]
    cmp     ax, [rdi + rcx * 2]
%if FBFONT
    jne     .draw
    lea     rax, [rel fb_cp]
    mov     eax, [rax + rcx * 4]
    push    rdx
    lea     rdx, [rel fb_drawn_cp]
    cmp     eax, [rdx + rcx * 4]
    pop     rdx
%endif
    je      .next
.draw:
    call    fb_draw_cell
.next:
    inc     ecx
    cmp     ecx, VGA_COLS * VGA_ROWS
    jb      .lp
    pop     rdi
    pop     rsi
    pop     rcx
    pop     rax
    ret

section .rodata
; CGA/VGA text palette as R, G, B bytes for attributes 0..15
cga_rgb:
    db 0x00,0x00,0x00, 0x00,0x00,0xAA, 0x00,0xAA,0x00, 0x00,0xAA,0xAA
    db 0xAA,0x00,0x00, 0xAA,0x00,0xAA, 0xAA,0x55,0x00, 0xAA,0xAA,0xAA
    db 0x55,0x55,0x55, 0x55,0x55,0xFF, 0x55,0xFF,0x55, 0x55,0xFF,0xFF
    db 0xFF,0x55,0x55, 0xFF,0x55,0xFF, 0xFF,0xFF,0x55, 0xFF,0xFF,0xFF

fb_font:
%include "font8x8.inc"

section .bss
alignb 16
fb_shadow:      resw VGA_COLS * VGA_ROWS    ; cells as the console wrote them
fb_drawn:       resw VGA_COLS * VGA_ROWS    ; cells as currently painted
fb_palette:     resd 16
fb_origin:      resq 1
fb_pitch:       resq 1
fb_row_bytes:   resq 1
fb_col_bytes:   resq 1
fb_scale:       resd 1
fb_bpp_bytes:   resd 1
fb_line_reps:   resd 1
g_fb_on:        resb 1
%if FBFONT
alignb 8
fb_base:        resq 1
fb_size:        resq 1
fb_width:       resd 1
fb_height:      resd 1
fb_cp:          resd VGA_COLS * VGA_ROWS    ; per cell: code point drawn by the font, 0 = the cell's
fb_drawn_cp:    resd VGA_COLS * VGA_ROWS    ;   byte; bit 31 = right half of a wide character
%endif
