/* arm64/drivers.S — display backend (Zero-App-OS supervisor framebuffer).
 *
 * m8e: lifted from x86 src/drivers.asm (the fb_* drawing routines) for the
 * Zero-App-OS supervisor HUD / console / app-blit.  Identity-lifted 1:1 from
 * the x86 originals with two adaptations:
 *   - g_lfb_phys (a runtime LFB pointer set by PCI/VBE init) -> g_fb1024_buf,
 *     the RAM framebuffer at 0x401dc000 (resized 1024x768 in m8e so the 6x
 *     app blit at (32,40) and the 32px HUD both fit; x86 had a 1024x768 LFB).
 *   - x86 `rep stosd` / `rep movsq` -> NEON st1/ldr-q loops (Cortex-A72).
 * Every function that issues `bl` saves x30 (the LR rule, retro #281).
 */

    .set FB_WIDTH,      1024
    .set FB_HEIGHT,     768
    .set FB_STRIDE,     4096
    .set HUD_ROWS,      32
    .set APP_FB_WIDTH,  1024
    .set APP_FB_HEIGHT, 736
    .set FB160_WIDTH,   160
    .set FB160_HEIGHT,  120
    .set FB160_STRIDE,  640
    .set FB160_OFF_X,   32
    .set FB160_OFF_Y,   40

    /* x86 drivers.asm:619-631.  Full-screen console geometry + split. */
    .set FBC_COLS,       124
    .set FBC_ROWS,       44
    .set FBC_ORIGIN_X,   12
    .set FBC_ORIGIN_Y,   40
    .set SPLIT_COLS,     43
    .set SPLIT_ROWS,     43
    .set SPLIT_ORIGIN_X, 8
    .set SPLIT_ORIGIN_Y, 60
    .set SPLIT_CLEAR_X,  6
    .set SPLIT_CLEAR_W,  352

/* LFB base -> g_fb1024_buf (RAM framebuffer, identity-mapped in .bss). */
.macro LFB_BASE rd
    adrp \rd, g_fb1024_buf
    add  \rd, \rd, :lo12:g_fb1024_buf
.endm

    .section .rodata
    .balign 64
    .globl font8x8_table
    .include "font8x8.inc"

    .section .bss
    .align 4
    .globl g_split_mode              /* zapp_ai.S reads it (RETRO #290) */
g_split_mode:
    .space 4
    .globl fbc_col
fbc_col:
    .space 4
    .globl fbc_row
fbc_row:
    .space 4

    .section .data
    .align 4
fbc_fg:
    .int 0x00E0E8F0
fbc_bg:
    .int 0x0010141C

    .text

/* ---------------------------------------------------------------------------
 * void fb_fill_rect(uint32 x, uint32 y, uint32 w, uint32 h, uint32 color)
 * x86 drivers.asm:427.  w0=x w1=y w2=w w3=h w4=color.  No-op on w==0||h==0.
 * ------------------------------------------------------------------------- */
    .globl fb_fill_rect
    .type  fb_fill_rect, @function
fb_fill_rect:
    cbz   w2, .Lfr_done
    cbz   w3, .Lfr_done
    lsl   x6, x1, #12                 /* y * 4096 */
    lsl   x7, x0, #2                  /* x * 4 */
    LFB_BASE x8
    add   x8, x8, x6
    add   x8, x8, x7                  /* p = base + y*4096 + x*4 */
    mov   x10, x3                     /* h rows */
    movz  x13, #0x1000                /* 4096 */
    lsl   x12, x2, #2                 /* w*4 */
    sub   x13, x13, x12               /* row advance = 4096 - w*4 */
.Lfr_row:
    mov   x11, x2                     /* w cols */
.Lfr_col:
    str   w4, [x8], #4
    subs  x11, x11, #1
    b.ne  .Lfr_col
    add   x8, x8, x13
    subs  x10, x10, #1
    b.ne  .Lfr_row
.Lfr_done:
    ret
    .size fb_fill_rect, .-fb_fill_rect

/* ---------------------------------------------------------------------------
 * void fb_clear_app(uint32 color)
 * x86 drivers.asm:489.  Clears rows 32..767 (the app canvas, 1024x736).
 * NEON: 1024*736/4 = 188416 16-byte stores of the broadcast colour.
 * ------------------------------------------------------------------------- */
    .globl fb_clear_app
    .type  fb_clear_app, @function
fb_clear_app:
    LFB_BASE x8
    mov   x9, #32
    lsl   x9, x9, #12                 /* HUD_ROWS * FB_STRIDE = row 32 */
    add   x8, x8, x9
    dup   v1.4s, w0
    movz  x10, #0xE000
    movk  x10, #0x2, lsl #16          /* 0x2E000 = 188416 */
.Lca:
    st1   { v1.4s }, [x8], #16
    subs  x10, x10, #1
    b.ne  .Lca
    ret
    .size fb_clear_app, .-fb_clear_app

/* ---------------------------------------------------------------------------
 * void fb_draw_char_8x16(uint32 x, uint32 y, uint8 ch, uint32 fg, uint32 bg)
 * x86 drivers.asm:502.  Renders an 8x16 glyph (each 8x8 font row doubled
 * vertically).  ch clamped to 0x20..0x7E (else space).  w0=x w1=y w2=ch
 * w3=fg w4=bg.  Leaf: uses only x0-x18 scratch, no bl.
 * ------------------------------------------------------------------------- */
    .globl fb_draw_char_8x16
    .type  fb_draw_char_8x16, @function
fb_draw_char_8x16:
    uxtb  w9, w2
    cmp   w9, #0x20
    b.lo  .Ldc_space
    cmp   w9, #0x7E
    b.hi  .Ldc_space
    sub   w9, w9, #0x20
    b     .Ldc_got
.Ldc_space:
    mov   w9, #0
.Ldc_got:
    lsl   x9, x9, #3                  /* glyph index * 8 */
    adrp  x10, font8x8_table
    add   x10, x10, :lo12:font8x8_table
    add   x10, x10, x9                /* r10 = glyph (8 bytes) */
    lsl   x11, x1, #12                /* y * 4096 */
    lsl   x12, x0, #2                 /* x * 4 */
    LFB_BASE x13
    add   x13, x13, x11
    add   x13, x13, x12               /* r13 = dst row 0 */
    mov   x14, x3                     /* fg */
    mov   x15, x4                     /* bg */
    mov   x16, #0                     /* glyph row 0..7 */
.Ldc_row:
    cmp   x16, #8
    b.ge  .Ldc_done
    ldrb  w17, [x10, x16]             /* bitmask, bit7 = leftmost */
    mov   x18, #0                     /* col 0..7 */
.Ldc_col:
    cmp   x18, #8
    b.ge  .Ldc_next_row
    mov   x9, #7
    sub   x9, x9, x18                 /* 7 - col */
    lsr   x9, x17, x9
    and   x9, x9, #1
    cbz   x9, .Ldc_bg
    mov   x9, x14
    b     .Ldc_put
.Ldc_bg:
    mov   x9, x15
.Ldc_put:
    str   w9, [x13, x18, lsl #2]      /* row r */
    add   x11, x13, #1, lsl #12       /* row r+1 base (+4096) */
    str   w9, [x11, x18, lsl #2]      /* row r+1 (vertical doubling) */
    add   x18, x18, #1
    b     .Ldc_col
.Ldc_next_row:
    add   x13, x13, #2, lsl #12       /* FB_STRIDE*2 = 8192 */
    add   x16, x16, #1
    b     .Ldc_row
.Ldc_done:
    ret
    .size fb_draw_char_8x16, .-fb_draw_char_8x16

/* ---------------------------------------------------------------------------
 * void fb_draw_hud_bar(uint32 bg, uint32 fg, const char *s)
 * x86 drivers.asm:573.  Supervisor top-32px HUD banner: rows 0..29 bg,
 * rows 30..31 fg separator, text at (12,7) via fb_draw_char_8x16 (max 124).
 * ------------------------------------------------------------------------- */
    .globl fb_draw_hud_bar
    .type  fb_draw_hud_bar, @function
fb_draw_hud_bar:
    str   x30, [sp, #-16]!
    stp   x19, x20, [sp, #-16]!
    stp   x21, x22, [sp, #-16]!
    mov   x20, x0                     /* bg */
    mov   x21, x1                     /* fg */
    mov   x22, x2                     /* string ptr */
    LFB_BASE x8
    dup   v1.4s, w20
    movz  x10, #0x1E00                /* 1024*30/4 = 7680 */
.Lhud_bg:
    st1   { v1.4s }, [x8], #16
    subs  x10, x10, #1
    b.ne  .Lhud_bg
    dup   v1.4s, w21
    mov   x10, #512                   /* 1024*2/4 = 512 */
.Lhud_fg:
    st1   { v1.4s }, [x8], #16
    subs  x10, x10, #1
    b.ne  .Lhud_fg
    mov   x19, #12                    /* x = 12 */
.Lhud_char:
    ldrb  w9, [x22], #1
    cbz   w9, .Lhud_done
    cmp   x19, #1012                  /* FB_WIDTH - 12 */
    b.ge  .Lhud_done
    mov   w0, w19
    mov   w1, #7
    mov   w2, w9
    mov   w3, w21                     /* fg */
    mov   w4, w20                     /* bg */
    bl    fb_draw_char_8x16
    add   x19, x19, #8
    b     .Lhud_char
.Lhud_done:
    ldp   x21, x22, [sp], #16
    ldp   x19, x20, [sp], #16
    ldr   x30, [sp], #16
    ret
    .size fb_draw_hud_bar, .-fb_draw_hud_bar

/* ---------------------------------------------------------------------------
 * void fb_blit_160x120_6x(const uint32 *src)
 * x86 drivers.asm:300.  Integer 6x nearest-neighbor upscale: 160x120 ->
 * 960x720 centred at (32,40).  g_split_mode != 0 -> 4x at (374,72).
 * Horizontal 6x = 6 str per pixel; vertical 6x = rendered row replicated to
 * the 5 rows below via a NEON ldr/str q loop (x86 `rep movsq` 480 qwords).
 * ------------------------------------------------------------------------- */
    .globl fb_blit_160x120_6x
    .type  fb_blit_160x120_6x, @function
fb_blit_160x120_6x:
    str   x30, [sp, #-16]!
    stp   x19, x20, [sp, #-16]!
    stp   x21, x22, [sp, #-16]!
    stp   x23, x24, [sp, #-16]!
    adrp  x8, g_split_mode
    add   x8, x8, :lo12:g_split_mode
    ldr   w8, [x8]
    cbz   w8, .Lb6_full
    mov   w1, #374
    mov   w2, #72
    bl    fb_blit_160x120_4x
    b     .Lb6_ret
.Lb6_full:
    mov   x19, x0                     /* src 160x120 */
    LFB_BASE x20
    mov   w8, #40
    lsl   x8, x8, #12                 /* FB160_OFF_Y * FB_STRIDE */
    add   x20, x20, x8
    mov   w8, #32
    lsl   x8, x8, #2                  /* FB160_OFF_X * 4 */
    add   x20, x20, x8                /* dst top-left (32,40) */
    mov   x21, #120                   /* FB160_HEIGHT */
.Lb6_row:
    mov   x22, x19                    /* src row */
    mov   x23, x20                    /* dst row */
    mov   x24, #160                   /* FB160_WIDTH */
.Lb6_px:
    ldr   w8, [x22], #4
    str   w8, [x23], #4               /* 6x horizontal */
    str   w8, [x23], #4
    str   w8, [x23], #4
    str   w8, [x23], #4
    str   w8, [x23], #4
    str   w8, [x23], #4
    subs  x24, x24, #1
    b.ne  .Lb6_px
    mov   x24, #5                     /* 5 vertical dups */
    mov   x11, x20
.Lb6_dup:
    add   x11, x11, #1, lsl #12       /* +FB_STRIDE */
    mov   x12, x20                    /* src = rendered row */
    mov   x13, x11                    /* dst */
    mov   x14, #240                   /* 960*4/16 = 240 */
.Lb6_dupcopy:
    ldr   q0, [x12], #16
    str   q0, [x13], #16
    subs  x14, x14, #1
    b.ne  .Lb6_dupcopy
    subs  x24, x24, #1
    b.ne  .Lb6_dup
    add   x19, x19, #640              /* FB160_STRIDE */
    add   x20, x20, #6, lsl #12       /* FB_STRIDE*6 */
    subs  x21, x21, #1
    b.ne  .Lb6_row
.Lb6_ret:
    ldp   x23, x24, [sp], #16
    ldp   x21, x22, [sp], #16
    ldp   x19, x20, [sp], #16
    ldr   x30, [sp], #16
    ret
    .size fb_blit_160x120_6x, .-fb_blit_160x120_6x

/* ---------------------------------------------------------------------------
 * void fb_blit_160x120_4x(const uint32 *src, uint32 off_x, uint32 off_y)
 * x86 drivers.asm:366.  Integer 4x upscale: 160x120 -> 640x480 at (off_x,off_y).
 * ------------------------------------------------------------------------- */
    .globl fb_blit_160x120_4x
    .type  fb_blit_160x120_4x, @function
fb_blit_160x120_4x:
    str   x30, [sp, #-16]!
    stp   x19, x20, [sp, #-16]!
    stp   x21, x22, [sp, #-16]!
    stp   x23, x24, [sp, #-16]!
    mov   x19, x0                     /* src */
    LFB_BASE x20
    lsl   x8, x2, #12                 /* off_y * 4096 */
    add   x20, x20, x8
    lsl   x8, x1, #2                  /* off_x * 4 */
    add   x20, x20, x8                /* dst */
    mov   x21, #120
.Lb4_row:
    mov   x22, x19
    mov   x23, x20
    mov   x24, #160
.Lb4_px:
    ldr   w8, [x22], #4
    str   w8, [x23], #4               /* 4x horizontal */
    str   w8, [x23], #4
    str   w8, [x23], #4
    str   w8, [x23], #4
    subs  x24, x24, #1
    b.ne  .Lb4_px
    mov   x24, #3                     /* 3 vertical dups */
    mov   x11, x20
.Lb4_dup:
    add   x11, x11, #1, lsl #12
    mov   x12, x20
    mov   x13, x11
    mov   x14, #160                   /* 640*4/16 = 160 */
.Lb4_dupcopy:
    ldr   q0, [x12], #16
    str   q0, [x13], #16
    subs  x14, x14, #1
    b.ne  .Lb4_dupcopy
    subs  x24, x24, #1
    b.ne  .Lb4_dup
    add   x19, x19, #640
    add   x20, x20, #4, lsl #12       /* FB_STRIDE*4 */
    subs  x21, x21, #1
    b.ne  .Lb4_row
    ldp   x23, x24, [sp], #16
    ldp   x21, x22, [sp], #16
    ldp   x19, x20, [sp], #16
    ldr   x30, [sp], #16
    ret
    .size fb_blit_160x120_4x, .-fb_blit_160x120_4x

/* ---------------------------------------------------------------------------
 * void fb_console_clear(void)          x86 drivers.asm:635
 * Reset cursor to (0,0); clear the console area (full) or split left panel
 * to fbc_bg.
 * ------------------------------------------------------------------------- */
    .globl fb_console_clear
    .type  fb_console_clear, @function
fb_console_clear:
    str   x30, [sp, #-16]!
    adrp  x8, fbc_col
    add   x8, x8, :lo12:fbc_col
    str   wzr, [x8]
    adrp  x8, fbc_row
    add   x8, x8, :lo12:fbc_row
    str   wzr, [x8]
    adrp  x8, g_split_mode
    add   x8, x8, :lo12:g_split_mode
    ldr   w8, [x8]
    cbnz  w8, .Lccl_split
    adrp  x8, fbc_bg
    add   x8, x8, :lo12:fbc_bg
    ldr   w0, [x8]
    bl    fb_clear_app
    b     .Lccl_ret
.Lccl_split:
    mov   w0, #SPLIT_CLEAR_X
    mov   w1, #58
    mov   w2, #SPLIT_CLEAR_W
    mov   w3, #696
    adrp  x8, fbc_bg
    add   x8, x8, :lo12:fbc_bg
    ldr   w4, [x8]
    bl    fb_fill_rect
.Lccl_ret:
    ldr   x30, [sp], #16
    ret
    .size fb_console_clear, .-fb_console_clear

/* ---------------------------------------------------------------------------
 * void fb_console_set_fg(uint32 fg)    x86 drivers.asm:652
 * ------------------------------------------------------------------------- */
    .globl fb_console_set_fg
    .type  fb_console_set_fg, @function
fb_console_set_fg:
    adrp  x8, fbc_fg
    add   x8, x8, :lo12:fbc_fg
    str   w0, [x8]
    ret
    .size fb_console_set_fg, .-fb_console_set_fg

/* ---------------------------------------------------------------------------
 * void fb_console_scroll(void)         x86 drivers.asm:656
 * Scroll the console up 16 scanlines (one text row).  Full-screen: copy
 * [origin+16..] up over [origin..], clear the bottom text row.  Split: left
 * panel only (never touches the right game pane).  Leaf (no bl) so no x30
 * save; clobbers x8-x15 + v1 (caller-saved).
 * ------------------------------------------------------------------------- */
    .globl fb_console_scroll
    .type  fb_console_scroll, @function
fb_console_scroll:
    adrp  x8, g_split_mode
    add   x8, x8, :lo12:g_split_mode
    ldr   w8, [x8]
    cbnz  w8, .Lscrl_split
    LFB_BASE x9
    mov   w10, #FBC_ORIGIN_Y
    lsl   x10, x10, #12
    add   x9, x9, x10                /* dst = console origin */
    mov   x11, x9
    mov   w12, #16
    lsl   x12, x12, #12
    add   x11, x11, x12              /* src = origin + 16 rows */
    mov   w13, #FBC_ROWS - 1
    mov   w14, #16
    mul   w13, w13, w14
    mov   w14, #FB_WIDTH / 4
    mul   w13, w13, w14              /* NEON iters */
.Lscrl_copy:
    ldr   q0, [x11], #16
    str   q0, [x9], #16
    subs  x13, x13, #1
    b.ne  .Lscrl_copy
    adrp  x8, fbc_bg
    add   x8, x8, :lo12:fbc_bg
    ldr   w14, [x8]
    dup   v1.4s, w14
    mov   x13, #16 * FB_WIDTH / 4    /* bottom text row */
.Lscrl_fill:
    st1   { v1.4s }, [x9], #16
    subs  x13, x13, #1
    b.ne  .Lscrl_fill
    adrp  x8, fbc_row
    add   x8, x8, :lo12:fbc_row
    mov   w10, #FBC_ROWS - 1
    str   w10, [x8]
    ret
.Lscrl_split:
    LFB_BASE x9
    mov   w10, #SPLIT_ORIGIN_Y
    lsl   x10, x10, #12
    add   x9, x9, x10
    mov   w10, #SPLIT_CLEAR_X
    lsl   x10, x10, #2
    add   x9, x9, x10                /* rbx */
    mov   w11, #SPLIT_ROWS - 1
    mov   w12, #16
    mul   w11, w11, w12              /* scanlines */
.Lscrl_srow:
    add   x14, x9, #16, lsl #12      /* rsi = rbx + 16 rows */
    mov   x13, x9                    /* rdi = rbx (copy; x9 stays) */
    mov   x15, #SPLIT_CLEAR_W / 4    /* NEON iters (352px = 88) */
.Lscrlscopy:
    ldr   q0, [x14], #16
    str   q0, [x13], #16
    subs  x15, x15, #1
    b.ne  .Lscrlscopy
    add   x9, x9, #FB_STRIDE
    subs  w11, w11, #1
    b.ne  .Lscrl_srow
    adrp  x8, fbc_bg
    add   x8, x8, :lo12:fbc_bg
    ldr   w12, [x8]
    dup   v1.4s, w12
    mov   w11, #16
.Lscrlsclr:
    mov   x13, x9                    /* rdi = rbx */
    mov   x15, #SPLIT_CLEAR_W / 4
.Lscrlsclr2:
    st1   { v1.4s }, [x13], #16
    subs  x15, x15, #1
    b.ne  .Lscrlsclr2
    add   x9, x9, #FB_STRIDE
    subs  w11, w11, #1
    b.ne  .Lscrlsclr
    adrp  x8, fbc_row
    add   x8, x8, :lo12:fbc_row
    mov   w10, #SPLIT_ROWS - 1
    str   w10, [x8]
    ret
    .size fb_console_scroll, .-fb_console_scroll

/* ---------------------------------------------------------------------------
 * void fb_console_putc(uint32 ch)      x86 drivers.asm:716
 * Print one char at the console cursor (\n \r \b handled), advance the
 * cursor, scroll on row overflow.  x19 (ch) is held across the fb_draw_char
 * call so it is saved.
 * ------------------------------------------------------------------------- */
    .globl fb_console_putc
    .type  fb_console_putc, @function
fb_console_putc:
    str   x30, [sp, #-16]!
    stp   x19, x20, [sp, #-16]!
    cmp   w0, #10
    b.eq  .Lputc_nl
    cmp   w0, #13
    b.eq  .Lputc_cr
    cmp   w0, #8
    b.eq  .Lputc_bs
    cmp   w0, #0x20
    b.lt  .Lputc_ret
    cmp   w0, #0x7E
    b.gt  .Lputc_ret
    mov   w19, w0                    /* ch */
    adrp  x8, fbc_col
    add   x8, x8, :lo12:fbc_col
    ldr   w0, [x8]
    lsl   w0, w0, #3                 /* x = col*8 */
    adrp  x8, fbc_row
    add   x8, x8, :lo12:fbc_row
    ldr   w1, [x8]
    lsl   w1, w1, #4                 /* y = row*16 */
    adrp  x8, g_split_mode
    add   x8, x8, :lo12:g_split_mode
    ldr   w8, [x8]
    cbnz  w8, .Lputc_psplit
    add   w0, w0, #FBC_ORIGIN_X
    add   w1, w1, #FBC_ORIGIN_Y
    b     .Lputc_draw
.Lputc_psplit:
    add   w0, w0, #SPLIT_ORIGIN_X
    add   w1, w1, #SPLIT_ORIGIN_Y
.Lputc_draw:
    mov   w2, w19                    /* ch */
    adrp  x8, fbc_fg
    add   x8, x8, :lo12:fbc_fg
    ldr   w3, [x8]
    adrp  x8, fbc_bg
    add   x8, x8, :lo12:fbc_bg
    ldr   w4, [x8]
    bl    fb_draw_char_8x16
    adrp  x8, fbc_col
    add   x8, x8, :lo12:fbc_col
    ldr   w5, [x8]
    add   w5, w5, #1
    adrp  x8, g_split_mode
    add   x8, x8, :lo12:g_split_mode
    ldr   w8, [x8]
    mov   w6, #FBC_COLS
    cbnz  w8, .Lputc_csplit
    b     .Lputc_chkcol
.Lputc_csplit:
    mov   w6, #SPLIT_COLS
.Lputc_chkcol:
    cmp   w5, w6
    b.lt  .Lputc_storecol
    adrp  x8, fbc_col
    add   x8, x8, :lo12:fbc_col
    str   wzr, [x8]
    b     .Lputc_advrow
.Lputc_storecol:
    adrp  x8, fbc_col
    add   x8, x8, :lo12:fbc_col
    str   w5, [x8]
    b     .Lputc_ret
.Lputc_cr:
    adrp  x8, fbc_col
    add   x8, x8, :lo12:fbc_col
    str   wzr, [x8]
    b     .Lputc_ret
.Lputc_bs:
    adrp  x8, fbc_col
    add   x8, x8, :lo12:fbc_col
    ldr   w5, [x8]
    cbz   w5, .Lputc_ret
    sub   w5, w5, #1
    str   w5, [x8]
    mov   w0, w5
    lsl   w0, w0, #3                 /* x = col*8 */
    adrp  x8, fbc_row
    add   x8, x8, :lo12:fbc_row
    ldr   w1, [x8]
    lsl   w1, w1, #4                 /* y = row*16 */
    adrp  x8, g_split_mode
    add   x8, x8, :lo12:g_split_mode
    ldr   w8, [x8]
    cbnz  w8, .Lputc_bsplit
    add   w0, w0, #FBC_ORIGIN_X
    add   w1, w1, #FBC_ORIGIN_Y
    b     .Lputc_bdraw
.Lputc_bsplit:
    add   w0, w0, #SPLIT_ORIGIN_X
    add   w1, w1, #SPLIT_ORIGIN_Y
.Lputc_bdraw:
    mov   w2, #0x20                  /* ch = ' ' */
    adrp  x8, fbc_fg
    add   x8, x8, :lo12:fbc_fg
    ldr   w3, [x8]
    adrp  x8, fbc_bg
    add   x8, x8, :lo12:fbc_bg
    ldr   w4, [x8]
    bl    fb_draw_char_8x16
    b     .Lputc_ret
.Lputc_nl:
    adrp  x8, fbc_col
    add   x8, x8, :lo12:fbc_col
    str   wzr, [x8]
.Lputc_advrow:
    adrp  x8, fbc_row
    add   x8, x8, :lo12:fbc_row
    ldr   w5, [x8]
    add   w5, w5, #1
    adrp  x8, g_split_mode
    add   x8, x8, :lo12:g_split_mode
    ldr   w8, [x8]
    mov   w6, #FBC_ROWS
    cbnz  w8, .Lputc_rsplit
    b     .Lputc_chkrow
.Lputc_rsplit:
    mov   w6, #SPLIT_ROWS
.Lputc_chkrow:
    cmp   w5, w6
    b.lt  .Lputc_storerow
    bl    fb_console_scroll
    b     .Lputc_ret
.Lputc_storerow:
    adrp  x8, fbc_row
    add   x8, x8, :lo12:fbc_row
    str   w5, [x8]
.Lputc_ret:
    ldp   x19, x20, [sp], #16
    ldr   x30, [sp], #16
    ret
    .size fb_console_putc, .-fb_console_putc

/* ---------------------------------------------------------------------------
 * void fb_console_write_cstr(const char *s)  x86 drivers.asm:812
 * ------------------------------------------------------------------------- */
    .globl fb_console_write_cstr
    .type  fb_console_write_cstr, @function
fb_console_write_cstr:
    str   x30, [sp, #-16]!
    stp   x19, x20, [sp, #-16]!
    mov   x19, x0
.Lwcstr_lp:
    ldrb  w0, [x19], #1
    cbz   w0, .Lwcstr_done
    bl    fb_console_putc
    b     .Lwcstr_lp
.Lwcstr_done:
    ldp   x19, x20, [sp], #16
    ldr   x30, [sp], #16
    ret
    .size fb_console_write_cstr, .-fb_console_write_cstr

/* ===========================================================================
 * INPUT LAYER  — x86 drivers.asm ps2_* lift.
 *
 * Hardware note (verified, not assumed): QEMU aarch64 `virt` instantiates NO
 * i8042/PS-2 controller -- its generated DTB has no i8042/kbd/ps2 node and
 * `qemu-system-aarch64 -M virt -device help` lists no 8042/ps2 device -- and
 * A64 has no port I/O for the x86 `in al,0x60/0x64`.  So the *only*
 * ISA/board-specific part of ps2_poll_all is the byte source, isolated in
 * ps2_hw_get_byte below (returns "no byte" -> behaviourally identical to an
 * x86 box with no keyboard attached).  Every decode rule (make/break, shift,
 * ESC-abort flag, scancode->ASCII tables, 64-byte key ring, 3-byte mouse
 * packet with sign-extend + clamp) is lifted unchanged and split out as
 * ps2_feed_byte so the decode path is unit-testable with no hardware.
 * Wave m8d-2 already established PL011 UART RX as this platform's textual
 * input source (it feeds INP_LAST_KEY); this layer adds the games' live key
 * bitmap / mouse state on the same InputState struct.
 * ========================================================================= */

    /* constants.inc:124-133 InputState (at g_abi_page + 0x40). */
    .set INP_MOUSE_X,        0x00
    .set INP_MOUSE_Y,        0x04
    .set INP_MOUSE_DX,       0x08
    .set INP_MOUSE_DY,       0x0C
    .set INP_MOUSE_BUTTONS,  0x10
    .set INP_LAST_KEY,       0x14
    .set INP_LAST_SCANCODE,  0x18
    .set INP_KEY_SEQ,        0x1C
    .set INP_KEYS,           0x20
    .set ABI_INPUT,          0x40          /* InputState offset inside abi page */

    .section .rodata
    .balign 16
/* scancode set 1 -> ASCII, normal / shifted (x86 drivers.asm:1491,1498).
 * Written as hex: gas has no NASM-style 'x' character literals. */
    .globl ps2_tbl_norm
ps2_tbl_norm:
    .byte 0x00,0x1B,0x31,0x32,0x33,0x34,0x35,0x36
    .byte 0x37,0x38,0x39,0x30,0x2D,0x3D,0x08,0x09
    .byte 0x71,0x77,0x65,0x72,0x74,0x79,0x75,0x69
    .byte 0x6F,0x70,0x5B,0x5D,0x0A,0x00,0x61,0x73
    .byte 0x64,0x66,0x67,0x68,0x6A,0x6B,0x6C,0x3B
    .byte 0x27,0x60,0x00,0x5C,0x7A,0x78,0x63,0x76
    .byte 0x62,0x6E,0x6D,0x2C,0x2E,0x2F,0x00,0x2A
    .byte 0x00,0x20,0x00,0x00,0x00,0x00,0x00,0x00
    .space 64, 0x00
    .globl ps2_tbl_shift
ps2_tbl_shift:
    .byte 0x00,0x1B,0x21,0x40,0x23,0x24,0x25,0x5E
    .byte 0x26,0x2A,0x28,0x29,0x5F,0x2B,0x08,0x09
    .byte 0x51,0x57,0x45,0x52,0x54,0x59,0x55,0x49
    .byte 0x4F,0x50,0x7B,0x7D,0x0A,0x00,0x41,0x53
    .byte 0x44,0x46,0x47,0x48,0x4A,0x4B,0x4C,0x3A
    .byte 0x22,0x7E,0x00,0x7C,0x5A,0x58,0x43,0x56
    .byte 0x42,0x4E,0x4D,0x3C,0x3E,0x3F,0x00,0x2A
    .byte 0x00,0x20,0x00,0x00,0x00,0x00,0x00,0x00
    .space 64, 0x00

    .section .bss
    .align 4
key_ring_head:
    .space 4
key_ring_tail:
    .space 4
key_ring_buf:
    .space 64
mouse_pkt:
    .space 4
mouse_cycle:
    .space 1
ps2_shift:
    .space 1
    .globl g_esc_pressed
g_esc_pressed:
    .space 1

    .text

/* ---------------------------------------------------------------------------
 * int64 ps2_hw_get_byte(void) -> bit0..7 = data, bit8 = aux(mouse) flag,
 * or -1 when no byte is pending.
 * The x86 original is `in al,PS2_STATUS(0x64)` + `in al,PS2_DATA(0x60)`; the
 * aux bit is status bit 5, carried here in bit 8.
 * No such controller exists on aarch64 virt (see the note above), so this is
 * the single place a PS/2 host bridge (i8042-MMIO / PL050 on Pi4 SPI) would
 * be read.  Returns -1 = "output buffer empty".  NOTE: must return a *64-bit*
 * -1 — the drain loop signs on x0; a 32-bit mov here zero-extends to
 * 0xFFFFFFFF (positive) and the loop would feed garbage.
 * ------------------------------------------------------------------------- */
    .globl ps2_hw_get_byte
    .type  ps2_hw_get_byte, @function
ps2_hw_get_byte:
    mov   x0, #-1
    ret
    .size ps2_hw_get_byte, .-ps2_hw_get_byte

/* ---------------------------------------------------------------------------
 * void ps2_poll_all(void)                    x86 drivers.asm:1280
 * Drain up to 32 bytes from the controller into the decoder.
 * ------------------------------------------------------------------------- */
    .globl ps2_poll_all
    .type  ps2_poll_all, @function
ps2_poll_all:
    stp   x19, x30, [sp, #-16]!
    mov   x19, #32                       /* bound work per poll */
.Lpa_lp:
    bl    ps2_hw_get_byte
    tst   x0, x0
    b.lt  .Lpa_done
    lsr   w1, w0, #8                     /* bit 8 = aux (mouse) flag */
    and   w1, w1, #1
    and   w0, w0, #0xFF                  /* data byte */
    bl    ps2_feed_byte
    subs  x19, x19, #1
    b.ne  .Lpa_lp
.Lpa_done:
    ldp   x19, x30, [sp], #16
    ret
    .size ps2_poll_all, .-ps2_poll_all

/* ---------------------------------------------------------------------------
 * void ps2_feed_byte(uint8 b, uint32 aux)      x86 drivers.asm:1295-1440
 * x0 = raw PS/2 byte, w1 != 0 -> aux (mouse) device.  The full scancode /
 * packet decode lifted verbatim from the x86 poll loop body; split out so it
 * is reachable (and testable) without a PS/2 host controller.
 * ------------------------------------------------------------------------- */
    .globl ps2_feed_byte
    .type  ps2_feed_byte, @function
ps2_feed_byte:
    stp   x19, x20, [sp, #-16]!
    stp   x21, x22, [sp, #-16]!
    adrp  x19, g_abi_page
    add   x19, x19, :lo12:g_abi_page
    add   x19, x19, #ABI_INPUT           /* x19 = InputState * */
    and   w20, w0, #0xFF                 /* x20 = byte */
    cbnz  w1, .Lfb_mouse

    /* ---- keyboard: scancode set 1 ---- */
    cmp   w20, #0xE0
    b.eq  .Lfb_ret
    cmp   w20, #0xE1
    b.eq  .Lfb_ret
    mov   w21, w20
    and   w21, w21, #0x7F                /* scancode index */
    tst   w20, #0x80
    b.ne  .Lfb_release

    mov   w9, #1
    add   x8, x19, #INP_KEYS
    strb  w9, [x8, x21]                  /* keys[sc] = 1 */
    str   w21, [x19, #INP_LAST_SCANCODE]
    ldr   w9, [x19, #INP_KEY_SEQ]
    add   w9, w9, #1
    str   w9, [x19, #INP_KEY_SEQ]
    cmp   w20, #0x2A
    b.eq  .Lfb_shift_on
    cmp   w20, #0x36
    b.eq  .Lfb_shift_on
    cmp   w20, #0x01
    b.ne  .Lfb_ascii
    adrp  x8, g_esc_pressed
    add   x8, x8, :lo12:g_esc_pressed
    mov   w9, #1
    strb  w9, [x8]                       /* ESC -> sandbox abort flag */
.Lfb_ascii:
    adrp  x8, ps2_shift
    add   x8, x8, :lo12:ps2_shift
    ldrb  w9, [x8]
    cbnz  w9, .Lfb_shifted
    adrp  x8, ps2_tbl_norm
    add   x8, x8, :lo12:ps2_tbl_norm
    b     .Lfb_lookup
.Lfb_shifted:
    adrp  x8, ps2_tbl_shift
    add   x8, x8, :lo12:ps2_tbl_shift
.Lfb_lookup:
    ldrb  w9, [x8, x21]
    cbz   w9, .Lfb_ret
    str   w9, [x19, #INP_LAST_KEY]
    adrp  x10, key_ring_head
    add   x10, x10, :lo12:key_ring_head
    ldr   w11, [x10]                     /* head */
    adrp  x12, key_ring_tail
    add   x12, x12, :lo12:key_ring_tail
    ldr   w12, [x12]                     /* tail */
    add   w13, w11, #1
    and   x13, x13, #63
    cmp   w13, w12
    b.eq  .Lfb_ret                       /* ring full -> drop */
    adrp  x14, key_ring_buf
    add   x14, x14, :lo12:key_ring_buf
    strb  w9, [x14, x11]
    str   w13, [x10]
    b     .Lfb_ret
.Lfb_shift_on:
    adrp  x8, ps2_shift
    add   x8, x8, :lo12:ps2_shift
    mov   w9, #1
    strb  w9, [x8]
    b     .Lfb_ret
.Lfb_release:
    add   x8, x19, #INP_KEYS
    strb  wzr, [x8, x21]                 /* keys[sc] = 0 */
    cmp   w20, #0xAA
    b.eq  .Lfb_shift_off
    cmp   w20, #0xB6
    b.eq  .Lfb_shift_off
    b     .Lfb_ret
.Lfb_shift_off:
    adrp  x8, ps2_shift
    add   x8, x8, :lo12:ps2_shift
    strb  wzr, [x8]

.Lfb_ret:
    ldp   x21, x22, [sp], #16
    ldp   x19, x20, [sp], #16
    ret

/* ---- mouse: standard 3-byte packet (x86 drivers.asm:1363) ---- */
.Lfb_mouse:
    adrp  x8, mouse_cycle
    add   x8, x8, :lo12:mouse_cycle
    ldrb  w22, [x8]
    cbz   w22, .Lfb_m0
    cmp   w22, #1
    b.eq  .Lfb_m1
    adrp  x9, mouse_pkt
    add   x9, x9, :lo12:mouse_pkt
    strb  w20, [x9, #2]                  /* byte 2 closes the packet */
    strb  wzr, [x8]
    ldrb  w21, [x9]                      /* flags */
    and   w10, w21, #7
    str   w10, [x19, #INP_MOUSE_BUTTONS]
    tst   x21, #0xC0
    b.ne  .Lfb_ret                       /* X/Y overflow -> ignore deltas */
    mov   w10, #0xFFFFFF00
    ldrb  w0, [x9, #1]                   /* dX */
    tst   x21, #0x10
    b.eq  .Lfb_dxpos
    orr   w0, w0, w10                    /* sign-extend */
.Lfb_dxpos:
    str   w0, [x19, #INP_MOUSE_DX]
    ldr   w11, [x19, #INP_MOUSE_X]
    add   w0, w0, w11
    cmp   w0, #0
    b.ge  .Lfb_mxlo
    mov   w0, wzr
.Lfb_mxlo:
    cmp   w0, #APP_FB_WIDTH - 1
    b.le  .Lfb_mxhi
    mov   w0, #APP_FB_WIDTH - 1
.Lfb_mxhi:
    str   w0, [x19, #INP_MOUSE_X]
    ldrb  w0, [x9, #2]                   /* dY */
    tst   x21, #0x20
    b.eq  .Lfb_dypos
    orr   w0, w0, w10                    /* sign-extend */
.Lfb_dypos:
    str   w0, [x19, #INP_MOUSE_DY]
    ldr   w11, [x19, #INP_MOUSE_Y]
    sub   w11, w11, w0                   /* PS/2 Y is up-positive */
    cmp   w11, #0
    b.ge  .Lfb_mylo
    mov   w11, wzr
.Lfb_mylo:
    cmp   w11, #APP_FB_HEIGHT - 1
    b.le  .Lfb_myhi
    mov   w11, #APP_FB_HEIGHT - 1
.Lfb_myhi:
    str   w11, [x19, #INP_MOUSE_Y]
    b     .Lfb_ret
.Lfb_m0:
    tst   w20, #0x08                     /* bit3 set = valid byte 0 (resync) */
    b.eq  .Lfb_ret
    adrp  x9, mouse_pkt
    add   x9, x9, :lo12:mouse_pkt
    strb  w20, [x9]
    mov   w10, #1
    adrp  x8, mouse_cycle
    add   x8, x8, :lo12:mouse_cycle
    strb  w10, [x8]
    b     .Lfb_ret
.Lfb_m1:
    adrp  x9, mouse_pkt
    add   x9, x9, :lo12:mouse_pkt
    strb  w20, [x9, #1]
    mov   w10, #2
    adrp  x8, mouse_cycle
    add   x8, x8, :lo12:mouse_cycle
    strb  w10, [x8]
    b     .Lfb_ret
    .size ps2_feed_byte, .-ps2_feed_byte

/* ---------------------------------------------------------------------------
 * uint32 ps2_sample_input5(void) -> 5-bit mask  x86 drivers.asm:455
 * bit0 L, bit1 R, bit2 U, bit3 D, bit4 Action.  A/left, D/right, W/up,
 * S/down, Space or mouse-L = action.
 * ------------------------------------------------------------------------- */
    .globl ps2_sample_input5
    .type  ps2_sample_input5, @function
ps2_sample_input5:
    stp   x19, x20, [sp, #-16]!
    str   x30, [sp, #-16]!
    bl    ps2_poll_all
    adrp  x19, g_abi_page
    add   x19, x19, :lo12:g_abi_page
    add   x19, x19, #ABI_INPUT
    add   x8, x19, #INP_KEYS
    mov   w20, wzr                       /* mask */
    ldrb  w0, [x8, #0x1E]                /* 'A' */
    ldrb  w1, [x8, #0x4B]                /* Left  */
    orr   w0, w0, w1
    cbz   w0, .Lsi_1
    orr   w20, w20, #1
.Lsi_1:
    ldrb  w0, [x8, #0x20]                /* 'D' */
    ldrb  w1, [x8, #0x4D]                /* Right */
    orr   w0, w0, w1
    cbz   w0, .Lsi_2
    orr   w20, w20, #2
.Lsi_2:
    ldrb  w0, [x8, #0x11]                /* 'W' */
    ldrb  w1, [x8, #0x48]                /* Up */
    orr   w0, w0, w1
    cbz   w0, .Lsi_3
    orr   w20, w20, #4
.Lsi_3:
    ldrb  w0, [x8, #0x1F]                /* 'S' */
    ldrb  w1, [x8, #0x50]                /* Down */
    orr   w0, w0, w1
    cbz   w0, .Lsi_4
    orr   w20, w20, #8
.Lsi_4:
    ldrb  w0, [x8, #0x39]                /* Space */
    cbnz  w0, .Lsi_act
    ldr   w1, [x19, #INP_MOUSE_BUTTONS]
    tst   w1, #1
    b.eq  .Lsi_done
.Lsi_act:
    orr   w20, w20, #16
.Lsi_done:
    mov   w0, w20
    ldr   x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret
    .size ps2_sample_input5, .-ps2_sample_input5

/* ---------------------------------------------------------------------------
 * void ps2_flush_keys(void)                  x86 drivers.asm:1443
 * ------------------------------------------------------------------------- */
    .globl ps2_flush_keys
    .type  ps2_flush_keys, @function
ps2_flush_keys:
    str   x30, [sp, #-16]!
    bl    ps2_poll_all
    adrp  x8, key_ring_head
    add   x8, x8, :lo12:key_ring_head
    str   wzr, [x8]
    adrp  x8, key_ring_tail
    add   x8, x8, :lo12:key_ring_tail
    str   wzr, [x8]
    adrp  x8, g_esc_pressed
    add   x8, x8, :lo12:g_esc_pressed
    strb  wzr, [x8]
    ldr   x30, [sp], #16
    ret
    .size ps2_flush_keys, .-ps2_flush_keys

/* ---------------------------------------------------------------------------
 * int32 ps2_pop_key(void) -> ASCII or -1     x86 drivers.asm:1450
 * ------------------------------------------------------------------------- */
    .globl ps2_pop_key
    .type  ps2_pop_key, @function
ps2_pop_key:
    adrp  x8, key_ring_tail
    add   x8, x8, :lo12:key_ring_tail
    ldr   w9, [x8]
    adrp  x10, key_ring_head
    add   x10, x10, :lo12:key_ring_head
    ldr   w11, [x10]
    cmp   w9, w11
    b.eq  .Lpk_empty
    adrp  x12, key_ring_buf
    add   x12, x12, :lo12:key_ring_buf
    ldrb  w0, [x12, x9]
    add   w9, w9, #1
    and   w9, w9, #63
    str   w9, [x8]
    ret
.Lpk_empty:
    mov   w0, #-1
    ret
    .size ps2_pop_key, .-ps2_pop_key

/* ---------------------------------------------------------------------------
 * void console_putc(uint32 ch)           x86 drivers.asm:827
 * Unified output: serial (COM1 -> PL011) + the framebuffer console.
 * ------------------------------------------------------------------------- */
    .globl console_putc
    .type  console_putc, @function
console_putc:
    stp   x19, x30, [sp, #-16]!
    mov   w19, w0
    bl    uart_putc
    mov   w0, w19
    bl    fb_console_putc
    ldp   x19, x30, [sp], #16
    ret
    .size console_putc, .-console_putc

/* ---------------------------------------------------------------------------
 * void console_write_cstr(const char *s) x86 drivers.asm:837
 * ------------------------------------------------------------------------- */
    .globl console_write_cstr
    .type  console_write_cstr, @function
console_write_cstr:
    stp   x19, x30, [sp, #-16]!
    mov   x19, x0
.Lcwc_lp:
    ldrb  w0, [x19]
    cbz   w0, .Lcwc_done
    bl    uart_putc
    ldrb  w0, [x19]
    bl    fb_console_putc
    add   x19, x19, #1
    b     .Lcwc_lp
.Lcwc_done:
    ldp   x19, x30, [sp], #16
    ret
    .size console_write_cstr, .-console_write_cstr

/* ---------------------------------------------------------------------------
 * void pit_delay_us(uint64 us)           x86 drivers.asm:1039
 * The 8254 PIT does not exist on qemu aarch64 virt (no node in its generated
 * DTB, no such -device model), so the same "wait N microseconds" contract is
 * served by the ARM generic timer: ticks = us * CNTFRQ_EL0 / 1e6, minimum 1
 * tick (both rounding rules match the x86), then spin until CNTPCT_EL0 passes
 * start+ticks.  The x86 chunking at 50000 ticks only existed to re-arm the
 * 16-bit counter channel, which this timer does not need.
 * ------------------------------------------------------------------------- */
    .globl pit_delay_us
    .type  pit_delay_us, @function
pit_delay_us:
    stp   x19, x20, [sp, #-16]!
    mrs   x1, CNTFRQ_EL0
    mul   x0, x0, x1
    ldr   x2, =1000000
    udiv  x19, x0, x2                    /* ticks */
    cbnz  x19, .Ldu_have
    mov   x19, #1
.Ldu_have:
    mrs   x20, CNTPCT_EL0
    add   x20, x20, x19                  /* deadline */
.Ldu_lp:
    mrs   x0, CNTPCT_EL0
    cmp   x0, x20
    b.lt  .Ldu_lp
    ldp   x19, x20, [sp], #16
    ret
    .size pit_delay_us, .-pit_delay_us

.text

/* ============================================================================
 * int serial_putc(char c) and void pit_wait_ticks(uint32 ticks)
 * x86 src/drivers.asm:1104 and :1136.
 *
 * Neither is a lift.  Both x86 bodies are port I/O -- they poll the 16550's
 * THR-empty bit and out() the byte, or program PIT channel 2 and poll its output
 * flip-flop -- and AArch64 has no port I/O at all.  This port already carries the
 * equivalents elsewhere, so the honest translation is a wrapper over them rather than
 * a reimplementation of hardware that is not here:
 *   * serial_putc  -> uart_putc, which blocks on the PL011's busy flag: same contract
 *     (do not return until the byte is handed to the console).  A tail branch, so this
 *     costs nothing over calling uart_putc directly; it exists so that code lifted from
 *     the x86 sources keeps its call target.
 *   * pit_wait_ticks -> pit_delay_us, which spins on CNTPCT_EL0.  One x86 tick here is
 *     a millisecond -- the record field is named SBR_TICKS_MS for the same reason -- so
 *     the conversion is a multiply by 1000.  It calls, so x30 is saved (#281).
 * Anything that later decides these two names are the wrong vocabulary for an ARM port
 * can rename the call sites and delete this block; until then the dependency graph the
 * census tool walks is satisfied, which is what keeps that tool's output usable as a
 * progress measure.
 * ------------------------------------------------------------------------- */
    .globl serial_putc
serial_putc:
    b       uart_putc
    .size serial_putc, .-serial_putc

    .globl pit_wait_ticks
pit_wait_ticks:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     w1, #1000
    mul     w0, w0, w1                /* milliseconds to microseconds */
    bl      pit_delay_us
    ldp     x29, x30, [sp], #16
    ret
    .size pit_wait_ticks, .-pit_wait_ticks
/* ============================================================================
 * batch B8: the serial text helpers (x86 src/drivers.asm:116-175, 65 lines).
 *
 * These three are the base of the run160_program chain: print_eval_fault and
 * print_eval_timeout format through them, and run160_program formats through
 * those.  They are small, but each one makes a real call inside a loop, so each
 * needs x30 saved -- and two of them also keep a live value across that call in a
 * callee-saved register, which is the #296 rule in its plainest form.
 * ==========================================================================*/

/* void serial_write_cstr(const char *s)   x86 drivers.asm:116
 *
 * rbx is the walk cursor and has to survive serial_putc, so it becomes x19.  The
 * loop body is one call per byte, which is why x30 cannot be left alone. */
    .globl serial_write_cstr
    .type  serial_write_cstr, @function
serial_write_cstr:
    stp   x29, x30, [sp, #-16]!
    mov   x29, sp
    stp   x19, x20, [sp, #-16]!
    mov   x19, x0                     /* the cursor */
.Lswc_lp:
    ldrb  w9, [x19]
    cbz   w9, .Lswc_done
    mov   w0, w9
    bl    serial_putc
    add   x19, x19, #1
    b     .Lswc_lp
.Lswc_done:
    ldp   x19, x20, [sp], #16
    ldp   x29, x30, [sp], #16
    ret
    .size serial_write_cstr, .-serial_write_cstr

/* void serial_write_hex64(uint64 v)   x86 drivers.asm:130
 *
 * Emits all sixteen nibbles, most significant first.  The x86 walks the shift
 * down from 60 with `sub ebx,4` / `jns`, i.e. signed, and 60..0 never leaves the
 * positive half so the polarity is unobservable here -- kept signed anyway,
 * because the reference is explicit and a future wider value would diverge
 * otherwise (retro #525). */
    .globl serial_write_hex64
    .type  serial_write_hex64, @function
serial_write_hex64:
    stp   x29, x30, [sp, #-16]!
    stp   x19, x20, [sp, #-16]!
    mov   x29, sp
    mov   x20, x0                     /* the value */
    mov   w19, #60                    /* the shift */
.Lswh_lp:
    mov   x9, x20
    lsr   x9, x9, x19                 /* variable shift: LSRV */
    and   w9, w9, #0x0F               /* the 32-bit and zero-extends the top half */
    adrp  x10, hex_digits
    add   x10, x10, :lo12:hex_digits
    ldrb  w0, [x10, x9]               /* fact #505: LDR's register offset rejects a 32-bit index */
    bl    serial_putc
    subs  w19, w19, #4                  /* m121: was `sub` (no flags!) -- b.ge then
                                         * tested uart_putc's stale `tst w2,#0x20`
                                         * flags (N=0,V=0 -> ge always true), so the
                                         * loop never exited and printed the same
                                         * 16-digit pattern forever.  subs sets the
                                         * flags b.ge needs.  Latent until eval160
                                         * was the first caller ever to run it. */
    b.ge  .Lswh_lp                    /* jns: loop while the shift stays >= 0 */
    ldp   x19, x20, [sp], #16
    ldp   x29, x30, [sp], #16
    ret
    .size serial_write_hex64, .-serial_write_hex64

/* void serial_write_dec(uint64 v)   x86 drivers.asm:149
 *
 * Digits come out of a divide least-significant first, so the x86 writes them
 * backwards into a buffer and hands the buffer to serial_write_cstr.  A64 has no
 * div instruction that leaves the remainder in a register of its own: udiv gives
 * the quotient and msub recovers the remainder, which is the same two-step the
 * x86's rdx implies.  The zero case is special-cased in the source because the
 * loop below would emit nothing at all for v == 0. */
    .globl serial_write_dec
    .type  serial_write_dec, @function
serial_write_dec:
    sub   sp, sp, #64
    stp   x29, x30, [sp]
    stp   x19, x20, [sp, #16]
    mov   x29, sp
    /* the buffer is [sp,#32..63]; the saves occupy [sp,#0..31] */
    mov   x19, x0                     /* the remaining value */
    add   x20, sp, #63                /* the write cursor */
    strb  wzr, [x20]
    cbnz  x19, .Lswd_div
    sub   x20, x20, #1
    mov   w9, #'0'
    strb  w9, [x20]
    b     .Lswd_emit
.Lswd_div:
    cbz   x19, .Lswd_emit
    mov   w10, #10
    udiv  x9, x19, x10
    msub  x11, x9, x10, x19           /* the remainder */
    add   w11, w11, #'0'
    sub   x20, x20, #1
    strb  w11, [x20]
    mov   x19, x9
    b     .Lswd_div
.Lswd_emit:
    mov   x0, x20
    bl    serial_write_cstr
    ldp   x19, x20, [sp, #16]
    ldp   x29, x30, [sp]
    add   sp, sp, #64
    ret
    .size serial_write_dec, .-serial_write_dec
