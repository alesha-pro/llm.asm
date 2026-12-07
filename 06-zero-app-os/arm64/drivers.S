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
g_split_mode:
    .space 4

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
