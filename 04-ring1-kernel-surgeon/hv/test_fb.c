/* test_fb.c -- m126: runtime proof that the ARM64 framebuffer renderer
 * (fb.c) works.  fb.c is pure portable C -- it compiled clean for AArch64
 * with -Wall -Wextra UNCHANGED (no arch guards needed, unlike npt.c/smp.c),
 * so this test only has to prove the rendering primitives behave: fb_init
 * layout defaults, fb_put_pixel + bounds clipping, fb_fill_rect,
 * fb_draw_border, and the FONT_8X16 glyph path (fb_draw_char / fb_draw_str).
 * The framebuffer is a synthetic in-RAM buffer, so pixels are read straight
 * back and checked bit-exactly against the VGA font data.
 *
 * Teeth: put_ok pins the identity pack_rgb (default 16/8/0 layout); clip_ok
 * fails if ANY out-of-range coordinate writes; fill_ok/border_ok check the
 * interior/exterior split; glyph_ok/str_ok recompute every pixel from
 * FONT_8X16 so a wrong bit order (0x80>>col vs 1<<col) or advance fails.
 *
 * Build + run: see the test-fb target in ../arm64/Makefile. */
#include "types.h"
#include "fb.h"
#include "font8x16.h"

#define FB_W 64
#define FB_H 32
static uint32_t g_fb_buf[FB_W * FB_H] __attribute__((aligned(16)));

static void fb_clear(void) {
    for (int i = 0; i < FB_W * FB_H; i++) g_fb_buf[i] = 0;
}

void test_fb_main(void) {
    enable_avx2_cpu();

    FbInfo info = {0};
    info.addr   = (uint64_t)(uintptr_t)g_fb_buf;
    info.pitch  = FB_W * 4;          /* bpp=32 -> 4 bytes/pixel, contiguous rows */
    info.width  = FB_W;
    info.height = FB_H;
    info.bpp    = 32;
    fb_init(&info);                  /* red/green/blue_size==0 -> fb_init sets 16/8/0 */

    int init_ok = g_fb.ready && g_fb.red_pos == 16 &&
                  g_fb.green_pos == 8 && g_fb.blue_pos == 0;

    /* fb_put_pixel: default layout => pack_rgb is identity (r<<16|g<<8|b) */
    fb_clear();
    fb_put_pixel(10, 5, 0xAABBCC);
    int put_ok = (g_fb_buf[5 * FB_W + 10] == 0xAABBCC);

    /* bounds clipping: every out-of-range coordinate must be ignored */
    fb_clear();
    fb_put_pixel(-1, 0, 0xFFFFFF);
    fb_put_pixel(FB_W, 0, 0xFFFFFF);
    fb_put_pixel(0, -1, 0xFFFFFF);
    fb_put_pixel(0, FB_H, 0xFFFFFF);
    int clip_ok = 1;
    for (int i = 0; i < FB_W * FB_H; i++) if (g_fb_buf[i] != 0) clip_ok = 0;

    /* fb_fill_rect: interior filled, exterior untouched */
    fb_clear();
    fb_fill_rect(4, 4, 16, 8, 0x112233);
    int fill_ok = 1;
    for (int y = 0; y < FB_H; y++)
        for (int x = 0; x < FB_W; x++) {
            uint32_t want = (x >= 4 && x < 20 && y >= 4 && y < 12) ? 0x112233 : 0;
            if (g_fb_buf[y * FB_W + x] != want) fill_ok = 0;
        }

    /* fb_draw_border: 4 edges of thickness t filled, interior empty */
    fb_clear();
    fb_draw_border(4, 4, 16, 8, 2, 0x445566);
    int border_ok = 1;
    for (int y = 0; y < FB_H; y++)
        for (int x = 0; x < FB_W; x++) {
            bool in_rect = (x >= 4 && x < 20 && y >= 4 && y < 12);
            bool interior = (x >= 6 && x < 18 && y >= 6 && y < 10);
            uint32_t want = (in_rect && !interior) ? 0x445566 : 0;
            if (g_fb_buf[y * FB_W + x] != want) border_ok = 0;
        }

    /* fb_draw_char: glyph pixels must match FONT_8X16 bit-exactly (transparent bg) */
    fb_clear();
    fb_draw_char(8, 8, 'A', 0xFFFFFF, 0, true);
    int glyph_ok = 1;
    for (int row = 0; row < 16; row++)
        for (int col = 0; col < 8; col++) {
            uint32_t want = (FONT_8X16[(uint8_t)'A'][row] & (0x80 >> col)) ? 0xFFFFFF : 0;
            if (g_fb_buf[(8 + row) * FB_W + (8 + col)] != want) glyph_ok = 0;
        }

    /* fb_draw_str: 'A' at x=0, 'B' at x=8 (8px advance) */
    fb_clear();
    fb_draw_str(0, 0, "AB", 0xFFFFFF, 0, true);
    int str_ok = 1;
    for (int row = 0; row < 16; row++)
        for (int col = 0; col < 8; col++) {
            uint32_t wa = (FONT_8X16[(uint8_t)'A'][row] & (0x80 >> col)) ? 0xFFFFFF : 0;
            uint32_t wb = (FONT_8X16[(uint8_t)'B'][row] & (0x80 >> col)) ? 0xFFFFFF : 0;
            if (g_fb_buf[row * FB_W + col] != wa) str_ok = 0;
            if (g_fb_buf[row * FB_W + 8 + col] != wb) str_ok = 0;
        }

    int pass = init_ok && put_ok && clip_ok && fill_ok && border_ok && glyph_ok && str_ok;

    kprintf("[fb] m126 ARM64 framebuffer test\n");
    kprintf("  fb_init defaults / ready:        %s\n", init_ok ? "ok" : "FAIL");
    kprintf("  fb_put_pixel / bounds clip:      %s / %s\n", put_ok ? "ok" : "FAIL", clip_ok ? "ok" : "FAIL");
    kprintf("  fb_fill_rect:                    %s\n", fill_ok ? "ok" : "FAIL");
    kprintf("  fb_draw_border:                  %s\n", border_ok ? "ok" : "FAIL");
    kprintf("  fb_draw_char (FONT_8X16 exact):  %s\n", glyph_ok ? "ok" : "FAIL");
    kprintf("  fb_draw_str (8px advance):       %s\n", str_ok ? "ok" : "FAIL");
    kprintf("[fb] %s\n", pass ? "PASS" : "FAIL");
}