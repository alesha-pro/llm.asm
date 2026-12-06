/* ============================================================================
 * tui.S — Pure AArch64 Flicker-Free Live ANSI/UTF-8 TUI Dashboard (zero libc)
 * AArch64 port of ../tui.asm (x86-64 NASM). armv8-a baseline + NEON scalar
 * float ONLY (no SVE/dotprod/i8mm) — the 03 Pi4/Cortex-A72 (v80) target.
 * Faithful port: same algorithms, same 80x24 frame layout, same buffers.
 *
 * Features (identical to the x86 original):
 *   - Raw Linux ioctl(1, TCGETS=0x5401) TTY auto-detection
 *   - Exact 80x24 buffered frame renderer (single write() syscall per frame)
 *   - 70x9 UTF-8 Braille (140x36 sub-pixel) live loss curve with red->yellow
 *     ->green gradient, auto-scaled Y axis, cyan val diamond markers
 *   - Progress bar, live metrics, 4-line live Shakespeare sample panel
 *   - Cursor hide (\033[?25l) on start & restore (\033[?25h) on exit
 *
 * AAPCS interface (matches main.S call sites; x86 SysV bank in parentheses):
 *   uint64 tui_isatty_stdout(void)                    -> x0   (rax)
 *   void   tui_init(uint64 threads)                    x0     (rdi)
 *   void   tui_record_train(u64 step0, f32 loss, f32 gnorm, f32 lr,
 *                           u64 step_ns, u64 elapsed_ns)
 *                                                      x0,s0,s1,s2,x1,x2
 *                                                              (rdi,xmm0-2,rsi,rdx)
 *   void   tui_record_val(u64 step_num, f32 val_loss)  x0, s0 (rdi, xmm0)
 *   void   tui_sample_begin(u64 step)                  x0     (rdi)
 *   void   tui_sample_push_byte(u32 ch)                w0     (edi)
 *   void   tui_sample_end(void)
 *   void   tui_render(void)
 *   void   tui_finish(void)
 *   u64    g_sample_capture                            data in .bss
 *
 * tui_render invariants (x86 r12/r13 -> callee-saved pair):
 *   x23 = write ptr into tui_out_buf   (r12)
 *   x24 = current visible column 0..80 (r13)
 *   x21 = &g_trn (rbx)   x22 = byte scratch / sample end ptr (rbp)
 *   x25/x26 = loop vars (r14/r15)      x19/x20 = line-interp steps/s
 *   x8-x11 = scratch (r8-r11)
 * All buffer-builder helpers preserve x19-x28 except the x23/x24 they own.
 *
 * FCMP flag semantics (ARM ARM + verified on silicon): unordered -> N=0 Z=0
 * C=1 V=1; equal -> Z=1 C=1; less -> N=1 C=0; greater -> C=1 Z=0. Intel SDM
 * MINSD/MAXSD "return SRC2 when unordered" is reproduced with fcmp+fcsel
 * (see .Lmm_tr); vucomiss/jae with b.cc/b.vs (see tui_record_val).
 * ============================================================================ */

/* g_trn field offsets tui.asm reads — EXACT names & values from
   trainer_constants.S (mechanical mirror of train_constants.inc). Inlined
   as local .set instead of .include so this file assembles from any cwd
   (the Makefile rule passes -I. either way; trainer_constants.S is
   assembler-local so there is no link-time duplication). */
    .set TRN_VOCAB,           0
    .set TRN_DIM,             8
    .set TRN_LAYERS,          16
    .set TRN_HEADS,           24
    .set TRN_HIDDEN,          40
    .set TRN_SEQ,             48
    .set TRN_BATCH,           56
    .set TRN_BT,              64
    .set TRN_N_PARAMS,        72
    .set TRN_STEPS,           112

    .set SYS_ioctl,           29
    .set TCGETS,              0x5401

    .set PLOT_COLS,           70
    .set PLOT_ROWS,           9
    .set PLOT_PX_W,           140         /* 70 * 2 */
    .set PLOT_PX_H,           36          /* 9 * 4 */
    .set MAX_TRAIN_HIST,      16384
    .set MAX_VAL_HIST,        1024
    .set MAX_SAMPLE_CAP,      1024

    .extern g_trn
    .extern sys_write_all

    .globl g_sample_capture
    .globl tui_isatty_stdout
    .globl tui_init
    .globl tui_record_train
    .globl tui_record_val
    .globl tui_sample_begin
    .globl tui_sample_push_byte
    .globl tui_sample_end
    .globl tui_render
    .globl tui_finish

/* ============================================================================
 * uint64 tui_isatty_stdout(void) -> x0 (1 if stdout is TTY, else 0)
 * Raw ioctl(1, TCGETS=0x5401, &termios_buf). struct termios is 48B on
 * aarch64 Linux; 64B of stack is ample (x86 used 72B).
 * ============================================================================ */
tui_isatty_stdout:
    sub     sp, sp, #64                   /* termios buffer */
    mov     x0, #1                        /* fd = stdout */
    mov     x1, #TCGETS
    mov     x2, sp
    mov     w8, #SYS_ioctl
    svc     #0
    cmp     x0, #0
    cset    w0, eq                        /* sete cl / mov eax, ecx */
    add     sp, sp, #64
    ret

/* ============================================================================
 * void tui_init(uint64 threads)
 * Clears history & sample state, hides cursor and clears screen once.
 * ============================================================================ */
tui_init:
    adrp    x9, tui_threads
    add     x9, x9, :lo12:tui_threads
    str     x0, [x9]
    adrp    x9, tui_n_train
    add     x9, x9, :lo12:tui_n_train
    str     xzr, [x9]
    adrp    x9, tui_cur_step1
    add     x9, x9, :lo12:tui_cur_step1
    str     xzr, [x9]
    adrp    x9, tui_val_cnt
    add     x9, x9, :lo12:tui_val_cnt
    str     xzr, [x9]
    adrp    x9, tui_has_val
    add     x9, x9, :lo12:tui_has_val
    str     xzr, [x9]
    adrp    x9, tui_sample_len
    add     x9, x9, :lo12:tui_sample_len
    str     xzr, [x9]
    adrp    x9, tui_sample_step
    add     x9, x9, :lo12:tui_sample_step
    str     xzr, [x9]
    adrp    x9, tui_step_ns
    add     x9, x9, :lo12:tui_step_ns
    str     xzr, [x9]
    adrp    x9, tui_elapsed_ns
    add     x9, x9, :lo12:tui_elapsed_ns
    str     xzr, [x9]
    adrp    x9, g_sample_capture
    add     x9, x9, :lo12:g_sample_capture
    str     xzr, [x9]

    adrp    x9, tui_best_val
    add     x9, x9, :lo12:tui_best_val
    movz    w8, #0xC000                   /* 999.0f = 0x4479C000 */
    movk    w8, #0x4479, lsl #16
    str     w8, [x9]
    adrp    x9, tui_last_loss
    add     x9, x9, :lo12:tui_last_loss
    str     wzr, [x9]
    adrp    x9, tui_last_val
    add     x9, x9, :lo12:tui_last_val
    str     wzr, [x9]
    adrp    x9, tui_last_gnorm
    add     x9, x9, :lo12:tui_last_gnorm
    str     wzr, [x9]
    adrp    x9, tui_last_lr
    add     x9, x9, :lo12:tui_last_lr
    str     wzr, [x9]

    /* "\033[?25l\033[2J\033[H" — hide cursor, clear screen once, home */
    mov     x0, #1
    adrp    x1, ansi_enter
    add     x1, x1, :lo12:ansi_enter
    mov     x2, #ansi_enter_len
    b       sys_write_all                 /* tail call */

/* ============================================================================
 * void tui_record_train(uint64 step0, float loss, float gnorm, float lr,
 *                       uint64 step_ns, uint64 elapsed_ns)
 * x0=step0, s0=loss, s1=gnorm, s2=lr, x1=step_ns, x2=elapsed_ns
 * ============================================================================ */
tui_record_train:
    adrp    x9, tui_last_loss
    add     x9, x9, :lo12:tui_last_loss
    str     s0, [x9]
    adrp    x9, tui_last_gnorm
    add     x9, x9, :lo12:tui_last_gnorm
    str     s1, [x9]
    adrp    x9, tui_last_lr
    add     x9, x9, :lo12:tui_last_lr
    str     s2, [x9]
    adrp    x9, tui_step_ns
    add     x9, x9, :lo12:tui_step_ns
    str     x1, [x9]
    adrp    x9, tui_elapsed_ns
    add     x9, x9, :lo12:tui_elapsed_ns
    str     x2, [x9]
    add     x3, x0, #1
    adrp    x9, tui_cur_step1
    add     x9, x9, :lo12:tui_cur_step1
    str     x3, [x9]
    cmp     x0, #MAX_TRAIN_HIST
    b.cs    .Lrt_ret
    adrp    x4, tui_train_hist
    add     x4, x4, :lo12:tui_train_hist
    str     s0, [x4, x0, lsl #2]
    adrp    x5, tui_n_train
    add     x5, x5, :lo12:tui_n_train
    ldr     x5, [x5]
    cmp     x3, x5
    b.ls    .Lrt_ret
    str     x3, [x9]
.Lrt_ret:
    ret

/* ============================================================================
 * void tui_record_val(uint64 step_num, float val_loss)
 * x0=step_num, s0=val_loss
 * ============================================================================ */
tui_record_val:
    adrp    x9, tui_last_val
    add     x9, x9, :lo12:tui_last_val
    str     s0, [x9]
    adrp    x9, tui_has_val
    add     x9, x9, :lo12:tui_has_val
    mov     w8, #1
    str     x8, [x9]
    adrp    x9, tui_best_val
    add     x9, x9, :lo12:tui_best_val
    ldr     s1, [x9]
    /* x86: vucomiss xmm0, xmm1; jae .append — append iff val >= best, ordered.
       AArch64 fcmp: C=0 <=> less; C=1&V=0 <=> >= (incl. equal); C=1&V=1 <=>
       unordered. x86 jae is not taken on unordered, so unordered also takes
       the update path (best = NaN), exactly like the original. */
    fcmp    s0, s1
    b.cc    .Lrv_upd                      /* val < best -> update */
    b.vs    .Lrv_upd                      /* unordered  -> update */
    b       .Lrv_append                   /* val >= best (ordered) -> keep */
.Lrv_upd:
    str     s0, [x9]
.Lrv_append:
    adrp    x9, tui_val_cnt
    add     x9, x9, :lo12:tui_val_cnt
    ldr     x2, [x9]
    cmp     x2, #MAX_VAL_HIST
    b.cs    .Lrv_ret
    adrp    x4, tui_val_step
    add     x4, x4, :lo12:tui_val_step
    str     x0, [x4, x2, lsl #3]
    adrp    x4, tui_val_hist
    add     x4, x4, :lo12:tui_val_hist
    str     s0, [x4, x2, lsl #2]
    add     x2, x2, #1
    str     x2, [x9]
.Lrv_ret:
    ret

/* ============================================================================
 * Sample capture hooks called around gpt_sample in TUI mode
 * ============================================================================ */
tui_sample_begin:
    adrp    x9, tui_sample_step
    add     x9, x9, :lo12:tui_sample_step
    str     x0, [x9]
    adrp    x9, tui_sample_len
    add     x9, x9, :lo12:tui_sample_len
    str     xzr, [x9]
    adrp    x9, g_sample_capture
    add     x9, x9, :lo12:g_sample_capture
    mov     w8, #1
    str     x8, [x9]
    ret

/* void tui_sample_push_byte(uint32 ch) */
tui_sample_push_byte:
    adrp    x9, tui_sample_len
    add     x9, x9, :lo12:tui_sample_len
    ldr     x2, [x9]
    cmp     x2, #MAX_SAMPLE_CAP - 1
    b.cs    .Lspb_ret
    adrp    x4, tui_sample_buf
    add     x4, x4, :lo12:tui_sample_buf
    strb    w0, [x4, x2]
    add     x2, x2, #1
    str     x2, [x9]
.Lspb_ret:
    ret

tui_sample_end:
    adrp    x9, g_sample_capture
    add     x9, x9, :lo12:g_sample_capture
    str     xzr, [x9]
    adrp    x9, tui_sample_len
    add     x9, x9, :lo12:tui_sample_len
    ldr     x2, [x9]
    adrp    x4, tui_sample_buf
    add     x4, x4, :lo12:tui_sample_buf
    strb    wzr, [x4, x2]                 /* NUL-terminate */
    ret

/* ============================================================================
 * void tui_finish(void)
 * Renders final frame, moves cursor to row 25 col 1 & shows cursor cleanly.
 * ============================================================================ */
tui_finish:
    stp     x29, x30, [sp, #-16]!         /* bl tui_render clobbers x30 */
    bl      tui_render
    ldp     x29, x30, [sp], #16
    mov     x0, #1
    adrp    x1, ansi_leave
    add     x1, x1, :lo12:ansi_leave
    mov     x2, #ansi_leave_len
    b       sys_write_all                 /* tail call */

/* ============================================================================
 * BUFFER BUILDER HELPERS
 * Convention inside tui_render:
 *   x23 = current write ptr in tui_out_buf
 *   x24 = current visible column on row (0..80)
 * All helpers preserve x19-x28 except the x23/x24 they own.
 * ============================================================================ */

/* tb_ansi(x1 = cstr): copy raw bytes, do NOT change x24.
   Clobbers x1, w8, flags only. */
tb_ansi:
.Lba_lp:
    ldrb    w8, [x1]
    cbz     w8, .Lba_done
    strb    w8, [x23]
    add     x23, x23, #1
    add     x1, x1, #1
    b       .Lba_lp
.Lba_done:
    ret

/* tb_ascii(x1 = cstr): copy pure ASCII bytes, increment x24 per byte.
   Clobbers x1, w8, flags only. */
tb_ascii:
.Ltc_lp:
    ldrb    w8, [x1]
    cbz     w8, .Ltc_done
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    add     x1, x1, #1
    b       .Ltc_lp
.Ltc_done:
    ret

/* tb_utf8(x1 = cstr, x2 = visible_width): tail-call tb_ansi after bumping
   the column counter. */
tb_utf8:
    add     x24, x24, x2
    b       tb_ansi

/* tb_repeat_utf8(x1 = single-col utf8 cstr, x3 = count).
   Clobbers x1, x3, x4, w8, flags; preserves x19-x28 except x23/x24. */
tb_repeat_utf8:
    stp     x29, x30, [sp, #-16]!         /* bl tb_ansi clobbers x30 */
    mov     x4, x1
.Ltr_lp:
    cbz     x3, .Ltr_done
    mov     x1, x4
    bl      tb_ansi
    add     x24, x24, #1
    subs    x3, x3, #1
    b.ne    .Ltr_lp
.Ltr_done:
    ldp     x29, x30, [sp], #16
    ret

/* tb_u64(x0 = val): decimal-convert and emit, bumping x23/x24.
   Clobbers x0-x3, x8-x10, flags. */
tb_u64:
    sub     sp, sp, #32
    add     x8, sp, #31                   /* write cursor (backwards) */
    mov     x9, x8
    mov     x10, #10
    cbz     x0, .Lu_zero
.Lu_lp:
    udiv    x2, x0, x10
    msub    x3, x2, x10, x0               /* remainder */
    add     x3, x3, #'0'
    sub     x8, x8, #1
    strb    w3, [x8]
    mov     x0, x2
    cbnz    x0, .Lu_lp
    b       .Lu_emit
.Lu_zero:
    sub     x8, x8, #1
    mov     w3, #'0'
    strb    w3, [x8]
.Lu_emit:
    cmp     x8, x9
    b.cs    .Lu_done
    ldrb    w3, [x8]
    strb    w3, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    add     x8, x8, #1
    b       .Lu_emit
.Lu_done:
    add     sp, sp, #32
    ret

/* tb_f64_ndp(d0 = val, w0 = digits in 1..6): fixed-point print with rounding.
   Frame 48B: [sp,#32]=frac, [sp,#40]=digits, [sp,#0..5]=digit scratch.
   Clobbers x0-x3, x8-x11, d0-d3, flags. */
tb_f64_ndp:
    stp     x29, x30, [sp, #-48]!
    str     w0, [sp, #40]                 /* digits */
    /* scale = 10^digits */
    mov     x1, #1
    ldr     w2, [sp, #40]
    mov     x3, #10
.Ltf_pow:
    mul     x1, x1, x3
    subs    w2, w2, #1
    b.ne    .Ltf_pow
    scvtf   d1, x1
    fmul    d0, d0, d1
    adrp    x9, td_half
    add     x9, x9, :lo12:td_half
    ldr     d2, [x9]
    fadd    d0, d0, d2
    fcvtzs  x3, d0                        /* vcvttsd2si: trunc toward zero */
    cmp     x3, #0
    b.ge    .Ltf_pos
    mov     x3, #0                        /* clamp negative int part to 0 */
.Ltf_pos:
    udiv    x4, x3, x1                    /* rax = int part */
    msub    x5, x4, x1, x3                /* rdx = frac */
    str     x5, [sp, #32]
    mov     x0, x4
    bl      tb_u64                        /* prints int part via x23/x24 */

    mov     w8, #'.'
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1

    ldr     x5, [sp, #32]                 /* frac */
    ldr     w2, [sp, #40]                 /* digits */
    mov     x3, x2
    mov     x6, #10
.Ltf_dig:
    udiv    x7, x5, x6
    msub    x5, x7, x6, x5
    add     x7, x7, #'0'
    sub     x8, x3, #1
    strb    w7, [sp, x8]
    subs    w3, w3, #1
    b.ne    .Ltf_dig

    mov     w3, wzr
.Ltf_out:
    cmp     w3, w2
    b.cs    .Ltf_done
    ldrb    w7, [sp, x3]
    strb    w7, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    add     w3, w3, #1
    b       .Ltf_out
.Ltf_done:
    ldp     x29, x30, [sp], #48
    ret

/* tb_row_start: reset x24=0, emit cyan "│ " (x24 -> 2). Tail-calls tb_utf8. */
tb_row_start:
    mov     x24, xzr
    adrp    x1, ansi_lborder
    add     x1, x1, :lo12:ansi_lborder
    mov     x2, #2
    b       tb_utf8

/* tb_row_end: pad spaces up to col 79, emit cyan "│\n" (x24 -> 80). */
tb_row_end:
    stp     x29, x30, [sp, #-16]!         /* bl tb_ansi clobbers x30 */
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
.Lre_pad:
    cmp     x24, #79
    b.cs    .Lre_rborder
    mov     w8, #' '
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    b       .Lre_pad
.Lre_rborder:
    adrp    x1, ansi_rborder_nl
    add     x1, x1, :lo12:ansi_rborder_nl
    bl      tb_ansi
    add     x24, x24, #1
    ldp     x29, x30, [sp], #16
    ret

/* tb_hline(x1 = left_glyph, x2 = right_glyph, w3 = add_nl).
   Frame 32B: [sp,#16]=left, [sp,#24]=right, [sp,#28]=add_nl. */
tb_hline:
    stp     x29, x30, [sp, #-48]!         /* 48B frame — add_nl gets its own slot:
                                             [sp,#28] overlapped right_glyph's high
                                             half at [sp,#24] and clobbered it */
    str     x1, [sp, #16]
    str     x2, [sp, #24]
    str     w3, [sp, #32]
    mov     x24, xzr
    adrp    x1, ansi_cyan
    add     x1, x1, :lo12:ansi_cyan
    bl      tb_ansi
    ldr     x1, [sp, #16]
    bl      tb_ansi                       /* left glyph */
    add     x24, x24, #1
    adrp    x1, u_horiz
    add     x1, x1, :lo12:u_horiz
    mov     x3, #78
    bl      tb_repeat_utf8
    ldr     x1, [sp, #24]
    bl      tb_ansi                       /* right glyph */
    add     x24, x24, #1
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    ldr     w3, [sp, #32]
    cbz     w3, .Lhl_done
    mov     w8, #10
    strb    w8, [x23]
    add     x23, x23, #1
.Lhl_done:
    ldp     x29, x30, [sp], #48
    ret

/* ============================================================================
 * BRAILLE PIXEL PLOTTER: set_braille_px(w0 = px in 0..139, w1 = py in 0..35)
 * Clamps safely to [0..139] x [0..35]. Clobbers x0-x7 + flags ONLY, so it
 * preserves x8-x11 (dx/dy/|dy| in .line_lp), x19-x28 (steps/s/px/cur_py)
 * and all FP registers — no push/pop needed around the call, unlike x86.
 * ============================================================================ */
set_braille_px:
    cmp     w0, #0
    b.ge    .Lsb_px_lo
    mov     w0, #0
.Lsb_px_lo:
    cmp     w0, #PLOT_PX_W - 1
    b.le    .Lsb_px_hi
    mov     w0, #PLOT_PX_W - 1
.Lsb_px_hi:
    cmp     w1, #0
    b.ge    .Lsb_py_lo
    mov     w1, #0
.Lsb_py_lo:
    cmp     w1, #PLOT_PX_H - 1
    b.le    .Lsb_py_hi
    mov     w1, #PLOT_PX_H - 1
.Lsb_py_hi:
    lsr     w2, w0, #1                    /* cx = px / 2 */
    and     w3, w0, #1
    lsl     w3, w3, #2                    /* dx * 4 */
    lsr     w4, w1, #2                    /* cy = py / 4 */
    and     w5, w1, #3                    /* dy = py & 3 */
    add     w3, w3, w5                    /* dx*4 + dy */
    mov     w6, #PLOT_COLS
    madd    x4, x4, x6, x2                /* cy * 70 + cx */
    adrp    x5, braille_bits
    add     x5, x5, :lo12:braille_bits
    ldrb    w3, [x5, x3]                  /* mask = braille_bits[idx] */
    adrp    x6, tui_braille
    add     x6, x6, :lo12:tui_braille
    ldrb    w7, [x6, x4]
    orr     w7, w7, w3
    strb    w7, [x6, x4]
    ret

/* ============================================================================
 * void tui_render(void)
 * Builds complete 80x24 ANSI/UTF-8 frame into tui_out_buf, one write()!
 * Frame 176B (16-aligned): x29/x30 @0/8, x19/x20 @16/24, x21/x22 @32/40,
 * x23/x24 @48/56, x25/x26 @64/72; locals:
 *   [sp,#80]=y_min  [sp,#88]=y_max  [sp,#96]=y_span  [sp,#104]=cy/line
 *   [sp,#112]=cx    [sp,#120]=has_prev  [sp,#128]=prev_px  [sp,#136]=prev_py
 *   [sp,#144]=cur_px  [sp,#152]=cur_py  [sp,#160]=sample scan ptr
 * ============================================================================ */
tui_render:
    stp     x29, x30, [sp, #-176]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]

    adrp    x21, g_trn
    add     x21, x21, :lo12:g_trn

    /* ------------------------------------------------------------------------
     * PHASE 1: Rasterize train_loss curve & val_loss markers onto 70x9 canvas
     * ------------------------------------------------------------------------ */
    /* Zero tui_braille (630B), tui_val_mark (630B), bin_sum (140*8B),
       bin_cnt (140*4B) */
    adrp    x0, tui_braille
    add     x0, x0, :lo12:tui_braille
    mov     w2, #PLOT_COLS * PLOT_ROWS
.Lzb:
    subs    w2, w2, #1
    strb    wzr, [x0, x2]
    b.ne    .Lzb

    adrp    x0, tui_val_mark
    add     x0, x0, :lo12:tui_val_mark
    mov     w2, #PLOT_COLS * PLOT_ROWS
.Lzv:
    subs    w2, w2, #1
    strb    wzr, [x0, x2]
    b.ne    .Lzv

    adrp    x0, tui_bin_sum
    add     x0, x0, :lo12:tui_bin_sum
    mov     w2, #PLOT_PX_W
.Lzbs:
    subs    w2, w2, #1
    str     xzr, [x0, x2, lsl #3]
    b.ne    .Lzbs

    adrp    x0, tui_bin_cnt
    add     x0, x0, :lo12:tui_bin_cnt
    mov     w2, #PLOT_PX_W
.Lzbc:
    subs    w2, w2, #1
    str     wzr, [x0, x2, lsl #2]
    b.ne    .Lzbc

    /* Find [lo, hi] across all train_hist and val_hist.
       x86 MINSD/MAXSD return SRC2 (the sample) when unordered — reproduced
       with fcmp+fcsel: vminsd(lo,v) = C=1 ? v : lo ; vmaxsd(hi,v) =
       (hi>v ordered) ? hi : v (V flag catches unordered). */
    adrp    x9, td_big
    add     x9, x9, :lo12:td_big
    ldr     d6, [x9]                      /* lo = +1e9 */
    adrp    x9, td_neg_big
    add     x9, x9, :lo12:td_neg_big
    ldr     d7, [x9]                      /* hi = -1e9 */
    mov     w8, wzr                       /* any_pt = 0 */

    adrp    x9, tui_n_train
    add     x9, x9, :lo12:tui_n_train
    ldr     x10, [x9]
    adrp    x0, tui_train_hist
    add     x0, x0, :lo12:tui_train_hist
    mov     x2, xzr
.Lmm_tr:
    cmp     x2, x10
    b.cs    .Lmm_va_init
    ldr     s3, [x0, x2, lsl #2]
    fcvt    d0, s3                        /* vcvtss2sd */
    fcmp    d6, d0
    fcsel   d6, d0, d6, cs                /* lo = vminsd(lo, v) */
    fcmp    d7, d0
    fcsel   d7, d7, d0, hi
    fcsel   d7, d0, d7, vs                /* hi = vmaxsd(hi, v) */
    mov     w8, #1
    add     x2, x2, #1
    b       .Lmm_tr

.Lmm_va_init:
    adrp    x9, tui_val_cnt
    add     x9, x9, :lo12:tui_val_cnt
    ldr     x10, [x9]
    adrp    x0, tui_val_hist
    add     x0, x0, :lo12:tui_val_hist
    mov     x2, xzr
.Lmm_va:
    cmp     x2, x10
    b.cs    .Lmm_done
    ldr     s3, [x0, x2, lsl #2]
    fcvt    d0, s3
    fcmp    d6, d0
    fcsel   d6, d0, d6, cs
    fcmp    d7, d0
    fcsel   d7, d7, d0, hi
    fcsel   d7, d0, d7, vs
    mov     w8, #1
    add     x2, x2, #1
    b       .Lmm_va

.Lmm_done:
    cbnz    w8, .Lmm_margin
    fmov    d6, xzr                       /* default 0.0 .. 5.0 */
    adrp    x9, td_five
    add     x9, x9, :lo12:td_five
    ldr     d7, [x9]
    b       .Lmm_store
.Lmm_margin:
    adrp    x9, td_margin
    add     x9, x9, :lo12:td_margin
    ldr     d2, [x9]
    fsub    d6, d6, d2                    /* lo -= 0.15 */
    fmov    d0, xzr
    fcmp    d6, d0
    fcsel   d6, d6, d0, hi
    fcsel   d6, d0, d6, vs                /* clamp lo >= 0.0 */
    fadd    d7, d7, d2                    /* hi += 0.15 */
    fsub    d0, d7, d6                    /* span */
    adrp    x9, td_min_span
    add     x9, x9, :lo12:td_min_span
    ldr     d2, [x9]
    fcmp    d0, d2
    b.cc    .Lmm_adj                      /* x86 vucomisd/jae: unordered -> */
    b.vs    .Lmm_adj                      /* adjust too (CF=1 -> not taken) */
    b       .Lmm_store
.Lmm_adj:
    fadd    d7, d6, d2                    /* hi = lo + min_span */
.Lmm_store:
    str     d6, [sp, #80]                 /* y_min */
    str     d7, [sp, #88]                 /* y_max */
    fsub    d0, d7, d6
    str     d0, [sp, #96]                 /* y_span */

    /* Bin train_hist[0..n_train-1] into 140 horizontal sub-pixels */
    ldr     x5, [x21, #TRN_STEPS]         /* denom = max(1, total_steps-1) */
    cmp     x5, #1
    b.ls    .Ldenom_1
    sub     x5, x5, #1
    b       .Lbin_start
.Ldenom_1:
    mov     x5, #1
.Lbin_start:
    adrp    x9, tui_n_train
    add     x9, x9, :lo12:tui_n_train
    ldr     x11, [x9]                     /* r15 = n_train */
    adrp    x6, tui_train_hist
    add     x6, x6, :lo12:tui_train_hist  /* r8 */
    adrp    x7, tui_bin_sum
    add     x7, x7, :lo12:tui_bin_sum     /* r9 */
    adrp    x8, tui_bin_cnt
    add     x8, x8, :lo12:tui_bin_cnt     /* r10 */
    mov     x9, xzr                       /* k = 0 */
.Lbin_lp:
    cmp     x9, x11
    b.cs    .Lplot_bins
    mov     x3, #PLOT_PX_W - 1
    mul     x2, x9, x3                    /* k * 139 */
    udiv    x2, x2, x5                    /* px */
    cmp     x2, #PLOT_PX_W - 1
    b.ls    .Lpx_ok
    mov     x2, #PLOT_PX_W - 1
.Lpx_ok:
    ldr     s3, [x6, x9, lsl #2]
    fcvt    d0, s3
    ldr     d1, [x7, x2, lsl #3]
    fadd    d0, d0, d1
    str     d0, [x7, x2, lsl #3]
    ldr     w4, [x8, x2, lsl #2]
    add     w4, w4, #1
    str     w4, [x8, x2, lsl #2]
    add     x9, x9, #1
    b       .Lbin_lp

.Lplot_bins:
    str     xzr, [sp, #120]               /* has_prev = 0 */
    mov     x25, xzr                      /* px = 0 */
.Lpb_lp:
    cmp     x25, #PLOT_PX_W
    b.cs    .Lplot_vals
    adrp    x8, tui_bin_cnt
    add     x8, x8, :lo12:tui_bin_cnt
    ldr     w4, [x8, x25, lsl #2]
    cbz     w4, .Lpb_next

    /* avg = bin_sum[px] / bin_cnt[px] */
    adrp    x7, tui_bin_sum
    add     x7, x7, :lo12:tui_bin_sum
    ldr     d0, [x7, x25, lsl #3]
    scvtf   d1, x4
    fdiv    d0, d0, d1
    /* py = round((y_max - avg) / y_span * 35.0) */
    ldr     d1, [sp, #88]
    fsub    d1, d1, d0
    ldr     d2, [sp, #96]
    fdiv    d1, d1, d2
    adrp    x5, td_35
    add     x5, x5, :lo12:td_35
    ldr     d3, [x5]
    fmul    d1, d1, d3
    adrp    x5, td_half
    add     x5, x5, :lo12:td_half
    ldr     d2, [x5]
    fadd    d1, d1, d2
    fcvtzs  x26, d1                       /* cur_py */
    cmp     x26, #0
    b.ge    .Lpy_c1
    mov     x26, xzr
.Lpy_c1:
    cmp     x26, #PLOT_PX_H - 1
    b.le    .Lpy_c2
    mov     x26, #PLOT_PX_H - 1
.Lpy_c2:
    str     x25, [sp, #144]               /* cur_px */
    str     x26, [sp, #152]               /* cur_py */

    /* Plot current pixel (set_braille_px preserves x8-x11, x19-x28) */
    mov     x0, x25
    mov     x1, x26
    bl      set_braille_px

    /* Connect from (prev_px, prev_py) to (cur_px, cur_py) with linear interp */
    ldr     x4, [sp, #120]
    cbz     x4, .Lpb_save_prev

    ldr     x8, [sp, #144]                /* r8 = cur_px */
    ldr     x9, [sp, #128]
    sub     x8, x8, x9                    /* dx >= 1 */
    ldr     x9, [sp, #152]                /* r9 = cur_py */
    ldr     x10, [sp, #136]
    sub     x9, x9, x10                   /* dy (signed) */
    mov     x11, x9
    cmp     x11, #0
    b.ge    .Labs_ok
    neg     x11, x11                      /* |dy| */
.Labs_ok:
    mov     x19, x8                       /* r11 = steps = max(dx, |dy|) */
    cmp     x11, x19
    b.le    .Lst_ok
    mov     x19, x11
.Lst_ok:
    cmp     x19, #1
    b.le    .Lpb_save_prev

    mov     x20, #1                       /* s = 1 .. steps-1 (x20 = rcx) */
.Lline_lp:
    cmp     x20, x19
    b.cs    .Lpb_save_prev
    /* ix = prev_px + (dx * s) / steps  (signed: dy may be negative) */
    mul     x2, x8, x20
    sdiv    x2, x2, x19
    ldr     x3, [sp, #128]
    add     x2, x2, x3
    /* iy = prev_py + (dy * s) / steps */
    mul     x4, x9, x20
    sdiv    x4, x4, x19
    ldr     x5, [sp, #136]
    add     x4, x4, x5
    mov     x0, x2
    mov     x1, x4
    bl      set_braille_px                /* keeps x8/x9/x19/x20/x25/x26 */
    add     x20, x20, #1
    b       .Lline_lp

.Lpb_save_prev:
    ldr     x2, [sp, #144]
    str     x2, [sp, #128]                /* prev_px = cur_px */
    ldr     x2, [sp, #152]
    str     x2, [sp, #136]                /* prev_py = cur_py */
    mov     x2, #1
    str     x2, [sp, #120]                /* has_prev = 1 */

.Lpb_next:
    add     x25, x25, #1
    b       .Lpb_lp

    /* Plot val_loss diamond markers onto 70x9 cell grid */
.Lplot_vals:
    ldr     x10, [x21, #TRN_STEPS]
    cmp     x10, #1
    b.cs    .Lvd_ok
    mov     x10, #1
.Lvd_ok:
    adrp    x11, tui_val_cnt
    add     x11, x11, :lo12:tui_val_cnt
    ldr     x11, [x11]                    /* r15 = val_cnt */
    adrp    x6, tui_val_step
    add     x6, x6, :lo12:tui_val_step    /* r8 */
    adrp    x7, tui_val_hist
    add     x7, x7, :lo12:tui_val_hist    /* r9 */
    adrp    x8, tui_val_mark
    add     x8, x8, :lo12:tui_val_mark    /* r10 */
    mov     x9, xzr
.Lpv_lp:
    cmp     x9, x11
    b.cs    .Lrender_start
    ldr     x2, [x6, x9, lsl #3]          /* v_step */
    mov     x3, #PLOT_COLS - 1
    mul     x2, x2, x3                    /* * 69 */
    udiv    x2, x2, x10                   /* cx */
    cmp     x2, #PLOT_COLS - 1
    b.ls    .Lvcx_ok
    mov     x2, #PLOT_COLS - 1
.Lvcx_ok:
    mov     x4, x2                        /* r11 = cx */
    ldr     s3, [x7, x9, lsl #2]          /* v_loss */
    fcvt    d0, s3
    ldr     d1, [sp, #88]
    fsub    d1, d1, d0
    ldr     d2, [sp, #96]
    fdiv    d1, d1, d2
    adrp    x5, td_8
    add     x5, x5, :lo12:td_8
    ldr     d3, [x5]
    fmul    d1, d1, d3
    adrp    x5, td_half
    add     x5, x5, :lo12:td_half
    ldr     d2, [x5]
    fadd    d1, d1, d2
    fcvtzs  x2, d1                        /* cy in 0..8 */
    cmp     x2, #0
    b.ge    .Lvcy_1
    mov     x2, xzr
.Lvcy_1:
    cmp     x2, #PLOT_ROWS - 1
    b.le    .Lvcy_2
    mov     x2, #PLOT_ROWS - 1
.Lvcy_2:
    mov     w3, #PLOT_COLS
    madd    x2, x2, x3, x4                /* cy*70 + cx */
    mov     w5, #1
    strb    w5, [x8, x2]
    add     x9, x9, #1
    b       .Lpv_lp

    /* ------------------------------------------------------------------------
     * PHASE 2: Render exact 80x24 ANSI/UTF-8 frame into tui_out_buf
     * ------------------------------------------------------------------------ */
.Lrender_start:
    adrp    x23, tui_out_buf
    add     x23, x23, :lo12:tui_out_buf

    /* Cursor home (zero flicker!) */
    adrp    x1, ansi_home
    add     x1, x1, :lo12:ansi_home
    bl      tb_ansi

    /* === ROW 1: Top border === */
    adrp    x1, u_tl
    add     x1, x1, :lo12:u_tl
    adrp    x2, u_tr
    add     x2, x2, :lo12:u_tr
    mov     w3, #1
    bl      tb_hline

    /* === ROW 2: Title === */
    bl      tb_row_start
    adrp    x1, s_title_1
    add     x1, x1, :lo12:s_title_1
    mov     x2, #13                       /* "asm-gpt-train" */
    bl      tb_utf8
    adrp    x1, s_title_2
    add     x1, x1, :lo12:s_title_2
    mov     x2, #29                       /* " │ 100% Pure AArch64 Assembly" */
    bl      tb_utf8
    adrp    x1, ansi_dim
    add     x1, x1, :lo12:ansi_dim
    bl      tb_ansi
    adrp    x1, s_title_3_txt
    add     x1, x1, :lo12:s_title_3_txt
    bl      tb_ascii
    bl      tb_row_end

    /* === ROW 3: Architecture Config === */
    bl      tb_row_start
    adrp    x1, s_cfg_l
    add     x1, x1, :lo12:s_cfg_l
    bl      tb_ascii
    ldr     x0, [x21, #TRN_LAYERS]
    bl      tb_u64
    adrp    x1, s_cfg_d
    add     x1, x1, :lo12:s_cfg_d
    bl      tb_ascii
    ldr     x0, [x21, #TRN_DIM]
    bl      tb_u64
    adrp    x1, s_cfg_h
    add     x1, x1, :lo12:s_cfg_h
    bl      tb_ascii
    ldr     x0, [x21, #TRN_HEADS]
    bl      tb_u64
    adrp    x1, s_cfg_ff
    add     x1, x1, :lo12:s_cfg_ff
    bl      tb_ascii
    ldr     x0, [x21, #TRN_HIDDEN]
    bl      tb_u64
    adrp    x1, s_cfg_v
    add     x1, x1, :lo12:s_cfg_v
    bl      tb_ascii
    ldr     x0, [x21, #TRN_VOCAB]
    bl      tb_u64
    adrp    x1, s_sep
    add     x1, x1, :lo12:s_sep
    mov     x2, #3
    bl      tb_utf8
    adrp    x1, s_cfg_p
    add     x1, x1, :lo12:s_cfg_p
    bl      tb_ascii
    ldr     x0, [x21, #TRN_N_PARAMS]
    bl      tb_u64
    adrp    x1, s_sep
    add     x1, x1, :lo12:s_sep
    mov     x2, #3
    bl      tb_utf8
    adrp    x1, s_cfg_b
    add     x1, x1, :lo12:s_cfg_b
    bl      tb_ascii
    ldr     x0, [x21, #TRN_BATCH]
    bl      tb_u64
    adrp    x1, s_cfg_t
    add     x1, x1, :lo12:s_cfg_t
    bl      tb_ascii
    ldr     x0, [x21, #TRN_SEQ]
    bl      tb_u64
    adrp    x1, s_sep
    add     x1, x1, :lo12:s_sep
    mov     x2, #3
    bl      tb_utf8
    adrp    x1, s_cfg_thr
    add     x1, x1, :lo12:s_cfg_thr
    bl      tb_ascii
    adrp    x9, tui_threads
    add     x9, x9, :lo12:tui_threads
    ldr     x0, [x9]
    bl      tb_u64
    bl      tb_row_end

    /* === ROW 4: Divider === */
    adrp    x1, u_ml
    add     x1, x1, :lo12:u_ml
    adrp    x2, u_mr
    add     x2, x2, :lo12:u_mr
    mov     w3, #1
    bl      tb_hline

    /* === ROW 5: Chart Header & Legend === */
    bl      tb_row_start
    adrp    x1, ansi_bold_w
    add     x1, x1, :lo12:ansi_bold_w
    bl      tb_ansi
    adrp    x1, s_chart_hdr
    add     x1, x1, :lo12:s_chart_hdr
    bl      tb_ascii
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    ldr     x0, [x21, #TRN_STEPS]
    bl      tb_u64
    adrp    x1, s_chart_hdr2
    add     x1, x1, :lo12:s_chart_hdr2
    bl      tb_ascii

    /* Legend: red/yellow/green braille + " train   " + cyan diamond + " val" */
    adrp    x1, ansi_red
    add     x1, x1, :lo12:ansi_red
    bl      tb_ansi
    adrp    x1, u_braille_full
    add     x1, x1, :lo12:u_braille_full
    mov     x2, #1
    bl      tb_utf8
    adrp    x1, ansi_yel
    add     x1, x1, :lo12:ansi_yel
    bl      tb_ansi
    adrp    x1, u_braille_full
    add     x1, x1, :lo12:u_braille_full
    mov     x2, #1
    bl      tb_utf8
    adrp    x1, ansi_grn
    add     x1, x1, :lo12:ansi_grn
    bl      tb_ansi
    adrp    x1, u_braille_full
    add     x1, x1, :lo12:u_braille_full
    mov     x2, #1
    bl      tb_utf8
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    adrp    x1, s_leg_tr
    add     x1, x1, :lo12:s_leg_tr
    bl      tb_ascii
    adrp    x1, ansi_bcyan
    add     x1, x1, :lo12:ansi_bcyan
    bl      tb_ansi
    adrp    x1, u_diamond
    add     x1, x1, :lo12:u_diamond
    mov     x2, #1
    bl      tb_utf8
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    adrp    x1, s_leg_va
    add     x1, x1, :lo12:s_leg_va
    bl      tb_ascii

    adrp    x9, tui_has_val
    add     x9, x9, :lo12:tui_has_val
    ldr     x9, [x9]
    cbz     x9, .Lr5_end
    adrp    x1, s_leg_best
    add     x1, x1, :lo12:s_leg_best
    bl      tb_ascii
    adrp    x9, tui_best_val
    add     x9, x9, :lo12:tui_best_val
    ldr     s0, [x9]
    fcvt    d0, s0
    mov     w0, #4
    bl      tb_f64_ndp
.Lr5_end:
    bl      tb_row_end

    /* === ROWS 6..14: 9 Braille Chart Rows (cy = 0..8) === */
    str     xzr, [sp, #104]
.Lcy_lp:
    ldr     x25, [sp, #104]               /* r14 = cy */
    cmp     x25, #PLOT_ROWS
    b.cs    .Lrow15

    bl      tb_row_start                  /* x24 = 2 */

    /* Even rows (0,2,4,6,8): Y-axis tick label "X.XX ┤" (x24 -> 8)
       Odd rows (1,3,5,7): "     │" (x24 -> 8) */
    tst     x25, #1
    b.ne    .Ly_odd
    /* y_val = y_max - cy * y_span / 8.0 */
    scvtf   d0, x25
    ldr     d1, [sp, #96]
    fmul    d0, d0, d1
    adrp    x9, td_8
    add     x9, x9, :lo12:td_8
    ldr     d1, [x9]
    fdiv    d0, d0, d1
    ldr     d1, [sp, #88]
    fsub    d0, d1, d0
    adrp    x1, ansi_dim
    add     x1, x1, :lo12:ansi_dim
    bl      tb_ansi
    mov     w0, #2
    bl      tb_f64_ndp
.Ly_pad_e:
    cmp     x24, #7
    b.cs    .Ly_tick_e
    mov     w8, #' '
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    b       .Ly_pad_e
.Ly_tick_e:
    adrp    x1, u_rtick
    add     x1, x1, :lo12:u_rtick
    mov     x2, #1
    bl      tb_utf8
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    b       .Lplot_row_cells

.Ly_odd:
    adrp    x1, ansi_dim
    add     x1, x1, :lo12:ansi_dim
    bl      tb_ansi
.Ly_pad_o:
    cmp     x24, #7
    b.cs    .Ly_tick_o
    mov     w8, #' '
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    b       .Ly_pad_o
.Ly_tick_o:
    adrp    x1, u_vbar
    add     x1, x1, :lo12:u_vbar
    mov     x2, #1
    bl      tb_utf8
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi

.Lplot_row_cells:
    /* Emit 70 plot cells for row x25 (x24: 8 -> 78) */
    str     xzr, [sp, #112]
.Lcx_lp:
    ldr     x26, [sp, #112]               /* r15 = cx */
    cmp     x26, #PLOT_COLS
    b.cs    .Lcy_end

    mov     w3, #PLOT_COLS
    madd    x2, x25, x3, x26              /* idx = cy*70 + cx */

    adrp    x4, tui_val_mark
    add     x4, x4, :lo12:tui_val_mark
    ldrb    w5, [x4, x2]
    cbnz    w5, .Lval_marker

    adrp    x4, tui_braille
    add     x4, x4, :lo12:tui_braille
    ldrb    w22, [x4, x2]                 /* rbp = braille byte */
    cbz     w22, .Lempty_cell

    /* Choose color by row height: 0..2 red, 3..5 yellow, 6..8 green */
    cmp     x25, #2
    b.ls    .Lcol_red
    cmp     x25, #5
    b.ls    .Lcol_yel
    adrp    x1, ansi_grn
    add     x1, x1, :lo12:ansi_grn
    b       .Lemit_br
.Lcol_red:
    adrp    x1, ansi_red
    add     x1, x1, :lo12:ansi_red
    b       .Lemit_br
.Lcol_yel:
    adrp    x1, ansi_yel
    add     x1, x1, :lo12:ansi_yel
.Lemit_br:
    bl      tb_ansi                       /* x22 survives: tb_ansi only
                                             clobbers x1/w8 */
    /* Encode U+2800 + mask into 3 UTF-8 bytes: E2, A0|(m>>6), 80|(m&3F) */
    mov     w8, #0xE2
    strb    w8, [x23]
    lsr     w9, w22, #6
    mov     w10, #0xA0                   /* 0xA0 is not a logical immediate */
    orr     w9, w9, w10
    strb    w9, [x23, #1]
    and     w9, w22, #0x3F
    orr     w9, w9, #0x80
    strb    w9, [x23, #2]
    add     x23, x23, #3
    add     x24, x24, #1
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    b       .Lcx_next

.Lval_marker:
    /* Val marker: bold bright cyan ◆ */
    adrp    x1, ansi_bcyan
    add     x1, x1, :lo12:ansi_bcyan
    bl      tb_ansi
    adrp    x1, u_diamond
    add     x1, x1, :lo12:u_diamond
    mov     x2, #1
    bl      tb_utf8
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    b       .Lcx_next

.Lempty_cell:
    /* Subtle horizontal grid dots on even rows every 4 cols */
    tst     x25, #1
    b.ne    .Lemit_sp
    tst     x26, #3
    b.ne    .Lemit_sp
    adrp    x1, ansi_dim
    add     x1, x1, :lo12:ansi_dim
    bl      tb_ansi
    adrp    x1, u_dot
    add     x1, x1, :lo12:u_dot
    mov     x2, #1
    bl      tb_utf8
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    b       .Lcx_next
.Lemit_sp:
    mov     w8, #' '
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1

.Lcx_next:
    ldr     x2, [sp, #112]
    add     x2, x2, #1
    str     x2, [sp, #112]
    b       .Lcx_lp

.Lcy_end:
    bl      tb_row_end
    ldr     x2, [sp, #104]
    add     x2, x2, #1
    str     x2, [sp, #104]
    b       .Lcy_lp

    /* === ROW 15: X-axis with step ticks (0, mid, total_steps) === */
.Lrow15:
    bl      tb_row_start
    adrp    x1, ansi_dim
    add     x1, x1, :lo12:ansi_dim
    bl      tb_ansi
.Lr15_p0:
    cmp     x24, #7
    b.cs    .Lr15_corner
    mov     w8, #' '
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    b       .Lr15_p0
.Lr15_corner:
    adrp    x1, u_bl_axis
    add     x1, x1, :lo12:u_bl_axis
    mov     x2, #1
    bl      tb_utf8                       /* x24 = 8 */
    adrp    x1, s_x0
    add     x1, x1, :lo12:s_x0
    bl      tb_ascii                      /* "step 0" -> x24 = 14 */
.Lr15_h1:
    cmp     x24, #40
    b.cs    .Lr15_mid
    adrp    x1, u_horiz
    add     x1, x1, :lo12:u_horiz
    mov     x2, #1
    bl      tb_utf8
    b       .Lr15_h1
.Lr15_mid:
    mov     w8, #' '
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    ldr     x0, [x21, #TRN_STEPS]
    lsr     x0, x0, #1                    /* steps / 2 */
    bl      tb_u64
    mov     w8, #' '
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
.Lr15_h2:
    cmp     x24, #71
    b.cs    .Lr15_end_lbl
    adrp    x1, u_horiz
    add     x1, x1, :lo12:u_horiz
    mov     x2, #1
    bl      tb_utf8
    b       .Lr15_h2
.Lr15_end_lbl:
    mov     w8, #' '
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    ldr     x0, [x21, #TRN_STEPS]
    bl      tb_u64
    bl      tb_row_end

    /* === ROW 16: Divider === */
    adrp    x1, u_ml
    add     x1, x1, :lo12:u_ml
    adrp    x2, u_mr
    add     x2, x2, :lo12:u_mr
    mov     w3, #1
    bl      tb_hline

    /* === ROW 17: Step + Progress Bar (28 cols) + % + Elapsed === */
    bl      tb_row_start
    adrp    x1, ansi_bold_w
    add     x1, x1, :lo12:ansi_bold_w
    bl      tb_ansi
    adrp    x1, s_step_lbl
    add     x1, x1, :lo12:s_step_lbl
    bl      tb_ascii
    adrp    x9, tui_cur_step1
    add     x9, x9, :lo12:tui_cur_step1
    ldr     x0, [x9]
    bl      tb_u64
    mov     w8, #'/'
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    ldr     x0, [x21, #TRN_STEPS]
    bl      tb_u64
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    adrp    x1, s_bar_open
    add     x1, x1, :lo12:s_bar_open
    bl      tb_ascii

    /* filled = (cur_step1 * 28) / max(1, steps), pct = (cur_step1*100)/max(1,steps) */
    ldr     x10, [x21, #TRN_STEPS]
    cbnz    x10, .Lst_nz
    mov     x10, #1
.Lst_nz:
    adrp    x9, tui_cur_step1
    add     x9, x9, :lo12:tui_cur_step1
    ldr     x2, [x9]
    mov     x3, #28
    mul     x2, x2, x3
    udiv    x2, x2, x10
    cmp     x2, #28
    b.ls    .Lfl_ok
    mov     x2, #28
.Lfl_ok:
    mov     x25, x2                       /* filled */
    mov     x26, #28
    sub     x26, x26, x25                 /* empty */

    adrp    x1, ansi_grn
    add     x1, x1, :lo12:ansi_grn
    bl      tb_ansi
    adrp    x1, u_block_full
    add     x1, x1, :lo12:u_block_full
    mov     x3, x25
    bl      tb_repeat_utf8
    adrp    x1, ansi_dim
    add     x1, x1, :lo12:ansi_dim
    bl      tb_ansi
    adrp    x1, u_block_empty
    add     x1, x1, :lo12:u_block_empty
    mov     x3, x26
    bl      tb_repeat_utf8
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    adrp    x1, s_bar_close
    add     x1, x1, :lo12:s_bar_close
    bl      tb_ascii

    ldr     x10, [x21, #TRN_STEPS]
    cbnz    x10, .Lpct_nz
    mov     x10, #1
.Lpct_nz:
    adrp    x9, tui_cur_step1
    add     x9, x9, :lo12:tui_cur_step1
    ldr     x2, [x9]
    mov     x3, #100
    mul     x2, x2, x3
    udiv    x2, x2, x10
    mov     x0, x2
    bl      tb_u64
    adrp    x1, s_pct
    add     x1, x1, :lo12:s_pct
    bl      tb_ascii
    adrp    x1, s_sep
    add     x1, x1, :lo12:s_sep
    mov     x2, #3
    bl      tb_utf8
    adrp    x1, s_elapsed
    add     x1, x1, :lo12:s_elapsed
    bl      tb_ascii
    adrp    x9, tui_elapsed_ns
    add     x9, x9, :lo12:tui_elapsed_ns
    ldr     x0, [x9]
    scvtf   d0, x0
    adrp    x9, td_1e9
    add     x9, x9, :lo12:td_1e9
    ldr     d1, [x9]
    fdiv    d0, d0, d1
    mov     w0, #1
    bl      tb_f64_ndp
    mov     w8, #'s'
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    bl      tb_row_end

    /* === ROW 18: Metrics (loss, val, best, gnorm, lr, tok/s) === */
    bl      tb_row_start
    adrp    x1, s_m_loss
    add     x1, x1, :lo12:s_m_loss
    bl      tb_ascii
    adrp    x1, ansi_bold_y
    add     x1, x1, :lo12:ansi_bold_y
    bl      tb_ansi
    adrp    x9, tui_last_loss
    add     x9, x9, :lo12:tui_last_loss
    ldr     s0, [x9]
    fcvt    d0, s0
    mov     w0, #4
    bl      tb_f64_ndp
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi

    adrp    x1, s_m_val
    add     x1, x1, :lo12:s_m_val
    bl      tb_ascii
    adrp    x9, tui_has_val
    add     x9, x9, :lo12:tui_has_val
    ldr     x9, [x9]
    cbnz    x9, .Lm_has_val
    adrp    x1, s_dash
    add     x1, x1, :lo12:s_dash
    bl      tb_ascii
    adrp    x1, s_m_best
    add     x1, x1, :lo12:s_m_best
    bl      tb_ascii
    adrp    x1, s_dash
    add     x1, x1, :lo12:s_dash
    bl      tb_ascii
    b       .Lm_gnorm
.Lm_has_val:
    adrp    x1, ansi_bcyan
    add     x1, x1, :lo12:ansi_bcyan
    bl      tb_ansi
    adrp    x9, tui_last_val
    add     x9, x9, :lo12:tui_last_val
    ldr     s0, [x9]
    fcvt    d0, s0
    mov     w0, #4
    bl      tb_f64_ndp
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    adrp    x1, s_m_best
    add     x1, x1, :lo12:s_m_best
    bl      tb_ascii
    adrp    x1, ansi_grn
    add     x1, x1, :lo12:ansi_grn
    bl      tb_ansi
    adrp    x9, tui_best_val
    add     x9, x9, :lo12:tui_best_val
    ldr     s0, [x9]
    fcvt    d0, s0
    mov     w0, #4
    bl      tb_f64_ndp
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi

.Lm_gnorm:
    adrp    x1, s_m_gnorm
    add     x1, x1, :lo12:s_m_gnorm
    bl      tb_ascii
    adrp    x9, tui_last_gnorm
    add     x9, x9, :lo12:tui_last_gnorm
    ldr     s0, [x9]
    fcvt    d0, s0
    mov     w0, #2
    bl      tb_f64_ndp

    adrp    x1, s_m_lr
    add     x1, x1, :lo12:s_m_lr
    bl      tb_ascii
    adrp    x9, tui_last_lr
    add     x9, x9, :lo12:tui_last_lr
    ldr     s0, [x9]
    fcvt    d0, s0
    mov     w0, #6
    bl      tb_f64_ndp

    adrp    x1, s_sp2
    add     x1, x1, :lo12:s_sp2
    bl      tb_ascii
    adrp    x9, tui_step_ns
    add     x9, x9, :lo12:tui_step_ns
    ldr     x2, [x9]
    cbnz    x2, .Ltps_go
    mov     x0, xzr
    b       .Ltps_emit
.Ltps_go:
    ldr     x0, [x21, #TRN_BT]
    scvtf   d0, x0
    adrp    x9, td_1e9
    add     x9, x9, :lo12:td_1e9
    ldr     d1, [x9]
    fmul    d0, d0, d1
    scvtf   d1, x2
    fdiv    d0, d0, d1
    fcvtzs  x0, d0
.Ltps_emit:
    adrp    x1, ansi_bold_g
    add     x1, x1, :lo12:ansi_bold_g
    bl      tb_ansi
    bl      tb_u64
    adrp    x1, s_tps
    add     x1, x1, :lo12:s_tps
    bl      tb_ascii
    bl      tb_row_end

    /* === ROW 19: Live Sample Section Divider === */
    mov     x24, xzr
    adrp    x1, ansi_cyan
    add     x1, x1, :lo12:ansi_cyan
    bl      tb_ansi
    adrp    x1, u_ml
    add     x1, x1, :lo12:u_ml
    mov     x2, #1
    bl      tb_utf8
    adrp    x1, u_horiz
    add     x1, x1, :lo12:u_horiz
    mov     x2, #1
    bl      tb_utf8
    mov     w8, #' '
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    adrp    x1, ansi_bold_w
    add     x1, x1, :lo12:ansi_bold_w
    bl      tb_ansi
    adrp    x1, s_samp_hdr
    add     x1, x1, :lo12:s_samp_hdr
    bl      tb_ascii
    adrp    x9, tui_sample_step
    add     x9, x9, :lo12:tui_sample_step
    ldr     x0, [x9]
    bl      tb_u64
    mov     w8, #')'
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    adrp    x1, ansi_cyan
    add     x1, x1, :lo12:ansi_cyan
    bl      tb_ansi
    mov     w8, #' '
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
.Lr19_h:
    cmp     x24, #79
    b.cs    .Lr19_end
    adrp    x1, u_horiz
    add     x1, x1, :lo12:u_horiz
    mov     x2, #1
    bl      tb_utf8
    b       .Lr19_h
.Lr19_end:
    adrp    x1, u_mr
    add     x1, x1, :lo12:u_mr
    mov     x2, #1
    bl      tb_utf8
    adrp    x1, ansi_reset
    add     x1, x1, :lo12:ansi_reset
    bl      tb_ansi
    mov     w8, #10
    strb    w8, [x23]
    add     x23, x23, #1                  /* no column bump (x86 too) */

    /* === ROWS 20..23: 4 Lines of Live Generated Text Sample === */
    adrp    x25, tui_sample_buf
    add     x25, x25, :lo12:tui_sample_buf
    adrp    x9, tui_sample_len
    add     x9, x9, :lo12:tui_sample_len
    ldr     x9, [x9]
    add     x22, x25, x9                  /* rbp = end ptr */
    /* Skip any leading newlines so line 1 isn't empty */
.Lskip_nl:
    cmp     x25, x22
    b.cs    .Lsamp_rows
    ldrb    w8, [x25]
    cmp     w8, #10
    b.ne    .Lsamp_rows
    add     x25, x25, #1
    b       .Lskip_nl

.Lsamp_rows:
    str     x25, [sp, #160]
    str     xzr, [sp, #104]               /* line = 0..3 */
.Lsrow_lp:
    ldr     x9, [sp, #104]
    cmp     x9, #4
    b.cs    .Lrow24
    bl      tb_row_start                  /* x24 = 2 */

    adrp    x9, tui_sample_len
    add     x9, x9, :lo12:tui_sample_len
    ldr     x9, [x9]
    cbnz    x9, .Lsrow_has_txt
    ldr     x9, [sp, #104]
    cbnz    x9, .Lsrow_end
    adrp    x1, ansi_dim
    add     x1, x1, :lo12:ansi_dim
    bl      tb_ansi
    adrp    x1, s_no_samp
    add     x1, x1, :lo12:s_no_samp
    bl      tb_ascii
    b       .Lsrow_end

.Lsrow_has_txt:
    adrp    x1, ansi_white
    add     x1, x1, :lo12:ansi_white
    bl      tb_ansi
    ldr     x25, [sp, #160]
.Lschar_lp:
    cmp     x25, x22
    b.cs    .Lsrow_save
    cmp     x24, #78                      /* max 76 visible chars per line */
    b.cs    .Lsrow_save
    ldrb    w8, [x25]
    add     x25, x25, #1
    cmp     w8, #10                       /* '\n' -> end this line! */
    b.eq    .Lsrow_save
    cmp     w8, #32
    b.lo    .Lschar_lp                    /* skip control chars */
    cmp     w8, #126
    b.hi    .Lschar_lp
    strb    w8, [x23]
    add     x23, x23, #1
    add     x24, x24, #1
    b       .Lschar_lp

.Lsrow_save:
    str     x25, [sp, #160]
.Lsrow_end:
    bl      tb_row_end
    ldr     x9, [sp, #104]
    add     x9, x9, #1
    str     x9, [sp, #104]
    b       .Lsrow_lp

    /* === ROW 24: Bottom Border (NO trailing newline to prevent 80x24
           scroll!) === */
.Lrow24:
    adrp    x1, u_bl
    add     x1, x1, :lo12:u_bl
    adrp    x2, u_br
    add     x2, x2, :lo12:u_br
    mov     w3, wzr                       /* add_nl = 0 */
    bl      tb_hline

    /* Flush entire frame in ONE single write() syscall! */
    adrp    x1, tui_out_buf
    add     x1, x1, :lo12:tui_out_buf
    mov     x2, x23
    sub     x2, x2, x1
    mov     x0, #1
    bl      sys_write_all

    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #176
    ret

/* ============================================================================
 * RODATA & BSS
 * ============================================================================ */
    .section .rodata
    .balign 16
td_half:      .double 0.5
td_five:      .double 5.0
td_8:         .double 8.0
td_35:        .double 35.0
td_margin:    .double 0.15
td_min_span:  .double 0.5
td_big:       .double 1.0e9
td_neg_big:   .double -1.0e9
td_1e9:       .double 1000000000.0

/* Braille bit lookup: [dx*4 + dy] for dx in {0,1}, dy in {0,1,2,3} */
braille_bits: .byte 0x01, 0x02, 0x04, 0x40, 0x08, 0x10, 0x20, 0x80

/* ANSI control sequences (no NUL on enter/leave: written by length) */
ansi_enter:   .ascii "\033[?25l\033[2J\033[H"
            ansi_enter_len = . - ansi_enter
ansi_leave:   .ascii "\033[25;1H\033[?25h\n"
            ansi_leave_len = . - ansi_leave
ansi_home:    .asciz "\033[H"
ansi_reset:   .asciz "\033[0m"
ansi_cyan:    .asciz "\033[36m"
ansi_bcyan:   .asciz "\033[1;96m"
ansi_red:     .asciz "\033[91m"
ansi_yel:     .asciz "\033[93m"
ansi_grn:     .asciz "\033[92m"
ansi_bold_g:  .asciz "\033[1;92m"
ansi_bold_y:  .asciz "\033[1;93m"
ansi_bold_w:  .asciz "\033[1;97m"
ansi_white:   .asciz "\033[97m"
ansi_dim:     .asciz "\033[90m"

ansi_lborder:    .asciz "\033[36m\xE2\x94\x82\033[0m "
ansi_rborder_nl: .asciz "\033[36m\xE2\x94\x82\033[0m\n"

/* UTF-8 box-drawing & chart glyphs */
u_tl:           .asciz "\xE2\x95\xAD"             /* ╭ */
u_tr:           .asciz "\xE2\x95\xAE"             /* ╮ */
u_bl:           .asciz "\xE2\x95\xB0"             /* ╰ */
u_br:           .asciz "\xE2\x95\xAF"             /* ╯ */
u_ml:           .asciz "\xE2\x94\x9C"             /* ├ */
u_mr:           .asciz "\xE2\x94\xA4"             /* ┤ */
u_horiz:        .asciz "\xE2\x94\x80"             /* ─ */
u_vbar:         .asciz "\xE2\x94\x82"             /* │ */
u_rtick:        .asciz "\xE2\x94\xA4"             /* ┤ */
u_bl_axis:      .asciz "\xE2\x94\x94"             /* └ */
u_diamond:      .asciz "\xE2\x97\x86"             /* ◆ */
u_dot:          .asciz "\xC2\xB7"                 /* · */
u_braille_full: .asciz "\xE2\xA3\xBF"             /* ⣿ */
u_block_full:   .asciz "\xE2\x96\x88"             /* █ */
u_block_empty:  .asciz "\xE2\x96\x91"             /* ░ */

/* Labels */
s_title_1:      .asciz "\033[1;96masm-gpt-train\033[0m"
s_title_2:      .asciz " \xE2\x94\x82 \033[1;97m100% Pure AArch64 Assembly\033[0m"
s_title_3_txt:  .asciz " (Zero libc, FP32 NEON)"
s_sep:          .asciz " \xE2\x94\x82 "
s_cfg_l:        .asciz "L="
s_cfg_d:        .asciz " D="
s_cfg_h:        .asciz " H="
s_cfg_ff:       .asciz " FF="
s_cfg_v:        .asciz " V="
s_cfg_p:        .asciz "params="
s_cfg_b:        .asciz "B="
s_cfg_t:        .asciz " T="
s_cfg_thr:      .asciz "threads="
s_chart_hdr:    .asciz "Loss Curve (0.."
s_chart_hdr2:   .asciz ")    "
s_leg_tr:       .asciz " train   "
s_leg_va:       .asciz " val"
s_leg_best:     .asciz "    best_val="
s_x0:           .asciz "step 0 "
s_step_lbl:     .asciz "Step "
s_bar_open:     .asciz " ["
s_bar_close:    .asciz "] "
s_pct:          .asciz "%"
s_elapsed:      .asciz "elapsed "
s_m_loss:       .asciz "loss="
s_m_val:        .asciz "  val="
s_m_best:       .asciz "  best="
s_m_gnorm:      .asciz "  gnorm="
s_m_lr:         .asciz "  lr="
s_sp2:          .asciz "  "
s_tps:          .asciz " tok/s"
s_dash:         .asciz "----"
s_samp_hdr:     .asciz "Live Sample (step "
s_no_samp:      .asciz "(awaiting first sample...)"

    .section .bss
    .balign 8
    .globl g_sample_capture
g_sample_capture:  .zero 8
tui_threads:       .zero 8
tui_n_train:       .zero 8
tui_cur_step1:     .zero 8
tui_val_cnt:       .zero 8
tui_has_val:       .zero 8
tui_sample_len:    .zero 8
tui_sample_step:   .zero 8
tui_step_ns:       .zero 8
tui_elapsed_ns:    .zero 8
tui_last_loss:     .zero 4
tui_last_val:      .zero 4
tui_best_val:      .zero 4
tui_last_gnorm:    .zero 4
tui_last_lr:       .zero 4

    .balign 64
tui_train_hist:    .zero 65536            /* MAX_TRAIN_HIST * 4 */
tui_val_step:      .zero 8192             /* MAX_VAL_HIST * 8 */
tui_val_hist:      .zero 4096             /* MAX_VAL_HIST * 4 */
tui_bin_sum:       .zero 1120             /* PLOT_PX_W * 8 */
tui_bin_cnt:       .zero 560              /* PLOT_PX_W * 4 */
tui_braille:       .zero 630              /* PLOT_COLS * PLOT_ROWS */
tui_val_mark:      .zero 630
tui_sample_buf:    .zero 1024             /* MAX_SAMPLE_CAP */
tui_out_buf:       .zero 32768
