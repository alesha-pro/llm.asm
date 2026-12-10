/* ============================================================================
 * 06-zero-app-os/arm64/frame160.S -- the first piece of the frame160 module
 * (x86 src/frame160.asm).
 *
 * The x86 module is 908 lines and stays whole for now; this file carries the three
 * functions run_ai_pipeline's caller actually needs, in dependency order:
 *
 *   print_eval_fault   (src:674, 46 lines)  -- needs the serial helpers
 *   print_eval_timeout (src:720, 38 lines)  -- needs the serial helpers
 *   run160_program     (src:151, 193 lines) -- needs the two above
 *
 * eval160_command (330 lines) and the fb160_* statistics helpers are NOT on that
 * path -- dep_census does not list them as dependencies of run160_program -- so
 * they stay behind for the sandbox full-app batch.
 *
 * `mem gates <this file>` now also prints the reference closure for every function
 * defined here (mem need), which reads operands instead of walking call edges --
 * the question dep_census has been answering narrowly nine times running (#458).
 * ==========================================================================*/

    .include "macros.inc"
    .include "consts.inc"
/* Deliberately NOT strpool.inc.  That file emits .globl labels and their bytes, so
 * including it here as well as in zapp_ai.S defines every string twice and the
 * link fails with "multiple definition".  The strings this file uses -- the eight
 * s_ev_* labels among them -- are already global in zapp_ai.o, so referencing them
 * is enough.  consts.inc and macros.inc are safe to include twice because .set and
 * .macro are unit-local and emit no symbol. */

    .section .rodata
    .text

/* void print_eval_fault(SandboxResult *r, int frame_idx)   x86 src:674
 *
 * x86 role map: r12->x19 the result pointer, r13->x20 the frame index.  Both have
 * to survive twelve serial_write_* calls, so both are callee-saved and saved.
 *
 * The source line is derived, not stored: rip - USER_CODE_VA, and if that offset
 * is not inside USER_CODE_MAX there is no line to report and 0 is printed.  The
 * x86 compares with jae, i.e. unsigned (retro #525), and both constants exceed
 * 4095 so neither SUB nor CMP can take them as immediates (#471). */
    .globl print_eval_fault
    .type  print_eval_fault, @function
print_eval_fault:
    sub   sp, sp, #48
    stp   x29, x30, [sp]
    stp   x19, x20, [sp, #16]
    mov   x29, sp
    mov   x19, x0
    mov   x20, x1
    adrp  x0, hud_flt160               /* m141: HUD fault banner (x86 hud_flt160) */
    add   x0, x0, :lo12:hud_flt160
    bl    serial_write_cstr

    adrp  x0, s_ev_flt
    add   x0, x0, :lo12:s_ev_flt
    bl    serial_write_cstr
    ldr   w0, [x19, #SBR_VEC]
    bl    serial_write_dec

    adrp  x0, s_ev_rip
    add   x0, x0, :lo12:s_ev_rip
    bl    serial_write_cstr
    ldr   x0, [x19, #SBR_RIP]
    bl    serial_write_hex64

    adrp  x0, s_ev_ln
    add   x0, x0, :lo12:s_ev_ln
    bl    serial_write_cstr
    ldr   x9, [x19, #SBR_RIP]
    LOAD_IMM32 x10, USER_CODE_VA
    sub   x9, x9, x10
    LOAD_IMM32 x10, USER_CODE_MAX
    cmp   x9, x10
    b.hs  .Lpef_ln0                   /* jae: outside the user window, no line */
    mov   w0, w9
    bl    uasm_lookup_line
    b     .Lpef_pr_ln
.Lpef_ln0:
    mov   w0, wzr
.Lpef_pr_ln:
    bl    serial_write_dec

    adrp  x0, s_ev_cr2
    add   x0, x0, :lo12:s_ev_cr2
    bl    serial_write_cstr
    ldr   x0, [x19, #SBR_CR2]
    bl    serial_write_hex64

    adrp  x0, s_ev_err
    add   x0, x0, :lo12:s_ev_err
    bl    serial_write_cstr
    ldr   x0, [x19, #SBR_ERR]
    bl    serial_write_hex64

    adrp  x0, s_ev_frm
    add   x0, x0, :lo12:s_ev_frm
    bl    serial_write_cstr
    mov   x0, x20
    bl    serial_write_dec

    mov   w0, #10
    bl    serial_putc

    ldp   x19, x20, [sp, #16]
    ldp   x29, x30, [sp]
    add   sp, sp, #48
    ret
    .size print_eval_fault, .-print_eval_fault

/* void print_eval_timeout(SandboxResult *r, int frame_idx)   x86 src:720
 *
 * The same shape as print_eval_fault minus the vector, cr2 and error fields. */
    .globl print_eval_timeout
    .type  print_eval_timeout, @function
print_eval_timeout:
    sub   sp, sp, #48
    stp   x29, x30, [sp]
    stp   x19, x20, [sp, #16]
    mov   x29, sp
    mov   x19, x0
    mov   x20, x1
    adrp  x0, hud_to160                /* m141: HUD timeout banner (x86 hud_to160) */
    add   x0, x0, :lo12:hud_to160
    bl    serial_write_cstr

    adrp  x0, s_ev_to
    add   x0, x0, :lo12:s_ev_to
    bl    serial_write_cstr
    ldr   x0, [x19, #SBR_RIP]
    bl    serial_write_hex64

    adrp  x0, s_ev_ln
    add   x0, x0, :lo12:s_ev_ln
    bl    serial_write_cstr
    ldr   x9, [x19, #SBR_RIP]
    LOAD_IMM32 x10, USER_CODE_VA
    sub   x9, x9, x10
    LOAD_IMM32 x10, USER_CODE_MAX
    cmp   x9, x10
    b.hs  .Lpet_ln0
    mov   w0, w9
    bl    uasm_lookup_line
    b     .Lpet_pr_ln
.Lpet_ln0:
    mov   w0, wzr
.Lpet_pr_ln:
    bl    serial_write_dec

    adrp  x0, s_ev_frm
    add   x0, x0, :lo12:s_ev_frm
    bl    serial_write_cstr
    mov   x0, x20
    bl    serial_write_dec

    adrp  x0, s_ev_ms
    add   x0, x0, :lo12:s_ev_ms
    bl    serial_write_cstr
    ldr   x0, [x19, #SBR_TICKS_MS]
    bl    serial_write_dec

    mov   w0, #10
    bl    serial_putc

    ldp   x19, x20, [sp, #16]
    ldp   x29, x30, [sp]
    add   sp, sp, #48
    ret
    .size print_eval_timeout, .-print_eval_timeout
/* void run160_program(const char *src, int len, int max_frames, const char *name)
 *                                     x86 src/frame160.asm:151, 193 source lines
 * x0=src, x1=len, x2=max_frames (0 = unlimited), x3=name
 *
 * x86 role map: rbx->x19 the frame counter, rbp->x20 input_bits,
 *               r12->x21 max_frames, r13->x22 the name, r14->x23 code_len.
 * r15 is pushed and popped by the x86 but never read -- a vestigial save, so it
 * is not reproduced here.
 *
 * The loop body is six calls deep and every exit path goes through the same six
 * saved registers, so the frame is the whole story: nothing in this function
 * survives a call except through x19-x23 or memory.
 *
 * Branch polarity follows the x86 (retro #525): uasm_assemble's negative return is
 * tested with jl, so b.lt; the frame cap uses jae, so b.hs; the reason codes are
 * equality tests. */
    .globl run160_program
    .type  run160_program, @function
run160_program:
    sub   sp, sp, #112
    stp   x29, x30, [sp]
    stp   x19, x20, [sp, #16]
    stp   x21, x22, [sp, #32]
    stp   x23, x24, [sp, #48]
    mov   x29, sp

    mov   x21, x2                     /* max_frames, 0 = unlimited */
    mov   x22, x3                     /* the app name, for the serial log */

    adrp  x2, g_user_code_buf
    add   x2, x2, :lo12:g_user_code_buf
    LOAD_IMM32 x3, USER_CODE_MAX
    bl    uasm_assemble
    cmp   x0, #0
    b.lt  .Lr160_asm_err              /* jl: a negative length is an assembler error */
    mov   x23, x0                     /* code_len */

    adrp  x0, msg_u160_ok
    add   x0, x0, :lo12:msg_u160_ok
    bl    serial_write_cstr
    mov   x0, x22
    bl    serial_write_cstr
    adrp  x0, msg_col_sp
    add   x0, x0, :lo12:msg_col_sp
    bl    serial_write_cstr
    mov   x0, x23
    bl    serial_write_dec
    adrp  x0, msg_b_ins
    add   x0, x0, :lo12:msg_b_ins
    bl    serial_write_cstr
    adrp  x8, g_uasm_n_insns
    add   x8, x8, :lo12:g_uasm_n_insns
    ldr   w0, [x8]
    bl    serial_write_dec
    adrp  x0, msg_ins_nl
    add   x0, x0, :lo12:msg_ins_nl
    bl    serial_write_cstr

    /* The outer 1024x736 area is only cleared when the app owns the whole screen */
    adrp  x8, g_split_mode
    add   x8, x8, :lo12:g_split_mode
    ldr   w8, [x8]
    cbnz  w8, .Lr160_skip_clr
    LOAD_IMM32 w0, 0x000A0E14
    bl    fb_clear_app
.Lr160_skip_clr:
    bl    sandbox_reset_160

    LOAD_IMM32 w0, 0x00142848
    LOAD_IMM32 w1, 0x0066CCFF
    adrp  x2, hud_run160
    add   x2, x2, :lo12:hud_run160
    bl    fb_draw_hud_bar

    mov   x19, xzr                    /* the frame counter */
.Lr160_frame_lp:
    cbnz  x21, .Lr160_nocap
    b     .Lr160_have_input           /* max_frames == 0 means run forever */
.Lr160_nocap:
    cmp   x19, x21
    b.hs  .Lr160_done_ok              /* jae: the cap is reached */
.Lr160_have_input:
    bl    ps2_sample_input5
    mov   x20, x0                     /* input_bits */
    adrp  x8, g_esc_pressed
    add   x8, x8, :lo12:g_esc_pressed
    ldrb  w8, [x8]
    cbnz  w8, .Lr160_done_abort
    adrp  x8, g_abi_page
    add   x8, x8, :lo12:g_abi_page
    add   x8, x8, #0x40
    ldrb  w9, [x8, #INP_KEYS + 0x10]  /* the 'q' scancode slot */
    cbnz  w9, .Lr160_done_abort

    /* ticks_ms = floor(frame * 1000 / 60) */
    mov   w9, w19
    mov   w10, #1000
    mul   w9, w9, w10
    mov   w10, #60
    udiv  w9, w9, w10

    mov   w0, w9                      /* ticks_ms */
    mov   w1, w20                     /* input_bits */
    mov   w2, #150                    /* the 150 ms per-frame APIC watchdog */
    adrp  x3, f160_res
    add   x3, x3, :lo12:f160_res
    bl    sandbox_run_frame160

    adrp  x8, f160_res
    add   x8, x8, :lo12:f160_res
    ldr   x9, [x8, #SBR_REASON]
    LOAD_IMM32 w10, SB_REASON_FAULT
    cmp   x9, x10
    b.eq  .Lr160_got_fault
    LOAD_IMM32 w10, SB_REASON_TIMEOUT
    cmp   x9, x10
    b.eq  .Lr160_got_timeout
    LOAD_IMM32 w10, SB_REASON_ABORT
    cmp   x9, x10
    b.eq  .Lr160_done_abort

    /* A clean exit: RAX 0 means a frame was presented, 1 a game-over */
    ldr   x9, [x8, #SBR_RAX]
    cmp   x9, #1
    b.eq  .Lr160_done_app_exit
    cmp   x9, #0
    b.ne  .Lr160_done_abi_err

    adrp  x0, g_fb160_buf
    add   x0, x0, :lo12:g_fb160_buf
    bl    fb_blit_160x120_6x

    mov   w0, #16000                  /* pace at ~60 Hz */
    bl    pit_delay_us

    add   x19, x19, #1
    b     .Lr160_frame_lp

.Lr160_done_app_exit:
    adrp  x0, g_fb160_buf
    add   x0, x0, :lo12:g_fb160_buf
    bl    fb_blit_160x120_6x
.Lr160_done_ok:
    bl    ps2_flush_keys
    LOAD_IMM32 w0, 0x00123828
    LOAD_IMM32 w1, 0x0055FFAA
    adrp  x2, hud_ok160
    add   x2, x2, :lo12:hud_ok160
    bl    fb_draw_hud_bar
    adrp  x0, msg_r160_ok
    add   x0, x0, :lo12:msg_r160_ok
    bl    serial_write_cstr
    mov   x0, x19
    bl    serial_write_dec
    mov   w0, #10
    bl    serial_putc
    b     .Lr160_ret

.Lr160_done_abort:
    bl    ps2_flush_keys
    LOAD_IMM32 w0, 0x00222A3A
    LOAD_IMM32 w1, 0x00AADDFF
    adrp  x2, hud_abort160
    add   x2, x2, :lo12:hud_abort160
    bl    fb_draw_hud_bar
    adrp  x0, msg_r160_ab
    add   x0, x0, :lo12:msg_r160_ab
    bl    serial_write_cstr
    mov   x0, x19
    bl    serial_write_dec
    mov   w0, #10
    bl    serial_putc
    b     .Lr160_ret

.Lr160_done_abi_err:
    bl    ps2_flush_keys
    LOAD_IMM32 w0, 0x00663300
    LOAD_IMM32 w1, 0x00FFCC55
    adrp  x2, hud_abi160
    add   x2, x2, :lo12:hud_abi160
    bl    fb_draw_hud_bar
    b     .Lr160_ret

.Lr160_got_fault:
    bl    ps2_flush_keys
    /* Keep the last good frame on screen; flash the red HUD and log the fault */
    LOAD_IMM32 w0, 0x008A1118
    LOAD_IMM32 w1, 0x00FFFFFF
    adrp  x2, hud_flt160
    add   x2, x2, :lo12:hud_flt160
    bl    fb_draw_hud_bar
    adrp  x0, f160_res
    add   x0, x0, :lo12:f160_res
    mov   x1, x19
    bl    print_eval_fault
    b     .Lr160_ret

.Lr160_got_timeout:
    bl    ps2_flush_keys
    LOAD_IMM32 w0, 0x00553B00
    LOAD_IMM32 w1, 0x00FFDD44
    adrp  x2, hud_to160
    add   x2, x2, :lo12:hud_to160
    bl    fb_draw_hud_bar
    adrp  x0, f160_res
    add   x0, x0, :lo12:f160_res
    mov   x1, x19
    bl    print_eval_timeout
    b     .Lr160_ret

.Lr160_asm_err:
    adrp  x0, msg_eval_asm
    add   x0, x0, :lo12:msg_eval_asm
    bl    serial_write_cstr
    adrp  x8, g_uasm_err_line
    add   x8, x8, :lo12:g_uasm_err_line
    ldr   w0, [x8]
    bl    serial_write_dec
    adrp  x0, msg_eval_msg
    add   x0, x0, :lo12:msg_eval_msg
    bl    serial_write_cstr
    adrp  x8, g_uasm_err_msg
    add   x8, x8, :lo12:g_uasm_err_msg
    ldr   x0, [x8]
    bl    serial_write_cstr
    mov   w0, #10
    bl    serial_putc
.Lr160_ret:
    ldp   x23, x24, [sp, #48]
    ldp   x21, x22, [sp, #32]
    ldp   x19, x20, [sp, #16]
    ldp   x29, x30, [sp]
    add   sp, sp, #112
    ret
    .size run160_program, .-run160_program

    .text

/* ============================================================================
 * m121: eval160 helper set -- x86 src/frame160.asm ports.  eval160_command (the
 * "eval160" shell command) needs three frame160 stats helpers, a quiet serial
 * line reader, and three small parsers, none of which were on the run160_program
 * path (frame160.S:12 comment).  All strings eval160 needs already exist in
 * strpool.inc (global in zapp_ai.o), referenced cross-object like print_eval_fault
 * references s_ev_flt -- nothing to define here.
 * ========================================================================== */

/* void fb160_hash_and_stats(uint32 *out_nonbg, uint32 *out_colors)  x86 src:48
 * FNV-1a 64 hash over g_fb160_buf (alpha masked) + nonbg count + up to 64 unique
 * colors into uniq_colors.  Pure pixel loop, no calls.  x19/x20 = outs, x21 = buf,
 * x22 = hash, x23 = prime, x24 = nonbg, x25 = 19200 (pixel count -- exceeds the
 * 12-bit cmp immediate so it lives in a register), x9/x10/x11..w14 scratch. */
    .globl fb160_hash_and_stats
fb160_hash_and_stats:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!
    stp     x25, x26, [sp, #-16]!
    mov     x19, x0                     /* &out_nonbg */
    mov     x20, x1                     /* &out_colors */
    adrp    x21, g_fb160_buf
    add     x21, x21, :lo12:g_fb160_buf
    ldr     x22, =0xCBF29CE484222325    /* FNV-1a 64 offset basis (literal pool:
                                         * 64-bit constant, not a mov immediate) */
    ldr     x23, =0x00000100000001B3    /* FNV-1a 64 prime */
    LOAD_IMM32 x25, (FB160_WIDTH * FB160_HEIGHT)   /* 19200 > 4095: register */
    mov     w24, wzr                    /* nonbg count */
    adrp    x9, uniq_colors
    add     x9, x9, :lo12:uniq_colors
    mov     x10, xzr                    /* unique color count (max 64) */
    mov     w11, wzr                    /* pixel index */
.fhs_px:
    ldr     w12, [x21, x11, lsl #2]
    and     w12, w12, #0x00FFFFFF       /* ignore alpha */
    eor     x22, x22, x12               /* FNV-1a: hash = (hash ^ px) * prime */
    mul     x22, x22, x23
    cbz     w12, .fhs_next              /* zero pixel: skip nonbg/color track */
    add     w24, w24, #1
    cmp     x10, #64
    b.ge    .fhs_next                   /* unique table full */
    mov     x13, xzr                    /* scan index */
.fhs_u:
    cmp     x13, x10
    b.ge    .fhs_add
    ldr     w14, [x9, x13, lsl #2]
    cmp     w14, w12
    b.eq    .fhs_next                   /* already tracked */
    add     x13, x13, #1
    b       .fhs_u
.fhs_add:
    str     w12, [x9, x10, lsl #2]
    add     x10, x10, #1
.fhs_next:
    add     w11, w11, #1
    cmp     w11, w25
    b.lt    .fhs_px
    str     w24, [x19]                  /* *out_nonbg */
    str     w10, [x20]                  /* *out_colors */
    mov     x0, x22                     /* return FNV hash (x86 rax) */
    ldp     x25, x26, [sp], #16
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret
    .size fb160_hash_and_stats, .-fb160_hash_and_stats

/* uint32 fb160_diff_and_copy_prev(void)  x86 src:110
 * Counts pixels differing between g_fb160_buf and g_fb160_prev (alpha masked),
 * then copies buf -> prev.  Leaf.  Returns count in w0. */
    .globl fb160_diff_and_copy_prev
fb160_diff_and_copy_prev:
    stp     x29, x30, [sp, #-16]!
    adrp    x9, g_fb160_buf
    add     x9, x9, :lo12:g_fb160_buf
    adrp    x10, g_fb160_prev
    add     x10, x10, :lo12:g_fb160_prev
    LOAD_IMM32 x15, (FB160_WIDTH * FB160_HEIGHT)   /* 19200 */
    mov     w11, wzr                    /* diff count */
    mov     w12, wzr                    /* index */
.fdp_lp:
    ldr     w13, [x9, x12, lsl #2]
    and     w13, w13, #0x00FFFFFF
    ldr     w14, [x10, x12, lsl #2]
    cmp     w13, w14
    b.eq    .fdp_same
    add     w11, w11, #1
    str     w13, [x10, x12, lsl #2]     /* copy buf -> prev */
.fdp_same:
    add     w12, w12, #1
    cmp     w12, w15
    b.lt    .fdp_lp
    mov     w0, w11
    ldp     x29, x30, [sp], #16
    ret
    .size fb160_diff_and_copy_prev, .-fb160_diff_and_copy_prev

/* void fb160_save_prev(void)  x86 src:133
 * Copies g_fb160_buf -> g_fb160_prev (alpha masked), no count.  Leaf. */
    .globl fb160_save_prev
fb160_save_prev:
    stp     x29, x30, [sp, #-16]!
    adrp    x9, g_fb160_buf
    add     x9, x9, :lo12:g_fb160_buf
    adrp    x10, g_fb160_prev
    add     x10, x10, :lo12:g_fb160_prev
    LOAD_IMM32 x15, (FB160_WIDTH * FB160_HEIGHT)
    mov     w12, wzr
.fsp_lp:
    ldr     w13, [x9, x12, lsl #2]
    and     w13, w13, #0x00FFFFFF
    str     w13, [x10, x12, lsl #2]
    add     w12, w12, #1
    cmp     w12, w15
    b.lt    .fsp_lp
    ldp     x29, x30, [sp], #16
    ret
    .size fb160_save_prev, .-fb160_save_prev

/* int read_serial_line_quiet(char *buf, int max_len)  x86 src:758
 * Polls uart_try_getc (-1 = none), skips CR, stops on LF, ignores when full,
 * NUL-terminates, returns length.  NO echo/editing -- the quiet twin of
 * console_readline (kernel.S:3910), used for eval160's uasm source lines.
 * x0 = buf, x1 = max_len -> x0 = len.  x19 = buf, x20 = max index, x21 = len
 * (32-bit ops zero-extend, so [x19, x21] is always a clean non-negative offset
 * -- no uxtb, which would truncate len > 255). */
    .globl read_serial_line_quiet
read_serial_line_quiet:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!       /* save BEFORE clobbering x21 */
    mov     x19, x0                     /* buf */
    sub     x20, x1, #1                 /* max index */
    mov     w21, wzr                    /* len */
.rsq_poll:
    bl      uart_try_getc
    cmp     w0, #-1
    b.eq    .rsq_poll                   /* no char -> keep polling */
    cmp     w0, #13                     /* CR -> skip */
    b.eq    .rsq_poll
    cmp     w0, #10                     /* LF -> done */
    b.eq    .rsq_done
    cmp     w21, w20                    /* buffer full? */
    b.hs    .rsq_poll                   /* ignore */
    strb    w0, [x19, x21]
    add     w21, w21, #1
    b       .rsq_poll
.rsq_done:
    strb    wzr, [x19, x21]             /* NUL terminate */
    mov     w0, w21
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret
    .size read_serial_line_quiet, .-read_serial_line_quiet

/* const char *skip_sp(const char *s)  x86 src:812 -- advance past spaces.
 * x0 = s -> x0 = advanced ptr.  Leaf. */
    .globl skip_sp
skip_sp:
    ldrb    w1, [x0]
    cmp     w1, #' '
    b.ne    .ssp_done
    add     x0, x0, #1
    b       skip_sp
.ssp_done:
    ret
    .size skip_sp, .-skip_sp

/* void parse_dec_adv(const char *s)  x86 src:821 -- parse decimal at [x0],
 * advance x0 past the digits, return the VALUE in x1 (0 if none).  Mirrors x86
 * where rdi is left advanced and rax holds the value: x0 = advanced pointer,
 * x1 = value.  (First draft returned the value in x0 too, clobbering the
 * advanced pointer -- the next skip_sp then dereferenced the value as an
 * address and aborted on FAR=value.) */
    .globl parse_dec_adv
parse_dec_adv:
    mov     w1, wzr                     /* value (returned in x1) */
.pda_lp:
    ldrb    w2, [x0]
    cmp     w2, #'0'
    b.lt    .pda_done
    cmp     w2, #'9'
    b.gt    .pda_done
    sub     w2, w2, #'0'
    mov     w3, #10
    mul     x1, x1, x3
    add     x1, x1, x2
    add     x0, x0, #1
    b       .pda_lp
.pda_done:
    ret                                 /* x0 = advanced ptr, x1 = value */
    .size parse_dec_adv, .-parse_dec_adv

/* int hex_val(char c)  x86 src:833 -- '0'-'9'->0-9, 'a'-'f'->10-15, 'A'-'F'->
 * 10-15, else -1.  x0 = char -> x0 = value.  Leaf. */
    .globl hex_val
hex_val:
    cmp     w0, #'0'
    b.lt    .hv_lower
    cmp     w0, #'9'
    b.gt    .hv_lower
    sub     w0, w0, #'0'
    ret
.hv_lower:
    cmp     w0, #'a'
    b.lt    .hv_upper
    cmp     w0, #'f'
    b.gt    .hv_upper
    sub     w0, w0, #'a'
    add     w0, w0, #10
    ret
.hv_upper:
    cmp     w0, #'A'
    b.lt    .hv_bad
    cmp     w0, #'F'
    b.gt    .hv_bad
    sub     w0, w0, #'A'
    add     w0, w0, #10
    ret
.hv_bad:
    mov     w0, #-1
    ret
    .size hex_val, .-hex_val

/* void eval160_command(const char *arg)  x86 src:344
 * The "eval160" shell command: parse n_frames/blit/hex-tape from arg, read uasm
 * source lines until "END", assemble into g_user_code_buf, then run n_frames
 * frame160 frames -- checkpointing FNV hashes at frames 0/15/30 and diffing
 * every frame against the previous -- and emit ONE machine-readable line
 * (EVAL_OK / EVAL_ERR / EVAL_FAULT / EVAL_TIMEOUT) for harness comparison.
 * x0 = arg (ptr right after "eval160 " in line_buf).
 * Callee-saved roles: x19 = ev_src_buf ptr, x20 = line/frame counter (x86 rbx),
 * x22 = exit code 0/1 (x86 r14d), x23 = elapsed ms (x86 r15).  x21/x24 saved
 * unused for frame symmetry. */
    .globl eval160_command
eval160_command:
    stp     x29, x30, [sp, #-16]!
    stp     x19, x20, [sp, #-16]!
    stp     x21, x22, [sp, #-16]!
    stp     x23, x24, [sp, #-16]!

    /* ---- parse n_frames (clamp 1..256, default 60) ---- */
    bl      skip_sp
    bl      parse_dec_adv               /* x0 = advanced ptr, x1 = value */
    cbnz    x1, .ev_nf_ok
    mov     x1, #60
.ev_nf_ok:
    cmp     x1, #256
    b.ls    .ev_nf_cap                  /* unsigned <= (x86 jbe) */
    mov     x1, #256
.ev_nf_cap:
    adrp    x9, ev_n_frames
    add     x9, x9, :lo12:ev_n_frames
    str     w1, [x9]

    /* ---- parse blit flag (0/1) ---- */
    bl      skip_sp
    bl      parse_dec_adv               /* x1 = blit value, x0 advanced */
    adrp    x9, ev_blit
    add     x9, x9, :lo12:ev_blit
    str     w1, [x9]

    /* ---- parse hex tape: 2 hex chars/frame -> ev_tape[0..255], default 0 ---- */
    bl      skip_sp
    adrp    x9, ev_tape
    add     x9, x9, :lo12:ev_tape       /* x9 = ev_tape base (kept intact) */
    mov     x10, x9                     /* x10 = zero cursor */
    mov     x11, x0                     /* x11 = tape source ptr */
    mov     w12, wzr                    /* byte index */
    mov     x13, #32                    /* 256 bytes = 32 qwords */
.ev_tz:
    str     xzr, [x10], #8
    subs    x13, x13, #1
    b.ne    .ev_tz
    mov     w17, #-1                    /* -1 sentinel (hex_val "invalid") */
.ev_tape_lp:
    cmp     w12, #256
    b.ge    .ev_tape_done
    ldrb    w0, [x11]
    bl      hex_val
    cmp     w0, w17
    b.eq    .ev_tape_done
    lsl     w14, w0, #4                 /* high nibble */
    ldrb    w0, [x11, #1]
    bl      hex_val
    cmp     w0, w17
    b.eq    .ev_tape_done
    orr     w0, w0, w14                 /* low | high */
    strb    w0, [x9, x12]
    add     x11, x11, #2
    add     w12, w12, #1
    b       .ev_tape_lp
.ev_tape_done:

    /* ---- signal ready, read uasm source lines until "END" ---- */
    adrp    x0, msg_ev_ready
    add     x0, x0, :lo12:msg_ev_ready
    bl      serial_write_cstr
    adrp    x19, ev_src_buf
    add     x19, x19, :lo12:ev_src_buf  /* x19 = ev_src_buf */
    mov     x20, xzr                    /* x20 = src length */
    LOAD_IMM32 x21, (ASM_SRC_MAX - 2)   /* copy cap; 32766 > 12-bit cmp imm */
.ev_rd_lp:
    adrp    x0, ev_line_buf
    add     x0, x0, :lo12:ev_line_buf
    mov     x1, #512
    bl      read_serial_line_quiet      /* x0 = len, -1 = EOF */
    cmp     x0, #-1
    b.eq    .ev_rd_done
    adrp    x9, ev_line_buf
    add     x9, x9, :lo12:ev_line_buf
    /* "END" check: ev_line_buf == "END\0" */
    ldrb    w10, [x9]
    cmp     w10, #'E'
    b.ne    .ev_not_end
    ldrb    w10, [x9, #1]
    cmp     w10, #'N'
    b.ne    .ev_not_end
    ldrb    w10, [x9, #2]
    cmp     w10, #'D'
    b.ne    .ev_not_end
    ldrb    w10, [x9, #3]
    cbnz    w10, .ev_not_end
    b       .ev_rd_done
.ev_not_end:
    /* append ev_line_buf to ev_src_buf (cap ASM_SRC_MAX-2), then '\n' */
.ev_cpy:
    ldrb    w10, [x9]
    cbz     w10, .ev_add_nl
    cmp     x20, x21                    /* full? (x21 = ASM_SRC_MAX-2) */
    b.ge    .ev_rd_lp                   /* drop the line, keep reading */
    strb    w10, [x19, x20]
    add     x20, x20, #1
    add     x9, x9, #1
    b       .ev_cpy
.ev_add_nl:
    mov     w10, #10
    strb    w10, [x19, x20]
    add     x20, x20, #1
    b       .ev_rd_lp
.ev_rd_done:
    strb    wzr, [x19, x20]             /* NUL-terminate source */

    /* ---- assemble ---- */
    mov     x0, x19                     /* src = ev_src_buf */
    mov     x1, x20                     /* len */
    adrp    x2, g_user_code_buf
    add     x2, x2, :lo12:g_user_code_buf
    LOAD_IMM32 x3, USER_CODE_MAX
    bl      uasm_assemble
    cmp     x0, #0
    b.lt    .ev_asm_err
    adrp    x9, ev_code_bytes
    add     x9, x9, :lo12:ev_code_bytes
    str     w0, [x9]

    /* ---- reset sandbox + 160x120 FB, zero stats ---- */
    bl      sandbox_reset_160
    adrp    x9, ev_h0
    add     x9, x9, :lo12:ev_h0
    /* ev_h0..ev_hlast are 4 consecutive qwords (x86 src:887-890): zero 32 bytes */
    stp     xzr, xzr, [x9]
    stp     xzr, xzr, [x9, #16]
    adrp    x9, ev_n_frames             /* not used; reload per-group below */
    /* ev_nonbg0/nonbg_last/colors/diff015/diff1530/diff30last/exit_flag:
     * x86 zeroes each individually; they are NOT contiguous, so zero via the
     * known layout -- simplest faithful approach: store 0 to each. */
    adrp    x9, ev_nonbg0
    add     x9, x9, :lo12:ev_nonbg0
    str     wzr, [x9]
    adrp    x9, ev_nonbg_last
    add     x9, x9, :lo12:ev_nonbg_last
    str     wzr, [x9]
    adrp    x9, ev_colors
    add     x9, x9, :lo12:ev_colors
    str     wzr, [x9]
    adrp    x9, ev_diff015
    add     x9, x9, :lo12:ev_diff015
    str     wzr, [x9]
    adrp    x9, ev_diff1530
    add     x9, x9, :lo12:ev_diff1530
    str     wzr, [x9]
    adrp    x9, ev_diff30last
    add     x9, x9, :lo12:ev_diff30last
    str     wzr, [x9]
    adrp    x9, ev_exit_flag
    add     x9, x9, :lo12:ev_exit_flag
    str     wzr, [x9]

    bl      timer_ns
    adrp    x9, ev_t0_ns
    add     x9, x9, :lo12:ev_t0_ns
    str     x0, [x9]

    /* ---- frame loop ---- */
    mov     x20, xzr                    /* x20 = frame f */
    mov     w22, wzr                    /* x22 = exit code (0/1) */
.ev_loop:
    adrp    x9, ev_n_frames
    add     x9, x9, :lo12:ev_n_frames
    ldr     w10, [x9]
    cmp     x20, x10
    b.ge    .ev_finish
    /* ticks_ms = floor(f * 1000 / 60) */
    mov     w0, w20
    mov     w1, #1000
    mul     w0, w0, w1
    mov     w1, #60
    udiv    w0, w0, w1                  /* ticks_ms in w0 */
    /* input_bits = ev_tape[f] */
    adrp    x9, ev_tape
    add     x9, x9, :lo12:ev_tape
    ldrb    w1, [x9, x20]
    mov     w2, #100                    /* 100 ms per-frame watchdog */
    adrp    x3, f160_res
    add     x3, x3, :lo12:f160_res
    adrp    x4, ev_tape
    add     x4, x4, :lo12:ev_tape
    bl      sandbox_run_frame160
    adrp    x8, f160_res
    add     x8, x8, :lo12:f160_res
    ldr     x9, [x8, #SBR_REASON]
    LOAD_IMM32 w10, SB_REASON_FAULT
    cmp     x9, x10
    b.eq    .ev_fault
    LOAD_IMM32 w10, SB_REASON_TIMEOUT
    cmp     x9, x10
    b.eq    .ev_timeout
    /* RAX return code: 0=present, 1=clean exit, other=ABI err */
    ldr     x9, [x8, #SBR_RAX]
    cmp     x9, #1
    b.hi    .ev_abi_err
    mov     w22, w9                     /* x22 = 0 or 1 */

    /* ---- checkpoints: frame 0 / 15 / 30 ---- */
    cbnz    x20, .ev_chk_f15
    adrp    x0, ev_nonbg0
    add     x0, x0, :lo12:ev_nonbg0
    adrp    x1, ev_colors
    add     x1, x1, :lo12:ev_colors
    bl      fb160_hash_and_stats        /* x0 = hash */
    adrp    x9, ev_h0
    add     x9, x9, :lo12:ev_h0
    str     x0, [x9]
    bl      fb160_save_prev
    b       .ev_after_snap
.ev_chk_f15:
    cmp     x20, #15
    b.ne    .ev_chk_f30
    adrp    x0, ev_tmp_nonbg
    add     x0, x0, :lo12:ev_tmp_nonbg
    adrp    x1, ev_tmp_cols
    add     x1, x1, :lo12:ev_tmp_cols
    bl      fb160_hash_and_stats
    adrp    x9, ev_h15
    add     x9, x9, :lo12:ev_h15
    str     x0, [x9]
    bl      fb160_diff_and_copy_prev
    adrp    x9, ev_diff015
    add     x9, x9, :lo12:ev_diff015
    str     w0, [x9]
    b       .ev_after_snap
.ev_chk_f30:
    cmp     x20, #30
    b.ne    .ev_after_snap
    adrp    x0, ev_tmp_nonbg
    add     x0, x0, :lo12:ev_tmp_nonbg
    adrp    x1, ev_tmp_cols
    add     x1, x1, :lo12:ev_tmp_cols
    bl      fb160_hash_and_stats
    adrp    x9, ev_h30
    add     x9, x9, :lo12:ev_h30
    str     x0, [x9]
    bl      fb160_diff_and_copy_prev
    adrp    x9, ev_diff1530
    add     x9, x9, :lo12:ev_diff1530
    str     w0, [x9]
.ev_after_snap:
    add     x20, x20, #1
    cbnz    w22, .ev_finish             /* clean exit (x86 r14d==1) */
    b       .ev_loop                    /* ev_exit_flag stays 0; set at .ev_finish */

.ev_finish:
    /* final stats + diff from last checkpoint */
    adrp    x0, ev_nonbg_last
    add     x0, x0, :lo12:ev_nonbg_last
    adrp    x1, ev_colors
    add     x1, x1, :lo12:ev_colors
    bl      fb160_hash_and_stats
    adrp    x9, ev_hlast
    add     x9, x9, :lo12:ev_hlast
    str     x0, [x9]
    bl      fb160_diff_and_copy_prev
    adrp    x9, ev_diff30last
    add     x9, x9, :lo12:ev_diff30last
    str     w0, [x9]
    /* mark exit if clean exit happened */
    cbnz    w22, .ev_mark_exit
    b       .ev_no_mark
.ev_mark_exit:
    adrp    x9, ev_exit_flag
    add     x9, x9, :lo12:ev_exit_flag
    mov     w10, #1
    str     w10, [x9]
.ev_no_mark:
    /* optional 6x blit to LFB */
    adrp    x9, ev_blit
    add     x9, x9, :lo12:ev_blit
    ldr     w10, [x9]
    cbz     w10, .ev_no_blit
    LOAD_IMM32 w0, 0x000A0E14           /* clear color; >1 insn to materialise */
    bl      fb_clear_app
    adrp    x0, g_fb160_buf
    add     x0, x0, :lo12:g_fb160_buf
    bl      fb_blit_160x120_6x
.ev_no_blit:
    bl      timer_ns
    adrp    x9, ev_t0_ns
    add     x9, x9, :lo12:ev_t0_ns
    ldr     x10, [x9]
    sub     x11, x0, x10                /* elapsed ns */
    ldr     x10, =1000000
    udiv    x11, x11, x10               /* elapsed ms */
    mov     x23, x11                    /* x23 = elapsed ms */

    /* ---- emit EVAL_OK line ---- */
    adrp    x0, s_ev_ok
    add     x0, x0, :lo12:s_ev_ok
    bl      serial_write_cstr
    adrp    x9, g_uasm_n_insns
    add     x9, x9, :lo12:g_uasm_n_insns
    ldr     w0, [x9]
    bl      serial_write_dec
    adrp    x0, s_ev_bytes
    add     x0, x0, :lo12:s_ev_bytes
    bl      serial_write_cstr
    adrp    x9, ev_code_bytes
    add     x9, x9, :lo12:ev_code_bytes
    ldr     w0, [x9]
    bl      serial_write_dec
    adrp    x0, s_ev_frames
    add     x0, x0, :lo12:s_ev_frames
    bl      serial_write_cstr
    mov     x0, x20
    bl      serial_write_dec
    adrp    x0, s_ev_exit
    add     x0, x0, :lo12:s_ev_exit
    bl      serial_write_cstr
    adrp    x9, ev_exit_flag
    add     x9, x9, :lo12:ev_exit_flag
    ldr     w0, [x9]
    bl      serial_write_dec
    adrp    x0, s_ev_h0
    add     x0, x0, :lo12:s_ev_h0
    bl      serial_write_cstr
    adrp    x9, ev_h0
    add     x9, x9, :lo12:ev_h0
    ldr     x0, [x9]
    bl      serial_write_hex64
    adrp    x0, s_ev_h15
    add     x0, x0, :lo12:s_ev_h15
    bl      serial_write_cstr
    adrp    x9, ev_h15
    add     x9, x9, :lo12:ev_h15
    ldr     x0, [x9]
    bl      serial_write_hex64
    adrp    x0, s_ev_h30
    add     x0, x0, :lo12:s_ev_h30
    bl      serial_write_cstr
    adrp    x9, ev_h30
    add     x9, x9, :lo12:ev_h30
    ldr     x0, [x9]
    bl      serial_write_hex64
    adrp    x0, s_ev_hlast
    add     x0, x0, :lo12:s_ev_hlast
    bl      serial_write_cstr
    adrp    x9, ev_hlast
    add     x9, x9, :lo12:ev_hlast
    ldr     x0, [x9]
    bl      serial_write_hex64
    adrp    x0, s_ev_nb0
    add     x0, x0, :lo12:s_ev_nb0
    bl      serial_write_cstr
    adrp    x9, ev_nonbg0
    add     x9, x9, :lo12:ev_nonbg0
    ldr     w0, [x9]
    bl      serial_write_dec
    adrp    x0, s_ev_nbl
    add     x0, x0, :lo12:s_ev_nbl
    bl      serial_write_cstr
    adrp    x9, ev_nonbg_last
    add     x9, x9, :lo12:ev_nonbg_last
    ldr     w0, [x9]
    bl      serial_write_dec
    adrp    x0, s_ev_cols
    add     x0, x0, :lo12:s_ev_cols
    bl      serial_write_cstr
    adrp    x9, ev_colors
    add     x9, x9, :lo12:ev_colors
    ldr     w0, [x9]
    bl      serial_write_dec
    adrp    x0, s_ev_d1
    add     x0, x0, :lo12:s_ev_d1
    bl      serial_write_cstr
    adrp    x9, ev_diff015
    add     x9, x9, :lo12:ev_diff015
    ldr     w0, [x9]
    bl      serial_write_dec
    adrp    x0, s_ev_d2
    add     x0, x0, :lo12:s_ev_d2
    bl      serial_write_cstr
    adrp    x9, ev_diff1530
    add     x9, x9, :lo12:ev_diff1530
    ldr     w0, [x9]
    bl      serial_write_dec
    adrp    x0, s_ev_d3
    add     x0, x0, :lo12:s_ev_d3
    bl      serial_write_cstr
    adrp    x9, ev_diff30last
    add     x9, x9, :lo12:ev_diff30last
    ldr     w0, [x9]
    bl      serial_write_dec
    adrp    x0, s_ev_ms
    add     x0, x0, :lo12:s_ev_ms
    bl      serial_write_cstr
    mov     x0, x23
    bl      serial_write_dec
    mov     w0, #10
    bl      serial_putc
    b       .ev_ret

.ev_asm_err:
    adrp    x0, msg_eval_asm
    add     x0, x0, :lo12:msg_eval_asm
    bl      serial_write_cstr
    adrp    x9, g_uasm_err_line
    add     x9, x9, :lo12:g_uasm_err_line
    ldr     w0, [x9]
    bl      serial_write_dec
    adrp    x0, msg_eval_msg
    add     x0, x0, :lo12:msg_eval_msg
    bl      serial_write_cstr
    adrp    x9, g_uasm_err_msg
    add     x9, x9, :lo12:g_uasm_err_msg
    mov     x0, x9
    bl      serial_write_cstr
    mov     w0, #10
    bl      serial_putc
    b       .ev_ret

.ev_fault:
    adrp    x0, f160_res
    add     x0, x0, :lo12:f160_res
    mov     x1, x20
    bl      print_eval_fault
    b       .ev_ret

.ev_timeout:
    adrp    x0, f160_res
    add     x0, x0, :lo12:f160_res
    mov     x1, x20
    bl      print_eval_timeout
    b       .ev_ret

.ev_abi_err:
    adrp    x0, s_ev_abi
    add     x0, x0, :lo12:s_ev_abi
    bl      serial_write_cstr
    adrp    x9, f160_res
    add     x9, x9, :lo12:f160_res
    ldr     x0, [x9, #SBR_RAX]
    bl      serial_write_dec
    adrp    x0, s_ev_frm
    add     x0, x0, :lo12:s_ev_frm
    bl      serial_write_cstr
    mov     x0, x20
    bl      serial_write_dec
    mov     w0, #10
    bl      serial_putc

.ev_ret:
    bl      ps2_flush_keys
    ldp     x23, x24, [sp], #16
    ldp     x21, x22, [sp], #16
    ldp     x19, x20, [sp], #16
    ldp     x29, x30, [sp], #16
    ret
    .size eval160_command, .-eval160_command

    .section .bss
    .balign 8
/* f160_res (x86 src:885, resb SBR_SIZE): the SandboxResult this function reports
 * through.  It is a static, not a caller-supplied buffer, so it belongs here rather
 * than in a frame slot -- print_eval_fault reads it back after run160_program
 * returns.  ev_t0_ns and ev_h0 follow it in the x86 and belong to
 * eval160_command, which is not on this path yet. */
    .globl f160_res
f160_res:
    .space SBR_SIZE

    .balign 8
/* m121: eval160_command state (x86 src/frame160.asm:886-908).  ev_h0/ev_h15/
 * ev_h30/ev_hlast kept CONSECUTIVE so eval160_command zeroes all four with two
 * stp pairs (x86 zeroes them individually). */
ev_t0_ns:        .space 8
ev_h0:           .space 8
ev_h15:          .space 8
ev_h30:          .space 8
ev_hlast:        .space 8
ev_n_frames:     .space 4
ev_blit:         .space 4
ev_code_bytes:   .space 4
ev_nonbg0:       .space 4
ev_nonbg_last:   .space 4
ev_colors:       .space 4
ev_diff015:      .space 4
ev_diff1530:     .space 4
ev_diff30last:   .space 4
ev_exit_flag:    .space 4
ev_tmp_nonbg:    .space 4
ev_tmp_cols:     .space 4
    .balign 4
uniq_colors:     .space 256             /* 64 x uint32 */
ev_tape:         .space 256
ev_line_buf:     .space 512
ev_src_buf:      .space ASM_SRC_MAX
    .balign 8
g_fb160_prev:    .space FB160_BYTES

/* m141: frame160 HUD status messages + HUD scratch buffer (x86
 * src/frame160.asm:876-881, kernel.asm:1212-1214,1337).  Serial-printed at the
 * matching eval points so the ARM64 demos carry the same HUD status the x86
 * draws on the framebuffer; hud_buf is the 256-byte HUD line scratch. */
    .section .rodata
    .balign 4
hud_run160:   .asciz "RUNNING [Ring 3 | 160x120 -> 6x 960x720] | 5-primitive bare ABI | ESC/Q = abort\n"
hud_ok160:    .asciz "FRAME160 EXIT OK -> kernel alive, shell ready\n"
hud_abort160: .asciz "FRAME160 ABORT (ESC/Q) -> kernel alive, shell ready\n"
hud_abi160:   .asciz "FRAME160 ABI ERR (eax not 0 or 1) -> caught, kernel alive\n"
hud_flt160:   .asciz "FRAME160 FAULT (#PF/#UD/#DE) -> last good frame preserved, see serial!\n"
hud_to160:    .asciz "FRAME160 TIMEOUT (>150 ms/frame) -> preempted, kernel alive!\n"

    .section .bss
    .balign 16
hud_buf:      .space 256
