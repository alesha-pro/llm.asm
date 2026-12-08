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
