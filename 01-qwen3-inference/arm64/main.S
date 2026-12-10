/*
 * main.S — arm64 port of 01-qwen3-inference/main.asm
 * Pure AArch64 Linux ELF entrypoint (_start), CLI & generation loop.
 * Zero libc, zero libm, zero dynamic libraries.
 *
 * Static aarch64 LD link.  x0 = argc at _start, argv at [sp+8].
 */
    .include "constants.inc"

    .extern g_ctx, g_model_err, model_init, model_free, transformer_forward
    .extern cpu_check_dotprod, g_has_dotprod
    .extern sys_openat_wr, sys_close, sys_write_all, sys_clock_ns, sys_exit_group
    .extern str_len, str_eq, parse_u64, parse_f32
    .extern write_cstr, write_u64, write_f64_2dp
    .extern argmax_f32, sample_top_p
    .extern tp_init, tp_shutdown
    .extern tok_build_chat_prompt, tok_write_stdout

/* run_tokens frame */
    .set RT_UNFED,  80
    .set RT_FRAME,  96

    .macro adrl reg, sym
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
    .endm

/* str_eq(x0=arg, &\sym) — jump to \tgt when NOT equal */
    .macro seq sym, tgt
    adrl    x1, \sym
    bl      str_eq
    cbz     w0, \tgt
    .endm

/* void write_cstr2(&str) helper-style macro */
    .macro wcstr2 sym
    mov     x0, #2
    adrl    x1, \sym
    bl      write_cstr
    .endm

    .text

    .globl _start

_start:
    /* m160: cache the runtime dotprod capability.  x0 = _start sp (cpu_check
     * walks argv/envp/auxv from it); done before x19/x20 are set so the
     * clobbered x0-x7 don't matter.  Flag 0 = sshll, 1 = SDOT. */
    mov     x0, sp
    bl      cpu_check_dotprod
    adrl    x9, g_has_dotprod
    str     w0, [x9]

    /* ABI: [sp]=argc, [sp+8]=argv, envp after NULL.  (Do NOT trust x0:
     * qemu-user leaves it 0; a real kernel sets it to argc.) */
    ldr     x19, [sp]                       /* argc */
    add     x20, sp, #8                     /* argv */

.if ISA_DOTPROD
    /* wave 3i: runtime ISA gate — this v82+ build compiles the SDOT q8
     * dot path; on an A72-class CPU (no FEAT_DotProd) fail with the
     * shared diagnostic + exit 4 instead of SIGILLing on the first SDOT. */
    mov     x0, sp
    bl      cpu_check_dotprod
    cbnz    w0, 1f
    mov     x0, #2                          /* fd = stderr */
    adrp    x1, msg_nodp
    add     x1, x1, :lo12:msg_nodp
    adrp    x2, msg_nodp_len
    ldr     w2, [x2, :lo12:msg_nodp_len]
    mov     x8, #64
    svc     #0
    mov     x0, #4
    mov     x8, #94
    svc     #0
1:
.endif

.if ISA_SVE
    /* wave-10: runtime SVE gate — this v88 build compiles the SVE q8
     * matmul path (matmul.S .if ISA_SVE); on a non-SVE CPU fail with the
     * shared diagnostic + exit 4 instead of SIGILLing on the first SVE
     * instruction.  HWCAP_SVE = AT_HWCAP bit 22. */
    mov     x0, sp
    bl      cpu_check_sve
    cbnz    w0, 1f
    mov     x0, #2                          /* fd = stderr */
    adrp    x1, msg_nosve
    add     x1, x1, :lo12:msg_nosve
    adrp    x2, msg_nosve_len
    ldr     w2, [x2, :lo12:msg_nosve_len]
    mov     x8, #64
    svc     #0
    mov     x0, #4
    mov     x8, #94
    svc     #0
1:
.endif

    /* ---- default CLI options (.bss starts zeroed; set the non-zero ones) ---- */
    adrl    x8, opt_prompt
    adrl    x9, def_prompt
    str     x9, [x8]
    adrl    x8, opt_max_tok
    mov     x9, #128
    str     x9, [x8]
    adrl    x8, opt_ctx_len                 /* opt_threads stays 0 = auto */
    mov     x9, #2048
    str     x9, [x8]
    adrl    x8, opt_rng
    mov     x9, #42
    str     x9, [x8]
    adrl    x8, opt_topp
    ldr     w9, =0x3F733333                 /* 0.95f */
    str     w9, [x8]                        /* opt_temp stays 0.0f = greedy */

    /* ---- argv[1..argc-1] ---- */
    mov     x21, #1
.m_arg:
    cmp     x21, x19
    b.ge    .m_args_done
    ldr     x22, [x20, x21, lsl #3]         /* arg */

    mov     x0, x22
    seq     flg_m, .m_chk_p
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .m_usage
    ldr     x8, [x20, x21, lsl #3]
    adrl    x9, opt_model
    str     x8, [x9]
    b       .m_next

.m_chk_p:
    mov     x0, x22
    seq     flg_p, .m_chk_n
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .m_usage
    ldr     x8, [x20, x21, lsl #3]
    adrl    x9, opt_prompt
    str     x8, [x9]
    adrl    x9, opt_has_prompt
    mov     w8, #1
    str     w8, [x9]
    b       .m_next

.m_chk_n:
    mov     x0, x22
    seq     flg_n, .m_chk_t
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .m_usage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_u64
    mov     x9, #MAX_GEN_TOKENS
    cmp     x0, x9
    csel    x0, x9, x0, hi
    adrl    x9, opt_max_tok
    str     x0, [x9]
    b       .m_next

.m_chk_t:
    mov     x0, x22
    seq     flg_t, .m_chk_c
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .m_usage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_u64
    adrl    x9, opt_threads
    str     x0, [x9]
    b       .m_next

.m_chk_c:
    mov     x0, x22
    seq     flg_c, .m_chk_think
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .m_usage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_u64
    adrl    x9, opt_ctx_len
    str     x0, [x9]
    b       .m_next

.m_chk_think:
    mov     x0, x22
    seq     flg_think, .m_chk_raw
    adrl    x8, opt_think
    mov     w9, #1
    str     w9, [x8]
    b       .m_next

.m_chk_raw:
    mov     x0, x22
    seq     flg_raw, .m_chk_tokens
    adrl    x8, opt_raw
    mov     w9, #1
    str     w9, [x8]
    b       .m_next

.m_chk_tokens:
    mov     x0, x22
    seq     flg_tokens, .m_chk_temp
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .m_usage
    ldr     x8, [x20, x21, lsl #3]
    adrl    x9, opt_tokens_csv
    str     x8, [x9]
    b       .m_next

.m_chk_temp:
    mov     x0, x22
    seq     flg_temp, .m_chk_topp
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .m_usage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_f32
    adrl    x9, opt_temp
    str     s0, [x9]
    b       .m_next

.m_chk_topp:
    mov     x0, x22
    seq     flg_topp, .m_chk_seed
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .m_usage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_f32
    adrl    x9, opt_topp
    str     s0, [x9]
    b       .m_next

.m_chk_seed:
    mov     x0, x22
    seq     flg_seed, .m_chk_dump
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .m_usage
    ldr     x0, [x20, x21, lsl #3]
    bl      parse_u64
    cbnz    x0, .m_seed
    mov     x0, #1                          /* xorshift64* state != 0 */
.m_seed:
    adrl    x9, opt_rng
    str     x0, [x9]
    b       .m_next

.m_chk_dump:
    mov     x0, x22
    seq     flg_dump, .m_chk_ptoks
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .m_usage
    ldr     x8, [x20, x21, lsl #3]
    adrl    x9, opt_dump_logits
    str     x8, [x9]
    b       .m_next

.m_chk_ptoks:
    mov     x0, x22
    seq     flg_ptoks, .m_chk_chat
    adrl    x8, opt_print_toks
    mov     w9, #1
    str     w9, [x8]
    b       .m_next

.m_chk_chat:
    mov     x0, x22
    seq     flg_chat, .m_chk_help
    adrl    x8, opt_chat
    mov     w9, #1
    str     w9, [x8]
    b       .m_next

.m_chk_help:
    mov     x0, x22
    seq     flg_h, .m_chk_help2
    b       .m_usage
.m_chk_help2:
    mov     x0, x22
    seq     flg_help, .m_next
    b       .m_usage

.m_next:
    add     x21, x21, #1
    b       .m_arg

.m_args_done:
    adrl    x8, opt_model
    ldr     x0, [x8]
    cbz     x0, .m_usage
    adrl    x8, opt_ctx_len
    ldr     x1, [x8]
    bl      model_init
    cmp     x0, #0
    b.lt    .m_err_model
    adrl    x8, opt_threads
    ldr     x0, [x8]
    bl      tp_init
    adrl    x8, opt_threads
    str     x0, [x8]

    adrl    x23, g_ctx
    adrl    x8, opt_chat
    ldr     w9, [x8]
    cbnz    w9, .m_enter_chat

    /* ============ SINGLE-SHOT MODE ============ */
    adrl    x8, opt_tokens_csv
    ldr     x8, [x8]
    cbnz    x8, .m_csv

    adrl    x0, opt_prompt
    ldr     x0, [x0]
    ldr     x1, [x23, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    adrl    x8, opt_raw
    ldr     w3, [x8]
    adrl    x8, opt_think
    ldr     w4, [x8]
    bl      tok_build_chat_prompt
    mov     x24, x0                         /* n_prompt */
    b       .m_have_prompt

.m_csv:
    mov     x1, x8                          /* csv ptr */
    ldr     x0, [x23, #CTX_BUF_PROMPT]
    mov     x24, xzr
.m_csv_lp:
    ldrb    w9, [x1]
    cbz     w9, .m_have_prompt
    cmp     x24, #MAX_PROMPT_TOKENS
    b.ge    .m_have_prompt
    mov     x10, xzr
.m_csv_num:
    ldrb    w9, [x1]
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    .m_csv_sep
    mov     x12, #10
    madd    x10, x10, x12, x9
    add     x1, x1, #1
    b       .m_csv_num
.m_csv_sep:
    str     w10, [x0, x24, lsl #2]
    add     x24, x24, #1
    ldrb    w9, [x1]
    cmp     w9, #','
    b.ne    .m_csv_chkend
    add     x1, x1, #1
    b       .m_csv_lp
.m_csv_chkend:
    cbz     w9, .m_have_prompt
    add     x1, x1, #1
    b       .m_csv_lp

.m_have_prompt:
    cbz     x24, .m_err_prompt
    mov     x0, x24
    bl      run_tokens
    b       .m_shutdown

    /* ============ INTERACTIVE CHAT MODE ============ */
.m_enter_chat:
    wcstr2  msg_chat_help
    adrl    x8, opt_has_prompt
    ldr     w9, [x8]
    cbz     w9, .m_chat_loop
    adrl    x0, opt_prompt
    ldr     x0, [x0]
    ldr     x1, [x23, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    adrl    x8, opt_raw
    ldr     w3, [x8]
    adrl    x8, opt_think
    ldr     w4, [x8]
    bl      tok_build_chat_prompt
    cbz     x0, .m_chat_loop
    bl      run_tokens

.m_chat_loop:
    wcstr2  msg_chat_prompt
    adrl    x0, g_line_buf
    mov     x1, #4096
    bl      read_stdin_line
    cmp     x0, #0
    b.lt    .m_shutdown

    adrl    x24, g_line_buf                 /* trim leading ws */
.m_trim_lead:
    ldrb    w9, [x24]
    cmp     w9, #' '
    b.eq    .m_adv_lead
    cmp     w9, #9
    b.eq    .m_adv_lead
    b       .m_trim_tail
.m_adv_lead:
    add     x24, x24, #1
    b       .m_trim_lead

.m_trim_tail:
    mov     x0, x24
    bl      str_len
    cbz     x0, .m_chat_loop                /* empty line */
    add     x10, x24, x0
    sub     x10, x10, #1
.m_tt_lp:
    cmp     x10, x24
    b.lo    .m_cmds
    ldrb    w9, [x10]
    cmp     w9, #' '
    b.eq    .m_tt_chop
    cmp     w9, #9
    b.eq    .m_tt_chop
    b       .m_cmds
.m_tt_chop:
    strb    wzr, [x10]
    sub     x10, x10, #1
    b       .m_tt_lp

.m_cmds:
    mov     x0, x24
    seq     cmd_quit, .m_c1
    b       .m_shutdown
.m_c1:
    mov     x0, x24
    seq     cmd_exit_slash, .m_c2
    b       .m_shutdown
.m_c2:
    mov     x0, x24
    seq     cmd_exit, .m_c3
    b       .m_shutdown
.m_c3:
    mov     x0, x24
    seq     cmd_clear, .m_c4
    b       .m_do_clear
.m_c4:
    mov     x0, x24
    seq     cmd_new, .m_c5
    b       .m_do_clear
.m_c5:
    mov     x0, x24
    seq     cmd_reset, .m_c6
    b       .m_do_clear
.m_c6:
    mov     x0, x24
    seq     cmd_think, .m_c7
    adrl    x8, opt_think
    mov     w9, #1
    str     w9, [x8]
    wcstr2  msg_think_on
    b       .m_chat_loop
.m_c7:
    mov     x0, x24
    seq     cmd_nothink, .m_chat_infer
    adrl    x8, opt_think
    str     wzr, [x8]
    wcstr2  msg_think_off
    b       .m_chat_loop

.m_do_clear:
    adrl    x8, g_chat_pos
    str     xzr, [x8]
    wcstr2  msg_chat_cleared
    mov     x0, #2
    ldr     x1, [x23, #CTX_MAX_SEQ]
    bl      write_u64
    wcstr2  msg_close_nl
    b       .m_chat_loop

.m_chat_infer:
    mov     x0, x24
    ldr     x1, [x23, #CTX_BUF_PROMPT]
    mov     x2, #MAX_PROMPT_TOKENS
    adrl    x8, opt_raw
    ldr     w3, [x8]
    adrl    x8, opt_think
    ldr     w4, [x8]
    bl      tok_build_chat_prompt
    cbz     x0, .m_chat_loop
    bl      run_tokens
    b       .m_chat_loop

.m_shutdown:
    bl      tp_shutdown
    bl      model_free
    mov     x0, xzr
    bl      sys_exit_group

.m_usage:
    wcstr2  msg_usage
    mov     x0, #1
    bl      sys_exit_group

.m_err_model:
    cmp     x0, #-5
    b.ne    .m_err_model_generic
    adrl    x9, g_model_err
    ldr     x1, [x9]
    mov     x0, #2
    bl      write_cstr
    mov     x0, #2
    bl      sys_exit_group
.m_err_model_generic:
    wcstr2  msg_err_model
    mov     x0, #2
    bl      sys_exit_group

.m_err_prompt:
    wcstr2  msg_err_prompt
    mov     x0, #3
    bl      sys_exit_group

/* ======================================================================
 * void run_tokens(uint64 n_prompt x0)
 * prefill (from g_chat_pos) + streaming decode + optional KV-cache close
 * ====================================================================== */
run_tokens:
    stp     x19, x20, [sp, #-RT_FRAME]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x29, x30, [sp, #64]
    mov     x19, x0                         /* n_prompt */
    adrl    x20, g_ctx

    /* chat-mode KV bounds check */
    adrl    x8, opt_chat
    ldr     w9, [x8]
    cbz     w9, .rt_room
    adrl    x8, g_chat_pos
    ldr     x9, [x8]
    cbz     x9, .rt_room
    ldr     x10, [x20, #CTX_MAX_SEQ]
    add     x11, x9, x19
    add     x11, x11, #64
    cmp     x11, x10
    b.cc    .rt_room
    str     xzr, [x8]
    wcstr2  msg_ctx_full
.rt_room:
    ldr     x10, [x20, #CTX_MAX_SEQ]
    cmp     x19, x10
    b.ls    .rt_lenok
    mov     x19, x10
.rt_lenok:
    adrl    x8, opt_print_toks
    ldr     w9, [x8]
    cbz     w9, .rt_prefill
    wcstr2  msg_ptoks
    ldr     x0, [x20, #CTX_BUF_PROMPT]
    mov     x1, x19
    bl      write_tok_csv_stderr

    /* ---- PREFILL ---- */
.rt_prefill:
    bl      sys_clock_ns
    adrl    x8, tm_prefill_start
    str     x0, [x8]
    adrl    x8, g_chat_pos
    ldr     x22, [x8]                       /* pos */
    mov     x21, xzr                        /* i */
    ldr     x23, [x20, #CTX_BUF_PROMPT]
.rt_pf:
    cmp     x21, x19
    b.ge    .rt_pfd
    ldr     w0, [x23, x21, lsl #2]
    mov     x1, x22
    add     x9, x21, #1
    cmp     x9, x19
    cset    w2, eq                          /* compute_logits on last prompt tok */
    bl      transformer_forward
    add     x21, x21, #1
    add     x22, x22, #1
    b       .rt_pf
.rt_pfd:
    bl      sys_clock_ns
    adrl    x8, tm_prefill_end
    str     x0, [x8]

    adrl    x8, opt_dump_logits
    ldr     x0, [x8]
    cbz     x0, .rt_s1
    bl      sys_openat_wr
    cmp     x0, #0
    b.lt    .rt_s1
    mov     x26, x0
    ldr     x1, [x20, #CTX_BUF_LOGITS]
    ldr     x2, [x20, #CTX_VOCAB_SIZE]
    lsl     x2, x2, #2
    bl      sys_write_all
    mov     x0, x26
    bl      sys_close

.rt_s1:
    bl      pick_next_token
    mov     x23, x0                         /* next_tok */

    /* ---- DECODE ---- */
    bl      sys_clock_ns
    adrl    x8, tm_decode_start
    str     x0, [x8]
    str     wzr, [sp, #RT_UNFED]
    mov     x24, xzr                        /* n_gen */
    adrl    x8, opt_max_tok
    ldr     x21, [x8]
.rt_dec:
    cmp     x24, x21
    b.ge    .rt_dd
    ldr     x9, [x20, #CTX_EOS_1]
    cmp     x23, x9
    b.eq    .rt_dd
    ldr     x9, [x20, #CTX_EOS_2]
    cmp     x23, x9
    b.eq    .rt_dd

    ldr     x9, [x20, #CTX_BUF_GEN]
    str     w23, [x9, x24, lsl #2]
    add     x24, x24, #1
    mov     x0, x23
    bl      tok_write_stdout

    cmp     x24, x21
    b.ge    .rt_du
    ldr     x9, [x20, #CTX_MAX_SEQ]
    cmp     x22, x9
    b.hs    .rt_dd
    mov     x0, x23
    mov     x1, x22
    mov     w2, #1
    bl      transformer_forward
    add     x22, x22, #1
    bl      pick_next_token
    mov     x23, x0
    b       .rt_dec
.rt_du:
    mov     w9, #1
    str     w9, [sp, #RT_UNFED]
.rt_dd:
    bl      sys_clock_ns
    adrl    x8, tm_decode_end
    str     x0, [x8]

    mov     x0, #1
    adrl    x1, msg_nl
    mov     x2, #1
    bl      sys_write_all

    /* chat: close assistant turn in KV-cache */
    adrl    x8, opt_chat
    ldr     w9, [x8]
    cbz     w9, .rt_after
    ldr     w9, [sp, #RT_UNFED]
    cbz     w9, .rt_eot
    ldr     x9, [x20, #CTX_MAX_SEQ]
    cmp     x22, x9
    b.hs    .rt_save
    mov     x0, x23
    mov     x1, x22
    mov     x2, xzr
    bl      transformer_forward
    add     x22, x22, #1
.rt_eot:
    adrl    x8, opt_raw
    ldr     w9, [x8]
    cbnz    w9, .rt_save
    ldr     x9, [x20, #CTX_MAX_SEQ]
    add     x10, x22, #2
    cmp     x10, x9
    b.hs    .rt_save
    ldr     w0, =TOK_IM_END
    mov     x1, x22
    mov     x2, xzr
    bl      transformer_forward
    add     x22, x22, #1
    mov     w0, #TOK_NL
    mov     x1, x22
    mov     x2, xzr
    bl      transformer_forward
    add     x22, x22, #1
.rt_save:
    adrl    x8, g_chat_pos
    str     x22, [x8]

.rt_after:
    adrl    x8, opt_print_toks
    ldr     w9, [x8]
    cbz     w9, .rt_stats
    wcstr2  msg_gtoks
    ldr     x0, [x20, #CTX_BUF_GEN]
    mov     x1, x24
    bl      write_tok_csv_stderr

    /* ---- stats ---- */
.rt_stats:
    wcstr2  msg_prefill
    mov     x0, #2
    mov     x1, x19
    bl      write_u64
    wcstr2  msg_in
    adrl    x8, tm_prefill_end
    ldr     x9, [x8]
    adrl    x8, tm_prefill_start
    ldr     x10, [x8]
    sub     x25, x9, x10                    /* dt_ns */
    cbnz    x25, .rt_pfnz
    mov     x25, #1
.rt_pfnz:
    scvtf   d0, x25
    adrl    x8, tm_tmp
    str     d0, [x8]
    adrl    x8, d_1e6
    ldr     d1, [x8]
    fdiv    d0, d0, d1                      /* ms */
    mov     x0, #2
    bl      write_f64_2dp
    wcstr2  msg_ms_open
    scvtf   d0, x19
    adrl    x8, d_1e9
    ldr     d1, [x8]
    fmul    d0, d0, d1
    adrl    x8, tm_tmp
    ldr     d1, [x8]
    fdiv    d0, d0, d1                      /* tok/s */
    mov     x0, #2
    bl      write_f64_2dp
    wcstr2  msg_tps_end

    wcstr2  msg_decode
    mov     x0, #2
    mov     x1, x24
    bl      write_u64
    wcstr2  msg_in
    adrl    x8, tm_decode_end
    ldr     x9, [x8]
    adrl    x8, tm_decode_start
    ldr     x10, [x8]
    sub     x25, x9, x10
    cbnz    x25, .rt_decnz
    mov     x25, #1
.rt_decnz:
    scvtf   d0, x25
    adrl    x8, tm_tmp
    str     d0, [x8]
    adrl    x8, d_1e6
    ldr     d1, [x8]
    fdiv    d0, d0, d1
    mov     x0, #2
    bl      write_f64_2dp
    wcstr2  msg_ms_open
    mov     x9, x24
    cmp     x9, #1
    b.ls    .rt_dcntok
    sub     x9, x9, #1                      /* exact decode forward passes */
.rt_dcntok:
    scvtf   d0, x9
    adrl    x8, d_1e9
    ldr     d1, [x8]
    fmul    d0, d0, d1
    adrl    x8, tm_tmp
    ldr     d1, [x8]
    fdiv    d0, d0, d1
    mov     x0, #2
    bl      write_f64_2dp
    wcstr2  msg_tps_thr
    mov     x0, #2
    adrl    x8, opt_threads
    ldr     x1, [x8]
    bl      write_u64

    adrl    x8, opt_chat
    ldr     w9, [x8]
    cbz     w9, .rt_close1
    wcstr2  msg_ctx_lbl
    mov     x0, #2
    mov     x1, x22
    bl      write_u64
    wcstr2  msg_slash
    mov     x0, #2
    ldr     x1, [x20, #CTX_MAX_SEQ]
    bl      write_u64
    mov     x0, #2
    adrl    x1, msg_nl
    mov     x2, #1
    bl      sys_write_all
    b       .rt_done
.rt_close1:
    wcstr2  msg_close_nl
.rt_done:
    ldp     x29, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #RT_FRAME
    ret

/* ======================================================================
 * int64 read_stdin_line(char *buf x0, uint64 max_len x1)
 * Raw SYS_read(0,..) line reader; len >= 0, -1 on EOF with empty line.
 * Skips '\r', stops at '\n', truncates at max_len-1.
 * ====================================================================== */
read_stdin_line:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    mov     x19, x0
    sub     x21, x1, #1
    mov     x20, xzr
.rl_lp:
    mov     x0, xzr                         /* stdin */
    mov     x1, sp
    mov     x2, #1
    mov     x8, #SYS_read
    svc     #0
    cmp     x0, #-4                         /* EINTR */
    b.eq    .rl_lp
    cmp     x0, #0
    b.le    .rl_eof
    ldrb    w9, [sp]
    cmp     w9, #10
    b.eq    .rl_done
    cmp     w9, #13
    b.eq    .rl_lp
    cmp     x20, x21
    b.hs    .rl_lp
    strb    w9, [x19, x20]
    add     x20, x20, #1
    b       .rl_lp
.rl_eof:
    cbnz    x20, .rl_done
    ldr     x0, =-1
    b       .rl_ret
.rl_done:
    add     x9, x19, x20
    strb    wzr, [x9]
    mov     x0, x20
.rl_ret:
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* ======================================================================
 * uint64 pick_next_token(void) — greedy argmax when opt_temp <= 0, else
 * temperature + top-p sampling.
 * ====================================================================== */
pick_next_token:
    adrl    x9, g_ctx
    adrl    x8, opt_temp
    ldr     s0, [x8]
    fcmp    s0, #0.0
    b.gt    .pn_sample
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_VOCAB_SIZE]
    b       argmax_f32
.pn_sample:
    ldr     x0, [x9, #CTX_BUF_LOGITS]
    ldr     x1, [x9, #CTX_BUF_PROBS]
    ldr     x2, [x9, #CTX_VOCAB_SIZE]
    adrl    x8, opt_topp
    ldr     s1, [x8]
    adrl    x3, opt_rng
    b       sample_top_p

/* ======================================================================
 * void write_tok_csv_stderr(const uint32 *toks x0, uint64 count x1)
 * ====================================================================== */
write_tok_csv_stderr:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x29, [sp, #16]
    stp     x30, xzr, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, xzr
.wtc_lp:
    cmp     x21, x20
    b.ge    .wtc_done
    cbz     x21, .wtc_num
    mov     x0, #2
    adrl    x1, msg_comma
    mov     x2, #1
    bl      sys_write_all
.wtc_num:
    mov     x0, #2
    ldr     w1, [x19, x21, lsl #2]
    bl      write_u64
    add     x21, x21, #1
    b       .wtc_lp
.wtc_done:
    mov     x0, #2
    adrl    x1, msg_nl
    mov     x2, #1
    bl      sys_write_all
    ldp     x30, xzr, [sp, #32]
    ldp     x21, x29, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

/* ====================================================================== */
    .section .rodata
    .balign 8
d_1e6:
    .double 1000000.0
d_1e9:
    .double 1000000000.0

flg_m:      .asciz "-m"
flg_p:      .asciz "-p"
flg_n:      .asciz "-n"
flg_t:      .asciz "-t"
flg_c:      .asciz "-c"
flg_think:  .asciz "--think"
flg_raw:    .asciz "--raw"
flg_tokens: .asciz "--tokens"
flg_temp:   .asciz "--temp"
flg_topp:   .asciz "--topp"
flg_seed:   .asciz "--seed"
flg_dump:   .asciz "--dump-logits"
flg_ptoks:  .asciz "--print-tokens"
flg_chat:   .asciz "--chat"
flg_h:      .asciz "-h"
flg_help:   .asciz "--help"

cmd_quit:       .asciz "/quit"
cmd_exit_slash: .asciz "/exit"
cmd_exit:       .asciz "exit"
cmd_clear:      .asciz "/clear"
cmd_new:        .asciz "/new"
cmd_reset:      .asciz "/reset"
cmd_think:      .asciz "/think"
cmd_nothink:    .asciz "/nothink"

def_prompt:     .asciz "Hello!"
msg_nl:         .byte 10
msg_comma:      .ascii ","
msg_slash:      .asciz "/"
msg_ptoks:      .asciz "PROMPT_TOKENS:"
msg_gtoks:      .asciz "GEN_TOKENS:"
msg_prefill:    .asciz "[asm-llm] prefill: "
msg_decode:     .asciz "[asm-llm] decode : "
msg_in:         .asciz " tok in "
msg_ms_open:    .asciz " ms ("
msg_tps_end:    .asciz " tok/s)\n"
msg_tps_thr:    .asciz " tok/s, threads="
msg_ctx_lbl:    .asciz ") ctx="
msg_close_nl:   .asciz ")\n"
msg_chat_help:  .asciz "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)\n"
msg_chat_prompt: .asciz "\nasm-llm> "
msg_chat_cleared: .asciz "[chat] history cleared (ctx=0/"
msg_ctx_full:   .asciz "[chat] context full, resetting KV-cache\n"
msg_think_on:   .asciz "[mode] think=1\n"
msg_think_off:  .asciz "[mode] think=0\n"
msg_err_model:  .asciz "error: failed to load .asmbin model\n"
msg_err_prompt: .asciz "error: empty prompt\n"
msg_usage:
    .asciz "asm-llm (pure arm64 AArch64 NEON Qwen3-0.6B Q8_0, zero libc)\n"
    .asciz "Usage: asm-llm -m <model.asmbin> [options]\n"
    .asciz "  -m <path>            Path to .asmbin model (required)\n"
    .asciz "  -p <prompt>          Prompt text (default: Hello!)\n"
    .asciz "  -n <max_tokens>      Max generated tokens (default: 128)\n"
    .asciz "  -t <threads>         Thread count (default: auto)\n"
    .asciz "  -c <ctx_len>         Max context / KV cache length (default: 2048)\n"
    .asciz "  --chat               Interactive multi-turn chat (preserves KV-cache)\n"
    .asciz "  --think              Enable Qwen3 <|im_start|> reasoning mode\n"
    .asciz "  --raw                Do not wrap prompt in Qwen3 chat template\n"
    .asciz "  --tokens <csv>       Pass exact comma-separated token IDs\n"
    .asciz "  --temp <float>       Temperature (0.0 = greedy, default: 0.0)\n"
    .asciz "  --topp <float>       Top-p threshold when temp > 0 (default: 0.95)\n"
    .asciz "  --seed <uint>        PRNG seed for sampling (default: 42)\n"
    .asciz "  --dump-logits <path> Dump float32 prefill logits to file\n"
    .asciz "  --print-tokens       Print prompt & generated token IDs to stderr\n\0"

    .section .bss
    .balign 8
opt_model:        .space 8
opt_prompt:       .space 8
opt_max_tok:      .space 8
opt_threads:      .space 8
opt_ctx_len:      .space 8
opt_tokens_csv:   .space 8
opt_dump_logits:  .space 8
opt_rng:          .space 8
g_chat_pos:       .space 8
opt_temp:         .space 4
opt_topp:         .space 4
opt_think:        .space 4
opt_raw:          .space 4
opt_chat:         .space 4
opt_has_prompt:   .space 4
opt_print_toks:   .space 4
tm_prefill_start: .space 8
tm_prefill_end:   .space 8
tm_decode_start:  .space 8
tm_decode_end:    .space 8
tm_tmp:           .space 8
g_line_buf:       .space 4096
