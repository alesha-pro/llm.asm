/* ============================================================================
 * main.S — Phase 3 trainer CLI, AArch64 port of main.asm (zero libc).
 *
 * _start gets argc in x0 / argv in x1; we switch to a private 512 KiB stack.
 * Cross-bl values only ever sit in x19-x28 (the wave-3a ip0/ip1 lesson):
 *   x19=&g_trn  x20=argv  x21=argc  x26=&opt block  x28=current arg ptr
 *   main loop: x22=step x23=step1 x24=do_eval x25=do_log
 * TUI entry points are in tui.o (tui.S — wave-11 port of tui.asm).
 * ============================================================================ */

    .include "trainer_constants.S"

    .set STAT_SIZE,     160
    .set STAT_ST_SIZE,  48

    .extern tp_init, tp_shutdown
    .extern gpt_init_layout, gpt_init_weights, gpt_free
    .extern gpt_forward, gpt_backward, gpt_adamw_step, gpt_sample
    .extern compute_lr, rng_next_u64
    .extern sys_openat_ro, sys_openat_wr, sys_close, sys_fstat
    .extern sys_mmap_file, sys_mmap_anon, sys_munmap, sys_write_all
    .extern sys_clock_ns, sys_exit_group
    .extern str_eq, parse_u64, parse_f32
    .extern write_cstr, write_u64, write_f64_2dp

/* opt block field map (flat .bss record anchored at opt_data / x26) */
    .set O_DATA, 0
    .set O_SAVE, 8
    .set O_LOAD, 16
    .set O_DUMP, 24
    .set O_PROMPT, 32
    .set O_THREADS, 40
    .set O_EEVERY, 48
    .set O_EBATCH, 56
    .set O_LOGEVERY, 64
    .set O_SEVERY, 72
    .set O_STOK, 80
    .set O_SEED, 88
    .set O_TUIMODE, 96
    .set O_TUIACT, 104
    .set O_TEMP, 112
    .set O_TOPP, 116
    .set O_CURLR, 120
    .set O_VALTMP, 124
    .set O_TMSTART, 128
    .set O_STEPST, 136
    .set O_STEPEN, 144
    .set O_TMEND, 152
    .set O_TMTMP, 160
    .set O_SIZE, 168

    .text
    .globl _start
_start:
    /* arm64 Linux passes argc/argv on the initial stack, not in x0/x1 */
    ldr     x21, [sp]                   /* argc */
    add     x20, sp, #8                 /* argv */
    adrp    x8, s_mstack
    add     sp, x8, :lo12:s_mstack
    add     sp, sp, #524288
    sub     sp, sp, #32                 /* [sp] = argv index */
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    adrp    x26, opt_data
    add     x26, x26, :lo12:opt_data

    mov     x0, #192
    str     x0, [x19, #TRN_DIM]
    mov     x0, #6
    str     x0, [x19, #TRN_LAYERS]
    str     x0, [x19, #TRN_HEADS]
    mov     x0, #512
    str     x0, [x19, #TRN_HIDDEN]
    mov     x0, #128
    str     x0, [x19, #TRN_SEQ]
    mov     x0, #16
    str     x0, [x19, #TRN_BATCH]
    mov     x0, #1500
    str     x0, [x19, #TRN_STEPS]
    mvn     x0, xzr
    str     x0, [x19, #TRN_WARMUP]
    str     xzr, [x19, #TRN_SAMPLE_ONLY]
    mov     x0, #42
    str     x0, [x19, #TRN_RNG]
    adrp    x8, mc_f
    add     x8, x8, :lo12:mc_f
    ldr     w0, [x8, #0]
    str     w0, [x19, #TRN_RMS_EPS]
    ldr     w0, [x8, #4]
    str     w0, [x19, #TRN_ROPE_THETA]
    ldr     w0, [x8, #8]
    str     w0, [x19, #TRN_GRAD_CLIP]
    ldr     w0, [x8, #12]
    str     w0, [x19, #TRN_LR_MAX]
    ldr     w0, [x8, #16]
    str     w0, [x19, #TRN_WD]

    stp     xzr, xzr, [x26, #O_DATA]
    stp     xzr, xzr, [x26, #O_LOAD]
    stp     xzr, xzr, [x26, #O_DUMP]           /* dump + prompt (set next) */
    adrp    x0, def_prompt
    add     x0, x0, :lo12:def_prompt
    str     x0, [x26, #O_PROMPT]
    str     xzr, [x26, #O_THREADS]
    mov     x0, #100
    str     x0, [x26, #O_EEVERY]
    mov     x0, #20
    str     x0, [x26, #O_EBATCH]
    mov     x0, #50
    str     x0, [x26, #O_LOGEVERY]
    mov     x0, #250
    str     x0, [x26, #O_SEVERY]
    mov     x0, #200
    str     x0, [x26, #O_STOK]
    mov     x0, #42
    str     x0, [x26, #O_SEED]
    stp     xzr, xzr, [x26, #O_TUIMODE]
    ldr     w0, [x8, #20]
    str     w0, [x26, #O_TEMP]
    ldr     w0, [x8, #24]
    str     w0, [x26, #O_TOPP]

    mov     x9, #1
    str     x9, [sp]
.Larg_lp:
    ldr     x9, [sp]
    cmp     x9, x21
    b.ge    .Largs_done
    ldr     x28, [x20, x9, lsl #3]
    mov     x0, x28
    adrp    x1, flg_data
    add     x1, x1, :lo12:flg_data
    bl      str_eq
    cbz     x0, .Lnf_flg_data
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    str     x0, [x26, #0]
    b       .Larg_next
.Lnf_flg_data:
    mov     x0, x28
    adrp    x1, flg_save
    add     x1, x1, :lo12:flg_save
    bl      str_eq
    cbz     x0, .Lnf_flg_save
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    str     x0, [x26, #8]
    b       .Larg_next
.Lnf_flg_save:
    mov     x0, x28
    adrp    x1, flg_load
    add     x1, x1, :lo12:flg_load
    bl      str_eq
    cbz     x0, .Lnf_flg_load
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    str     x0, [x26, #16]
    b       .Larg_next
.Lnf_flg_load:
    mov     x0, x28
    adrp    x1, flg_prompt
    add     x1, x1, :lo12:flg_prompt
    bl      str_eq
    cbz     x0, .Lnf_flg_prompt
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    str     x0, [x26, #32]
    b       .Larg_next
.Lnf_flg_prompt:
    mov     x0, x28
    adrp    x1, flg_dump_debug
    add     x1, x1, :lo12:flg_dump_debug
    bl      str_eq
    cbz     x0, .Lnf_flg_dump_debug
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    str     x0, [x26, #24]
    b       .Larg_next
.Lnf_flg_dump_debug:
    mov     x0, x28
    adrp    x1, flg_steps
    add     x1, x1, :lo12:flg_steps
    bl      str_eq
    cbz     x0, .Lnf_flg_steps
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x19, #TRN_STEPS]
    b       .Larg_next
.Lnf_flg_steps:
    mov     x0, x28
    adrp    x1, flg_threads
    add     x1, x1, :lo12:flg_threads
    bl      str_eq
    cbz     x0, .Lnf_flg_threads
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x26, #O_THREADS]
    b       .Larg_next
.Lnf_flg_threads:
    mov     x0, x28
    adrp    x1, flg_batch
    add     x1, x1, :lo12:flg_batch
    bl      str_eq
    cbz     x0, .Lnf_flg_batch
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x19, #TRN_BATCH]
    b       .Larg_next
.Lnf_flg_batch:
    mov     x0, x28
    adrp    x1, flg_seq
    add     x1, x1, :lo12:flg_seq
    bl      str_eq
    cbz     x0, .Lnf_flg_seq
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x19, #TRN_SEQ]
    b       .Larg_next
.Lnf_flg_seq:
    mov     x0, x28
    adrp    x1, flg_dim
    add     x1, x1, :lo12:flg_dim
    bl      str_eq
    cbz     x0, .Lnf_flg_dim
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x19, #TRN_DIM]
    b       .Larg_next
.Lnf_flg_dim:
    mov     x0, x28
    adrp    x1, flg_layers
    add     x1, x1, :lo12:flg_layers
    bl      str_eq
    cbz     x0, .Lnf_flg_layers
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x19, #TRN_LAYERS]
    b       .Larg_next
.Lnf_flg_layers:
    mov     x0, x28
    adrp    x1, flg_heads
    add     x1, x1, :lo12:flg_heads
    bl      str_eq
    cbz     x0, .Lnf_flg_heads
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x19, #TRN_HEADS]
    b       .Larg_next
.Lnf_flg_heads:
    mov     x0, x28
    adrp    x1, flg_hidden
    add     x1, x1, :lo12:flg_hidden
    bl      str_eq
    cbz     x0, .Lnf_flg_hidden
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x19, #TRN_HIDDEN]
    b       .Larg_next
.Lnf_flg_hidden:
    mov     x0, x28
    adrp    x1, flg_warmup
    add     x1, x1, :lo12:flg_warmup
    bl      str_eq
    cbz     x0, .Lnf_flg_warmup
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x19, #TRN_WARMUP]
    b       .Larg_next
.Lnf_flg_warmup:
    mov     x0, x28
    adrp    x1, flg_t
    add     x1, x1, :lo12:flg_t
    bl      str_eq
    cbz     x0, .Lnf_flg_t
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x26, #40]
    b       .Larg_next
.Lnf_flg_t:
    mov     x0, x28
    adrp    x1, flg_seed
    add     x1, x1, :lo12:flg_seed
    bl      str_eq
    cbz     x0, .Lnf_flg_seed
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x26, #88]
    b       .Larg_next
.Lnf_flg_seed:
    mov     x0, x28
    adrp    x1, flg_eval_every
    add     x1, x1, :lo12:flg_eval_every
    bl      str_eq
    cbz     x0, .Lnf_flg_eval_every
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x26, #48]
    b       .Larg_next
.Lnf_flg_eval_every:
    mov     x0, x28
    adrp    x1, flg_eval_batches
    add     x1, x1, :lo12:flg_eval_batches
    bl      str_eq
    cbz     x0, .Lnf_flg_eval_batches
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x26, #56]
    b       .Larg_next
.Lnf_flg_eval_batches:
    mov     x0, x28
    adrp    x1, flg_log_every
    add     x1, x1, :lo12:flg_log_every
    bl      str_eq
    cbz     x0, .Lnf_flg_log_every
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x26, #64]
    b       .Larg_next
.Lnf_flg_log_every:
    mov     x0, x28
    adrp    x1, flg_sample_every
    add     x1, x1, :lo12:flg_sample_every
    bl      str_eq
    cbz     x0, .Lnf_flg_sample_every
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x26, #72]
    b       .Larg_next
.Lnf_flg_sample_every:
    mov     x0, x28
    adrp    x1, flg_sample_tokens
    add     x1, x1, :lo12:flg_sample_tokens
    bl      str_eq
    cbz     x0, .Lnf_flg_sample_tokens
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_u64
    str     x0, [x26, #80]
    b       .Larg_next
.Lnf_flg_sample_tokens:
    mov     x0, x28
    adrp    x1, flg_lr
    add     x1, x1, :lo12:flg_lr
    bl      str_eq
    cbz     x0, .Lnf_flg_lr
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_f32
    fmov    w0, s0
    str     w0, [x19, #TRN_LR_MAX]
    b       .Larg_next
.Lnf_flg_lr:
    mov     x0, x28
    adrp    x1, flg_wd
    add     x1, x1, :lo12:flg_wd
    bl      str_eq
    cbz     x0, .Lnf_flg_wd
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_f32
    fmov    w0, s0
    str     w0, [x19, #TRN_WD]
    b       .Larg_next
.Lnf_flg_wd:
    mov     x0, x28
    adrp    x1, flg_grad_clip
    add     x1, x1, :lo12:flg_grad_clip
    bl      str_eq
    cbz     x0, .Lnf_flg_grad_clip
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_f32
    fmov    w0, s0
    str     w0, [x19, #TRN_GRAD_CLIP]
    b       .Larg_next
.Lnf_flg_grad_clip:
    mov     x0, x28
    adrp    x1, flg_temp
    add     x1, x1, :lo12:flg_temp
    bl      str_eq
    cbz     x0, .Lnf_flg_temp
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_f32
    fmov    w0, s0
    str     w0, [x26, #112]
    b       .Larg_next
.Lnf_flg_temp:
    mov     x0, x28
    adrp    x1, flg_topp
    add     x1, x1, :lo12:flg_topp
    bl      str_eq
    cbz     x0, .Lnf_flg_topp
    ldr     x9, [sp]
    add     x9, x9, #1
    cmp     x9, x21
    b.ge    .Lusage
    str     x9, [sp]
    ldr     x0, [x20, x9, lsl #3]
    bl      parse_f32
    fmov    w0, s0
    str     w0, [x26, #116]
    b       .Larg_next
.Lnf_flg_topp:

    mov     x0, x28
    adrp    x1, flg_sample_only
    add     x1, x1, :lo12:flg_sample_only
    bl      str_eq
    cbz     x0, .Lchk_tui
    mov     x0, #1
    str     x0, [x19, #TRN_SAMPLE_ONLY]
    b       .Larg_next
.Lchk_tui:
    mov     x0, x28
    adrp    x1, flg_tui
    add     x1, x1, :lo12:flg_tui
    bl      str_eq
    cbz     x0, .Lchk_plain
    mov     x0, #1
    str     x0, [x26, #O_TUIMODE]
    b       .Larg_next
.Lchk_plain:
    mov     x0, x28
    adrp    x1, flg_plain
    add     x1, x1, :lo12:flg_plain
    bl      str_eq
    cbz     x0, .Lchk_help
    mov     x0, #2
    str     x0, [x26, #O_TUIMODE]
    b       .Larg_next
.Lchk_help:
    mov     x0, x28
    adrp    x1, flg_h
    add     x1, x1, :lo12:flg_h
    bl      str_eq
    cbnz    x0, .Lusage
    mov     x0, x28
    adrp    x1, flg_help
    add     x1, x1, :lo12:flg_help
    bl      str_eq
    cbnz    x0, .Lusage
.Larg_next:
    ldr     x9, [sp]
    add     x9, x9, #1
    str     x9, [sp]
    b       .Larg_lp

.Largs_done:
    /* shape: D%16, head_dim%16 and H|D, FF%16 (multiples of 16 <=> bit0/1 clear) */
    ldr     x0, [x19, #TRN_DIM]
    cbz     x0, .Lerr_shape
    tbz     x0, #4, .Lerr_shape16d
.Lerr_shape16d:
    tst     x0, #15
    b.ne    .Lerr_shape
    ldr     x2, [x19, #TRN_HEADS]
    cbz     x2, .Lerr_shape
    udiv    x3, x0, x2
    mul     x4, x3, x2
    cmp     x4, x0
    b.ne    .Lerr_shape
    tst     x3, #15
    b.ne    .Lerr_shape
    ldr     x0, [x19, #TRN_HIDDEN]
    cbz     x0, .Lerr_shape
    tst     x0, #15
    b.ne    .Lerr_shape
    ldr     x0, [x26, #O_SEED]
    cbnz    x0, .Lseed_ok
    mov     x0, #1
.Lseed_ok:
    str     x0, [x19, #TRN_RNG]
    ldr     x0, [x19, #TRN_WARMUP]
    mvn     x1, xzr
    cmp     x0, x1
    b.ne    .Lwarmup_ok
    ldr     x0, [x19, #TRN_STEPS]
    mov     x2, #10
    udiv    x0, x0, x2
    cmp     x0, #100
    b.ls    .Lstore_wu
    mov     x0, #100
.Lstore_wu:
    str     x0, [x19, #TRN_WARMUP]
.Lwarmup_ok:
    ldr     x0, [x26, #O_THREADS]
    bl      tp_init
    str     x0, [x26, #O_THREADS]

    /* sample-only */
    ldr     x0, [x19, #TRN_SAMPLE_ONLY]
    cbz     x0, .Ltrain_mode
    ldr     x0, [x26, #O_LOAD]
    cbz     x0, .Lerr_need_load
    mov     x0, #1
    str     x0, [x19, #TRN_BATCH]
    ldr     x0, [x26, #O_LOAD]
    bl      load_checkpoint
    cbnz    x0, .Lerr_ckpt
    ldr     w9, [x26, #O_TEMP]
    fmov    s0, w9
    ldr     w10, [x26, #O_TOPP]
    fmov    s1, w10
    ldr     x0, [x26, #O_PROMPT]
    ldr     x1, [x26, #O_STOK]
    add     x2, x19, #TRN_RNG
    bl      gpt_sample
    bl      tp_shutdown
    bl      gpt_free
    mov     x0, #0
    bl      sys_exit_group

.Ltrain_mode:
    ldr     x0, [x26, #O_DATA]
    cbz     x0, .Lusage
    ldr     x0, [x26, #O_LOAD]
    cbz     x0, .Lfresh_init
    bl      load_checkpoint
    cbnz    x0, .Lerr_ckpt
    ldr     x0, [x26, #O_DATA]
    mov     x1, #1
    bl      load_dataset
    cbnz    x0, .Lerr_data
    b       .Lready_train
.Lfresh_init:
    ldr     x0, [x26, #O_DATA]
    mov     x1, xzr
    bl      load_dataset
    cbnz    x0, .Lerr_data
    bl      gpt_init_layout
    cbnz    x0, .Lerr_oom
    bl      gpt_init_weights
.Lready_train:
    ldr     x0, [x19, #TRN_SEQ]
    ldr     x1, [x19, #TRN_TRAIN_LEN]
    cmp     x1, x0
    b.ls    .Lerr_data_short
    ldr     x2, [x26, #O_EEVERY]
    cbz     x2, .Llen_ok
    ldr     x2, [x26, #O_DUMP]
    cbnz    x2, .Llen_ok
    ldr     x1, [x19, #TRN_VAL_LEN]
    cmp     x1, x0
    b.ls    .Lerr_data_short
.Llen_ok:
    /* wave-11: TUI activation (mirrors x86 main.asm:375-397).  O_TUIACT is
     * the resolved "TUI really active" flag (x86 tui_active); O_TUIMODE is
     * the --tui/--plain flag (1/2; 0=auto-detect).  --dump-debug owns stdout
     * so it forces plain; auto mode enables TUI only when stdout is a TTY. */
    str     xzr, [x26, #O_TUIACT]
    ldr     x0, [x26, #O_DUMP]
    cbnz    x0, .Ltui_decided
    ldr     x0, [x26, #O_TUIMODE]
    cmp     x0, #1
    b.eq    .Ltui_on
    cmp     x0, #2
    b.eq    .Ltui_decided
    bl      tui_isatty_stdout
    cbz     x0, .Ltui_decided
.Ltui_on:
    mov     x0, #1
    str     x0, [x26, #O_TUIACT]
.Ltui_decided:
    ldr     x0, [x26, #O_TUIACT]
    cbz     x0, .Ltui_plain_banner
    ldr     x0, [x26, #O_THREADS]
    bl      tui_init
    bl      tui_render
    b       .Lpost_banner
.Ltui_plain_banner:
    bl      print_banner
.Lpost_banner:
    ldr     x0, [x26, #O_DUMP]
    cbnz    x0, .Lstart_loop
    ldr     x0, [x26, #O_EEVERY]
    cbz     x0, .Lpre_sample
    ldr     x0, [x26, #O_EBATCH]
    bl      eval_val_loss
    fmov    w0, s0
    str     w0, [x26, #O_VALTMP]
    /* wave-11: TUI vs plain init-val record (mirrors x86 main.asm:424-435) */
    ldr     x0, [x26, #O_TUIACT]
    cbnz    x0, .Ltui_init_val
    adrp    x1, msg_init_val
    add     x1, x1, :lo12:msg_init_val
    mov     w0, #1
    bl      write_cstr
    ldr     w0, [x26, #O_VALTMP]
    fmov    s0, w0
    fcvt    d0, s0
    mov     w0, #1
    bl      write_f64_4dp
    mov     w0, #1
    adrp    x1, msg_nl
    add     x1, x1, :lo12:msg_nl
    mov     x2, #1
    bl      sys_write_all
    b       .Lpre_sample
.Ltui_init_val:
    mov     x0, xzr                      /* step 0 */
    ldr     w1, [x26, #O_VALTMP]
    fmov    s0, w1
    bl      tui_record_val
    bl      tui_render
.Lpre_sample:
    ldr     x0, [x26, #O_SEVERY]
    cbz     x0, .Lstart_loop
    mov     x0, xzr
    bl      print_sample_block

.Lstart_loop:
    bl      sys_clock_ns
    str     x0, [x26, #O_TMSTART]
    mov     x22, xzr
    /* --dump-debug: the loop skips in-loop sampling in dump mode, so
     * sample the fixed batch once here, then write the dump files
     * (mirrors x86 main.asm:407-412). */
    ldr     x0, [x26, #O_DUMP]
    cbz     x0, .Ltrain_lp
    mov     x0, xzr
    add     x1, x19, #TRN_RNG
    bl      sample_batch
    ldr     x0, [x26, #O_DUMP]
    bl      dump_debug_init
.Ltrain_lp:
    ldr     x0, [x19, #TRN_STEPS]
    cmp     x22, x0
    b.ge    .Ltrain_done
    str     x22, [x19, #TRN_CUR_STEP]
    bl      sys_clock_ns
    str     x0, [x26, #O_STEPST]
    ldr     x1, [x19, #TRN_STEPS]
    ldr     x2, [x19, #TRN_WARMUP]
    ldr     w9, [x19, #TRN_LR_MAX]
    fmov    s0, w9
    mov     x0, x22
    bl      compute_lr
    fmov    w0, s0
    str     w0, [x26, #O_CURLR]
    ldr     x0, [x26, #O_DUMP]
    cbnz    x0, .Ldo_fwd
    mov     x0, xzr
    add     x1, x19, #TRN_RNG
    bl      sample_batch
.Ldo_fwd:
    ldr     x0, [x19, #TRN_BUF_BATCH_X]
    ldr     x1, [x19, #TRN_BUF_BATCH_Y]
    ldr     x2, [x19, #TRN_BATCH]
    ldr     x3, [x19, #TRN_SEQ]
    mov     x4, #1
    mov     x5, #1
    bl      gpt_forward
    str     s0, [x19, #TRN_LAST_LOSS]
    ldr     x0, [x19, #TRN_BUF_BATCH_X]
    bl      gpt_backward
    /* --dump-debug: record loss/lr and dump step-0 raw grads BEFORE
     * clip/AdamW (mirrors x86 main.asm:499-511). */
    ldr     x0, [x26, #O_DUMP]
    cbz     x0, .Lno_dump_rec
    cmp     x22, #4096
    b.ge    .Lchk_dbg_g0
    /* w2/s2 carry the values: w1 is the LOW HALF of the address register
     * x1, so `fmov w1, s1` would clobber x1 (wave 3n bug — the store then
     * used the loss bits as an address). */
    adrp    x1, dbg_losses
    add     x1, x1, :lo12:dbg_losses
    ldr     s2, [x19, #TRN_LAST_LOSS]
    fmov    w2, s2
    str     w2, [x1, x22, lsl #2]
    adrp    x1, dbg_lrs
    add     x1, x1, :lo12:dbg_lrs
    ldr     w2, [x26, #O_CURLR]
    str     w2, [x1, x22, lsl #2]
.Lchk_dbg_g0:
    cbnz    x22, .Lno_dump_rec
    ldr     x0, [x26, #O_DUMP]
    bl      dump_debug_step0_grads
.Lno_dump_rec:
    ldr     w0, [x26, #O_CURLR]
    fmov    s0, w0
    bl      gpt_adamw_step
    bl      sys_clock_ns
    str     x0, [x26, #O_STEPEN]
    add     x23, x22, #1
    mov     x24, xzr
    mov     x25, xzr
    cbz     x22, .Lset_log
    ldr     x0, [x19, #TRN_STEPS]
    cmp     x23, x0
    b.eq    .Lset_log
    ldr     x0, [x26, #O_LOGEVERY]
    cbz     x0, .Lchk_eval
    udiv    x1, x23, x0
    mul     x1, x1, x0
    cmp     x1, x23
    b.eq    .Lset_log
    b       .Lchk_eval
.Lset_log:
    mov     x25, #1
.Lchk_eval:
    ldr     x0, [x26, #O_DUMP]
    cbnz    x0, .Lmaybe_log
    ldr     x0, [x26, #O_EEVERY]
    cbz     x0, .Lmaybe_log
    ldr     x1, [x19, #TRN_STEPS]
    cmp     x23, x1
    b.eq    .Lset_eval
    udiv    x1, x23, x0
    mul     x1, x1, x0
    cmp     x1, x23
    b.eq    .Lset_eval
    b       .Lmaybe_log
.Lset_eval:
    mov     x24, #1
    mov     x25, #1
.Lmaybe_log:
    cbz     x25, .Lchk_sample
    /* wave-11: TUI live-log branch (mirrors x86 main.asm:557-580).  When the
     * TUI is active, feed this step's metrics to tui.S and re-render the frame
     * instead of printing a plain log line. */
    ldr     x0, [x26, #O_TUIACT]
    cbnz    x0, .Ltui_log
    cbz     x24, .Lprint_step
    ldr     x0, [x26, #O_EBATCH]
    bl      eval_val_loss
    fmov    w0, s0
    str     w0, [x26, #O_VALTMP]
.Lprint_step:
    mov     x0, x23
    mov     x1, x24
    bl      print_step_line
    b       .Lchk_sample
.Ltui_log:
    cbz     x24, .Ltui_rec_train         /* has_val? eval + record val first */
    ldr     x0, [x26, #O_EBATCH]
    bl      eval_val_loss
    fmov    w0, s0
    str     w0, [x26, #O_VALTMP]
    mov     x0, x23                      /* step (1-based display) */
    ldr     w1, [x26, #O_VALTMP]
    fmov    s0, w1
    bl      tui_record_val
.Ltui_rec_train:
    /* tui_record_train(step0, loss, gnorm, lr, step_ns, elapsed_ns)
     * AAPCS: x0=step0, s0=loss, s1=gnorm, s2=lr, x1=step_ns, x2=elapsed_ns */
    mov     x0, x22                      /* step0 (0-based loop counter) */
    ldr     s0, [x19, #TRN_LAST_LOSS]
    ldr     s1, [x19, #TRN_LAST_GNORM]
    ldr     s2, [x19, #TRN_LAST_LR]
    ldr     x1, [x26, #O_STEPEN]
    ldr     x3, [x26, #O_STEPST]
    sub     x1, x1, x3                   /* step_ns */
    ldr     x2, [x26, #O_STEPEN]
    ldr     x4, [x26, #O_TMSTART]
    sub     x2, x2, x4                   /* elapsed_ns */
    bl      tui_record_train
    bl      tui_render
.Lchk_sample:
    ldr     x0, [x26, #O_DUMP]
    cbnz    x0, .Lnext_step
    ldr     x0, [x26, #O_SEVERY]
    cbz     x0, .Lnext_step
    ldr     x1, [x19, #TRN_STEPS]
    cmp     x23, x1
    b.eq    .Ldo_sample
    udiv    x1, x23, x0
    mul     x1, x1, x0
    cmp     x1, x23
    b.eq    .Ldo_sample
    b       .Lnext_step
.Ldo_sample:
    mov     x0, x23
    bl      print_sample_block
.Lnext_step:
    add     x22, x22, #1
    b       .Ltrain_lp

.Ltrain_done:
    bl      sys_clock_ns
    str     x0, [x26, #O_TMEND]
    /* wave-11: TUI final frame + cursor restore below row 24 (mirrors x86
     * main.asm:625-627 — runs before the dump-debug artifacts). */
    ldr     x0, [x26, #O_TUIACT]
    cbz     x0, .Ltui_no_finish
    bl      tui_finish
.Ltui_no_finish:
    /* --dump-debug final: losses.bin + lrs.bin — BEFORE the --save gate
     * (a dump run need not pass --save). */
    ldr     x0, [x26, #O_DUMP]
    cbz     x0, .Lno_dbg_final
    bl      dump_debug_final
.Lno_dbg_final:
    ldr     x0, [x26, #O_SAVE]
    cbz     x0, .Lprint_summary
    bl      save_checkpoint
    cbnz    x0, .Lerr_save
    adrp    x1, msg_saved
    add     x1, x1, :lo12:msg_saved
    mov     w0, #1
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x26, #O_SAVE]
    bl      write_cstr
    mov     w0, #1
    adrp    x1, msg_nl
    add     x1, x1, :lo12:msg_nl
    mov     x2, #1
    bl      sys_write_all
.Lprint_summary:
    ldr     x0, [x26, #O_TMEND]
    ldr     x1, [x26, #O_TMSTART]
    sub     x0, x0, x1
    cbnz    x0, .Ltm_ok
    mov     x0, #1
.Ltm_ok:
    scvtf   d0, x0
    str     d0, [x26, #O_TMTMP]
    adrp    x1, msg_done_1
    add     x1, x1, :lo12:msg_done_1
    mov     w0, #1
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_STEPS]
    bl      write_u64
    adrp    x1, msg_done_2
    add     x1, x1, :lo12:msg_done_2
    mov     w0, #1
    bl      write_cstr
    ldr     d0, [x26, #O_TMTMP]
    adrp    x1, md_1e9
    ldr     d1, [x1, :lo12:md_1e9]
    fdiv    d0, d0, d1
    mov     w0, #1
    bl      write_f64_2dp
    adrp    x1, msg_done_3
    add     x1, x1, :lo12:msg_done_3
    mov     w0, #1
    bl      write_cstr
    ldr     d0, [x26, #O_TMTMP]         /* dt_ns */
    ldr     x1, [x19, #TRN_STEPS]       /* steps */
    scvtf   d1, x1                      /* (double)steps */
    adrp    x2, md_1e6
    ldr     d2, [x2, :lo12:md_1e6]      /* 1e6 */
    fmul    d1, d1, d2                  /* steps * 1e6 */
    fdiv    d0, d0, d1                  /* avg step ms = dt_ns/(steps*1e6)
                                           (mirrors x86 main.asm:682-686) */
    mov     w0, #1
    bl      write_f64_2dp
    adrp    x1, msg_done_4
    add     x1, x1, :lo12:msg_done_4
    mov     w0, #1
    bl      write_cstr
    ldr     x0, [x19, #TRN_STEPS]
    ldr     x1, [x19, #TRN_BT]
    mul     x0, x0, x1
    scvtf   d0, x0
    adrp    x1, md_1e9
    ldr     d1, [x1, :lo12:md_1e9]
    fmul    d0, d0, d1
    ldr     d1, [x26, #O_TMTMP]
    fdiv    d0, d0, d1
    mov     w0, #1
    bl      write_f64_2dp
    adrp    x1, msg_done_5
    add     x1, x1, :lo12:msg_done_5
    mov     w0, #1
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x26, #O_THREADS]
    bl      write_u64
    adrp    x1, msg_close_nl
    add     x1, x1, :lo12:msg_close_nl
    mov     w0, #1
    bl      write_cstr
    bl      tp_shutdown
    bl      gpt_free
    mov     x0, #0
    bl      sys_exit_group

/* ---- exits ---------------------------------------------------------- */
.Lusage:
    adrp    x1, msg_usage
    add     x1, x1, :lo12:msg_usage
    mov     w0, #1
    bl      write_cstr
    mov     x0, #1
    bl      sys_exit_group
.Lerr_need_load:
    adrp    x1, msg_err_need_load
    add     x1, x1, :lo12:msg_err_need_load
    mov     w0, #2
    bl      write_cstr
    mov     x0, #2
    bl      sys_exit_group
.Lerr_data:
    adrp    x1, msg_err_data
    add     x1, x1, :lo12:msg_err_data
    mov     w0, #2
    bl      write_cstr
    mov     x0, #3
    bl      sys_exit_group
.Lerr_data_short:
    adrp    x1, msg_err_data_short
    add     x1, x1, :lo12:msg_err_data_short
    mov     w0, #2
    bl      write_cstr
    mov     x0, #3
    bl      sys_exit_group
.Lerr_ckpt:
    adrp    x1, msg_err_ckpt
    add     x1, x1, :lo12:msg_err_ckpt
    mov     w0, #2
    bl      write_cstr
    mov     x0, #4
    bl      sys_exit_group
.Lerr_save:
    adrp    x1, msg_err_save
    add     x1, x1, :lo12:msg_err_save
    mov     w0, #2
    bl      write_cstr
    mov     x0, #5
    bl      sys_exit_group
.Lerr_oom:
    adrp    x1, msg_err_oom
    add     x1, x1, :lo12:msg_err_oom
    mov     w0, #2
    bl      write_cstr
    mov     x0, #6
    bl      sys_exit_group
.Lerr_shape:
    adrp    x1, msg_err_shape
    add     x1, x1, :lo12:msg_err_shape
    mov     w0, #2
    bl      write_cstr
    mov     x0, #7
    bl      sys_exit_group

/* ---- int64 load_dataset(path x0, keep_vocab x1) ---------------------- */
load_dataset:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x29, x30, [sp, #96]
    sub     sp, sp, #448                /* stat(160)+present(256)+pad(32)=448 */
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    mov     x20, x0                     /* path */
    mov     x26, x1                     /* keep_vocab */
    mov     x0, x20
    bl      sys_openat_ro
    cmp     x0, #0
    b.lt    .Lld_fail
    mov     x21, x0                     /* fd */
    mov     x0, x21
    mov     x1, sp
    bl      sys_fstat
    cbnz    x0, .Lld_failc
    ldr     x22, [sp, #STAT_ST_SIZE]
    cmp     x22, #16
    b.lt    .Lld_failc
    mov     x0, x22
    mov     x1, x21
    bl      sys_mmap_file
    cmp     x0, #0
    b.lt    .Lld_failc
    mov     x23, x0
    mov     x0, x21
    bl      sys_close
    str     x22, [x19, #TRN_DATA_SIZE]
    cbnz    x26, .Lld_encode
    /* present[256] @ sp+160 */
    add     x24, sp, #160
    stp     xzr, xzr, [x24, #0]
    stp     xzr, xzr, [x24, #16]
    stp     xzr, xzr, [x24, #32]
    stp     xzr, xzr, [x24, #48]
    stp     xzr, xzr, [x24, #64]
    stp     xzr, xzr, [x24, #80]
    stp     xzr, xzr, [x24, #96]
    stp     xzr, xzr, [x24, #112]
    stp     xzr, xzr, [x24, #128]
    stp     xzr, xzr, [x24, #144]
    stp     xzr, xzr, [x24, #160]
    stp     xzr, xzr, [x24, #176]
    stp     xzr, xzr, [x24, #192]
    stp     xzr, xzr, [x24, #208]
    stp     xzr, xzr, [x24, #224]
    stp     xzr, xzr, [x24, #240]
    mov     x4, xzr
.Lld_scan:
    cmp     x4, x22
    b.ge    .Lld_build
    ldrb    w5, [x23, x4]
    mov     w6, #1
    strb    w6, [x24, x5]
    add     x4, x4, #1
    b       .Lld_scan
.Lld_build:
    add     x6, x19, #TRN_BYTE_TO_ID
    mov     x4, xzr
    mov     w5, #0xFF
.Lld_ff:
    strb    w5, [x6, x4]
    add     x4, x4, #1
    cmp     x4, #256
    b.lt    .Lld_ff
    mov     x4, xzr
    mov     x5, xzr
.Lld_idlp:
    cmp     x4, #256
    b.ge    .Lld_iddone
    ldrb    w6, [x24, x4]
    cbz     w6, .Lld_idnext
    add     x7, x19, #TRN_ID_TO_BYTE
    strb    w4, [x7, x5]
    add     x7, x19, #TRN_BYTE_TO_ID
    strb    w5, [x7, x4]
    add     x5, x5, #1
.Lld_idnext:
    add     x4, x4, #1
    b       .Lld_idlp
.Lld_iddone:
    str     x5, [x19, #TRN_VOCAB]
.Lld_encode:
    mov     x0, x22
    bl      sys_mmap_anon
    cmp     x0, #0
    b.lt    .Lld_umfail
    str     x0, [x19, #TRN_TOK_IDS]
    mov     x4, xzr
.Lld_enc:
    cmp     x4, x22
    b.ge    .Lld_split
    ldrb    w5, [x23, x4]
    add     x6, x19, #TRN_BYTE_TO_ID
    ldrb    w6, [x6, x5]
    ldr     x7, [x19, #TRN_VOCAB]
    cmp     x6, x7
    b.lo    .Lld_known
    mov     w6, wzr
.Lld_known:
    ldr     x0, [x19, #TRN_TOK_IDS]
    strb    w6, [x0, x4]
    add     x4, x4, #1
    b       .Lld_enc
.Lld_split:
    lsl     x1, x22, #3
    add     x0, x1, x22
    mov     x2, #10
    udiv    x0, x0, x2
    str     x0, [x19, #TRN_TRAIN_LEN]
    sub     x1, x22, x0
    str     x1, [x19, #TRN_VAL_LEN]
    mov     x0, x23
    mov     x1, x22
    bl      sys_munmap
    mov     x0, xzr
    b       .Lld_ret
.Lld_umfail:
    mov     x0, x23
    mov     x1, x22
    bl      sys_munmap
.Lld_failc:
    add     sp, sp, #448
    mov     x0, x21
    bl      sys_close
.Lld_fail:
    mov     x0, #-1
    b       .Lld_ret1
.Lld_ret:
    add     sp, sp, #448
.Lld_ret1:
    ldp     x29, x30, [sp, #96]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

/* ---- void sample_batch(is_val x0, rng* x1) --------------------------- */
sample_batch:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x29, x30, [sp, #64]
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    mov     x20, x1
    ldr     x21, [x19, #TRN_TOK_IDS]
    ldr     x22, [x19, #TRN_TRAIN_LEN]
    cbz     x0, .Lsb_ok
    add     x21, x21, x22
    ldr     x22, [x19, #TRN_VAL_LEN]
.Lsb_ok:
    ldr     x23, [x19, #TRN_SEQ]
    subs    x22, x22, x23
    b.le    .Lsb_err
    ldr     x24, [x19, #TRN_BUF_BATCH_X]
    ldr     x25, [x19, #TRN_BUF_BATCH_Y]
    mov     x26, xzr
.Lsb_lp:
    ldr     x0, [x19, #TRN_BATCH]
    cmp     x26, x0
    b.ge    .Lsb_done
    mov     x0, x20
    bl      rng_next_u64
    udiv    x9, x0, x22
    mul     x9, x9, x22
    sub     x8, x0, x9
    add     x10, x21, x8
    mov     x11, xzr
.Lsb_t:
    cmp     x11, x23
    b.ge    .Lsb_next
    ldrb    w12, [x10, x11]
    str     w12, [x24, x11, lsl #2]
    add     x9, x11, #1
    ldrb    w12, [x10, x9]
    str     w12, [x25, x11, lsl #2]
    add     x11, x11, #1
    b       .Lsb_t
.Lsb_next:
    lsl     x0, x23, #2
    add     x24, x24, x0
    add     x25, x25, x0
    add     x26, x26, #1
    b       .Lsb_lp
.Lsb_done:
    ldp     x29, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret
.Lsb_err:
    ldp     x29, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    b       .Lerr_data_short

/* ---- float eval_val_loss(n_batches x0) -> s0 ------------------------- */
eval_val_loss:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #80]
    sub     sp, sp, #16                 /* [sp]=val_rng */
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    mov     x20, x0
    cbnz    x20, .Lev_ok
    mov     x20, #1
.Lev_ok:
    ldr     x8, =0x123456789ABCDEF0
    str     x8, [sp]
    mov     x23, xzr                    /* i */
    mov     x24, xzr
.Lev_lp:
    cmp     x23, x20
    b.ge    .Lev_done
    mov     x0, #1
    mov     x1, sp
    bl      sample_batch
    ldr     x0, [x19, #TRN_BUF_BATCH_X]
    ldr     x1, [x19, #TRN_BUF_BATCH_Y]
    ldr     x2, [x19, #TRN_BATCH]
    ldr     x3, [x19, #TRN_SEQ]
    mov     x4, #1
    mov     x5, xzr
    bl      gpt_forward
    fcvt    d0, s0
    fmov    x10, d0
    fmov    d1, x24
    fadd    d1, d0, d1
    fmov    x24, d1
    add     x23, x23, #1
    b       .Lev_lp
.Lev_done:
    fmov    d0, x24
    ucvtf   d1, x20
    fdiv    d0, d0, d1
    fcvt    s0, d0
    add     sp, sp, #16
    ldp     x29, x30, [sp, #80]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

/* ---- checkpoint save/load -------------------------------------------- */
/* ----- --dump-debug helpers (wave 3n): raw per-tensor files for the
 * PyTorch CPU gradient & AdamW checker — byte-identical layout to the
 * x86 dump_debug_init/step0_grads/final (main.asm:1239/1319/1336). --- */

/* join_path: x0 = dir, x1 = name, x2 = buf -> buf = "dir/name\0" */
join_path:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x22, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x2
.jp_dir:
    ldrb    w0, [x19], #1
    cbz     w0, .jp_sep
    strb    w0, [x22], #1
    b       .jp_dir
.jp_sep:
    mov     w0, #0x2F                  /* '/' */
    strb    w0, [x22], #1
.jp_name:
    ldrb    w0, [x20], #1
    cbz     w0, .jp_done
    strb    w0, [x22], #1
    b       .jp_name
.jp_done:
    strb    wzr, [x22]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

/* write_file_raw: x0 = path, x1 = data, x2 = len -> raw file.
 * MUST save x29/x30: it makes three bl calls (sys_openat_wr, sys_write_all,
 * sys_close) and the last one leaves x30 = .wfr_done, so an unsaved lr
 * would make the epilogue `ret` jump back into itself — infinite recursion
 * walking sp up the stack (wave 3n bug, found via gdb). */
write_file_raw:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x0, x19
    bl      sys_openat_wr
    cmp     x0, #0
    b.lt    .wfr_done
    mov     x22, x0
    mov     x0, x22
    mov     x1, x20
    mov     x2, x21
    bl      sys_write_all
    mov     x0, x22
    bl      sys_close
.wfr_done:
    ldp     x21, x22, [sp, #16]
    ldp     x29, x30, [sp, #32]
    ldp     x19, x20, [sp], #48
    ret

/* dump_debug_init: x0 = dir -> meta.bin (64B), init_weights.bin,
 * batch_x.bin, batch_y.bin (raw f32/u32). */
dump_debug_init:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    mov     x19, x0
    adrp    x20, g_trn
    add     x20, x20, :lo12:g_trn
    sub     sp, sp, #576              /* 64B meta @sp, 512B path @sp+64 */
    ldr     w0, [x20, #TRN_VOCAB]
    str     w0, [sp]
    ldr     w0, [x20, #TRN_DIM]
    str     w0, [sp, #4]
    ldr     w0, [x20, #TRN_LAYERS]
    str     w0, [sp, #8]
    ldr     w0, [x20, #TRN_HEADS]
    str     w0, [sp, #12]
    ldr     w0, [x20, #TRN_HIDDEN]
    str     w0, [sp, #16]
    ldr     w0, [x20, #TRN_SEQ]
    str     w0, [sp, #20]
    ldr     w0, [x20, #TRN_BATCH]
    str     w0, [sp, #24]
    ldr     w0, [x20, #TRN_STEPS]
    str     w0, [sp, #28]
    ldr     x0, [x20, #TRN_N_PARAMS]
    str     x0, [sp, #32]
    ldr     w0, [x20, #TRN_LR_MAX]
    str     w0, [sp, #40]
    ldr     w0, [x20, #TRN_WD]
    str     w0, [sp, #44]
    ldr     w0, [x20, #TRN_GRAD_CLIP]
    str     w0, [sp, #48]
    ldr     w0, [x20, #TRN_RMS_EPS]
    str     w0, [sp, #52]
    ldr     w0, [x20, #TRN_ROPE_THETA]
    str     w0, [sp, #56]
    ldr     w0, [x20, #TRN_WARMUP]
    str     w0, [sp, #60]
    mov     x0, x19
    adrp    x1, dbg_f_meta
    add     x1, x1, :lo12:dbg_f_meta
    add     x2, sp, #64
    bl      join_path
    add     x0, sp, #64
    mov     x1, sp
    mov     x2, #64
    bl      write_file_raw
    mov     x0, x19
    adrp    x1, dbg_f_init_w
    add     x1, x1, :lo12:dbg_f_init_w
    add     x2, sp, #64
    bl      join_path
    add     x0, sp, #64
    ldr     x1, [x20, #TRN_PARAMS]
    ldr     x2, [x20, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    bl      write_file_raw
    mov     x0, x19
    adrp    x1, dbg_f_bx
    add     x1, x1, :lo12:dbg_f_bx
    add     x2, sp, #64
    bl      join_path
    add     x0, sp, #64
    ldr     x1, [x20, #TRN_BUF_BATCH_X]
    ldr     x2, [x20, #TRN_BT]
    lsl     x2, x2, #2
    bl      write_file_raw
    mov     x0, x19
    adrp    x1, dbg_f_by
    add     x1, x1, :lo12:dbg_f_by
    add     x2, sp, #64
    bl      join_path
    add     x0, sp, #64
    ldr     x1, [x20, #TRN_BUF_BATCH_Y]
    ldr     x2, [x20, #TRN_BT]
    lsl     x2, x2, #2
    bl      write_file_raw
    add     sp, sp, #576
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

/* dump_debug_step0_grads: x0 = dir -> step0_grads.bin (pre-clip/AdamW). */
dump_debug_step0_grads:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    mov     x19, x0
    adrp    x20, g_trn
    add     x20, x20, :lo12:g_trn
    sub     sp, sp, #528              /* 512B path @sp+8, 16-byte aligned */
    mov     x0, x19
    adrp    x1, dbg_f_g0
    add     x1, x1, :lo12:dbg_f_g0
    add     x2, sp, #8
    bl      join_path
    add     x0, sp, #8
    ldr     x1, [x20, #TRN_GRADS]
    ldr     x2, [x20, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    bl      write_file_raw
    add     sp, sp, #528
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

/* dump_debug_final: x0 = dir -> losses.bin + lrs.bin (min(steps,4096)
 * f32 each, x86-identical). */
dump_debug_final:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    mov     x19, x0
    adrp    x20, g_trn
    add     x20, x20, :lo12:g_trn
    sub     sp, sp, #528              /* 16-byte aligned (520 was 8 mod 16
                                       /* -> misaligned sp -> SIGBUS in the
                                       /* callee's stp) */
    mov     x0, x19
    adrp    x1, dbg_f_losses
    add     x1, x1, :lo12:dbg_f_losses
    add     x2, sp, #8
    bl      join_path
    add     x0, sp, #8
    adrp    x1, dbg_losses
    add     x1, x1, :lo12:dbg_losses
    ldr     x2, [x20, #TRN_STEPS]
    cmp     x2, #4096
    b.le    .Ldf_l_ok
    mov     x2, #4096
.Ldf_l_ok:
    lsl     x2, x2, #2
    bl      write_file_raw
    mov     x0, x19
    adrp    x1, dbg_f_lrs
    add     x1, x1, :lo12:dbg_f_lrs
    add     x2, sp, #8
    bl      join_path
    add     x0, sp, #8
    adrp    x1, dbg_lrs
    add     x1, x1, :lo12:dbg_lrs
    ldr     x2, [x20, #TRN_STEPS]
    cmp     x2, #4096
    b.le    .Ldf_r_ok
    mov     x2, #4096
.Ldf_r_ok:
    lsl     x2, x2, #2
    bl      write_file_raw
    add     sp, sp, #528
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

save_checkpoint:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #80]
    sub     sp, sp, #64                 /* header */
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    mov     x20, x0
    bl      sys_openat_wr
    cmp     x0, #0
    b.lt    .Lsc_fail
    mov     x21, x0
    mov     x22, sp
    stp     xzr, xzr, [x22]
    stp     xzr, xzr, [x22, #16]
    stp     xzr, xzr, [x22, #32]
    stp     xzr, xzr, [x22, #48]
    adrp    x8, ck_magicv
    add     x8, x8, :lo12:ck_magicv
    ldr     w0, [x8]
    str     w0, [x22, #CHDR_MAGIC]
    ldr     w0, [x8, #4]
    str     w0, [x22, #CHDR_VERSION]
    ldr     w0, [x19, #TRN_VOCAB]
    str     w0, [x22, #CHDR_VOCAB]
    ldr     w0, [x19, #TRN_DIM]
    str     w0, [x22, #CHDR_DIM]
    ldr     w0, [x19, #TRN_LAYERS]
    str     w0, [x22, #CHDR_LAYERS]
    ldr     w0, [x19, #TRN_HEADS]
    str     w0, [x22, #CHDR_HEADS]
    ldr     w0, [x19, #TRN_HIDDEN]
    str     w0, [x22, #CHDR_HIDDEN]
    ldr     w0, [x19, #TRN_SEQ]
    str     w0, [x22, #CHDR_SEQ]
    ldr     x0, [x19, #TRN_CUR_STEP]
    add     x0, x0, #1
    str     x0, [x22, #CHDR_STEP]
    ldr     x0, [x19, #TRN_N_PARAMS]
    str     x0, [x22, #CHDR_N_PARAMS]
    ldr     w0, [x19, #TRN_RMS_EPS]
    str     w0, [x22, #CHDR_RMS_EPS]
    ldr     w0, [x19, #TRN_ROPE_THETA]
    str     w0, [x22, #CHDR_ROPE_THETA]
    mov     x0, x21
    mov     x1, x22
    mov     x2, #CKPT_HDR_SIZE
    bl      sys_write_all
    cbnz    x0, .Lsc_failc
    mov     x0, x21
    add     x1, x19, #TRN_ID_TO_BYTE
    mov     x2, #CKPT_VOCAB_SIZE_B
    bl      sys_write_all
    cbnz    x0, .Lsc_failc
    mov     x0, x21
    ldr     x1, [x19, #TRN_PARAMS]
    ldr     x2, [x19, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    bl      sys_write_all
    cbnz    x0, .Lsc_failc
    mov     x0, x21
    bl      sys_close
    mov     x0, xzr
    b       .Lsc_ret
.Lsc_failc:
    mov     x0, x21
    bl      sys_close
.Lsc_fail:
    mov     x0, #-1
.Lsc_ret:
    add     sp, sp, #64
    ldp     x29, x30, [sp, #80]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

load_checkpoint:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #96]
    sub     sp, sp, #160                /* statbuf */
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    bl      sys_openat_ro
    cmp     x0, #0
    b.lt    .Llc_nofd               /* Capy #9: open failed -- no fd, but the
                                       statbuf is already reserved; drop it */
    mov     x20, x0
    mov     x0, x20
    mov     x1, sp
    bl      sys_fstat
    cbnz    x0, .Llc_failc
    ldr     x21, [sp, #STAT_ST_SIZE]
    mov     x2, #(CKPT_HDR_SIZE + CKPT_VOCAB_SIZE_B)
    cmp     x21, x2
    b.lt    .Llc_failc
    mov     x0, x21
    mov     x1, x20
    bl      sys_mmap_file
    cmp     x0, #0
    b.lt    .Llc_failc
    mov     x22, x0
    mov     x0, x20
    bl      sys_close
    ldr     w8, [x22, #CHDR_MAGIC]
    adrp    x9, ck_magicv
    add     x9, x9, :lo12:ck_magicv
    ldr     w10, [x9]                /* w10, NOT w9: the version check below
                                      * still needs x9 = &ck_magicv (wave 3j
                                      * fix — ldr w9,[x9] clobbered the address
                                      * and the version load dereferenced the
                                      * magic value -> SIGILL-free but SIGSEGV
                                      * on every valid checkpoint) */
    cmp     w8, w10
    b.ne    .Llc_um
    ldr     w8, [x22, #CHDR_VERSION]
    ldr     w10, [x9, #4]
    cmp     w8, w10
    b.ne    .Llc_um
    ldr     w8, [x22, #CHDR_VOCAB]
    str     x8, [x19, #TRN_VOCAB]
    ldr     w8, [x22, #CHDR_DIM]
    str     x8, [x19, #TRN_DIM]
    ldr     w8, [x22, #CHDR_LAYERS]
    str     x8, [x19, #TRN_LAYERS]
    ldr     w8, [x22, #CHDR_HEADS]
    str     x8, [x19, #TRN_HEADS]
    ldr     w8, [x22, #CHDR_HIDDEN]
    str     x8, [x19, #TRN_HIDDEN]
    ldr     w8, [x22, #CHDR_SEQ]
    str     x8, [x19, #TRN_SEQ]
    ldr     w8, [x22, #CHDR_RMS_EPS]
    str     w8, [x19, #TRN_RMS_EPS]
    ldr     w8, [x22, #CHDR_ROPE_THETA]
    str     w8, [x19, #TRN_ROPE_THETA]
    add     x8, x19, #TRN_ID_TO_BYTE
    add     x9, x22, #CKPT_HDR_SIZE
    mov     x10, xzr
.Llc_voc:
    ldr     x11, [x9, x10]
    str     x11, [x8, x10]
    add     x10, x10, #8
    cmp     x10, #CKPT_VOCAB_SIZE_B
    b.lt    .Llc_voc
    bl      gpt_init_layout
    cbnz    x0, .Llc_um
    ldr     x23, [x19, #TRN_N_PARAMS]
    ldr     x8, [x22, #CHDR_N_PARAMS]
    cmp     x23, x8
    b.ne    .Llc_um
    lsl     x24, x23, #2
    add     x8, x24, #(CKPT_HDR_SIZE + CKPT_VOCAB_SIZE_B)
    cmp     x21, x8
    b.lt    .Llc_um
    ldr     x8, [x19, #TRN_PARAMS]
    add     x9, x22, #(CKPT_HDR_SIZE + CKPT_VOCAB_SIZE_B)
    mov     x10, xzr
.Llc_w:
    cmp     x10, x24
    b.ge    .Llc_wd
    ldr     w11, [x9, x10]
    str     w11, [x8, x10]
    add     x10, x10, #4
    b       .Llc_w
.Llc_wd:
    mov     x0, x22
    mov     x1, x21
    bl      sys_munmap
    add     sp, sp, #160
    mov     x0, xzr
    b       .Llc_ret
.Llc_um:
    mov     x0, x22
    mov     x1, x21
    bl      sys_munmap
.Llc_failc:
    add     sp, sp, #160
    mov     x0, x20
    bl      sys_close
.Llc_nofd:                         /* Capy #9: open-failure path -- statbuf was
                                       reserved (sub sp,#160) before sys_openat_ro,
                                       so remove it before the epilogue (no fd to
                                       close); .Llc_fail bypassed this and left sp
                                       displaced, crashing the epilogue restore */
    add     sp, sp, #160
    b       .Llc_fail
.Llc_fail:
    mov     x0, #-1
.Llc_ret:
    ldp     x29, x30, [sp, #96]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

/* ---- UI -------------------------------------------------------------- */
print_banner:
    stp     x19, x20, [sp, #-48]!
    stp     x29, x30, [sp, #32]
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    adrp    x20, opt_data
    add     x20, x20, :lo12:opt_data
    mov     w0, #1
    adrp    x1, msg_hdr_1
    add     x1, x1, :lo12:msg_hdr_1
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_LAYERS]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_hdr_d
    add     x1, x1, :lo12:msg_hdr_d
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_DIM]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_hdr_h
    add     x1, x1, :lo12:msg_hdr_h
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_HEADS]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_hdr_ff
    add     x1, x1, :lo12:msg_hdr_ff
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_HIDDEN]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_hdr_v
    add     x1, x1, :lo12:msg_hdr_v
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_VOCAB]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_hdr_p
    add     x1, x1, :lo12:msg_hdr_p
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_N_PARAMS]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_nl
    add     x1, x1, :lo12:msg_nl
    mov     x2, #1
    bl      sys_write_all
    mov     w0, #1
    adrp    x1, msg_hdr_2
    add     x1, x1, :lo12:msg_hdr_2
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_BATCH]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_hdr_t
    add     x1, x1, :lo12:msg_hdr_t
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_SEQ]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_hdr_steps
    add     x1, x1, :lo12:msg_hdr_steps
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_STEPS]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_hdr_thr
    add     x1, x1, :lo12:msg_hdr_thr
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x20, #O_THREADS]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_hdr_tr
    add     x1, x1, :lo12:msg_hdr_tr
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_TRAIN_LEN]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_hdr_va
    add     x1, x1, :lo12:msg_hdr_va
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_VAL_LEN]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_nl
    add     x1, x1, :lo12:msg_nl
    mov     x2, #1
    bl      sys_write_all
    ldp     x29, x30, [sp, #32]
    ldp     x19, x20, [sp], #48
    ret

print_step_line:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #48]
    adrp    x19, g_trn
    add     x19, x19, :lo12:g_trn
    adrp    x22, opt_data
    add     x22, x22, :lo12:opt_data
    mov     x20, x0
    mov     x21, x1
    mov     w0, #1
    adrp    x1, msg_step
    add     x1, x1, :lo12:msg_step
    bl      write_cstr
    mov     w0, #1
    mov     x1, x20
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_slash
    add     x1, x1, :lo12:msg_slash
    bl      write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_STEPS]
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_loss
    add     x1, x1, :lo12:msg_loss
    bl      write_cstr
    ldr     s0, [x19, #TRN_LAST_LOSS]
    fcvt    d0, s0
    mov     w0, #1
    bl      write_f64_4dp
    cbz     x21, .Lps_nv
    mov     w0, #1
    adrp    x1, msg_val
    add     x1, x1, :lo12:msg_val
    bl      write_cstr
    ldr     w0, [x22, #O_VALTMP]
    fmov    s0, w0
    fcvt    d0, s0
    mov     w0, #1
    bl      write_f64_4dp
.Lps_nv:
    mov     w0, #1
    adrp    x1, msg_gnorm
    add     x1, x1, :lo12:msg_gnorm
    bl      write_cstr
    ldr     s0, [x19, #TRN_LAST_GNORM]
    fcvt    d0, s0
    mov     w0, #1
    bl      write_f64_2dp
    mov     w0, #1
    adrp    x1, msg_lr
    add     x1, x1, :lo12:msg_lr
    bl      write_cstr
    ldr     s0, [x19, #TRN_LAST_LR]
    fcvt    d0, s0
    mov     w0, #1
    bl      write_f64_6dp
    ldr     x0, [x22, #O_STEPEN]
    ldr     x1, [x22, #O_STEPST]
    sub     x0, x0, x1
    cbnz    x0, .Lps_tm
    mov     x0, #1
.Lps_tm:
    scvtf   d0, x0
    str     d0, [x22, #O_TMTMP]
    mov     w0, #1
    adrp    x1, msg_ms_sep
    add     x1, x1, :lo12:msg_ms_sep
    bl      write_cstr
    ldr     d0, [x22, #O_TMTMP]
    adrp    x1, md_1e6
    ldr     d1, [x1, :lo12:md_1e6]
    fdiv    d0, d0, d1
    mov     w0, #1
    bl      write_f64_2dp
    mov     w0, #1
    adrp    x1, msg_ms_tps
    add     x1, x1, :lo12:msg_ms_tps
    bl      write_cstr
    ldr     x0, [x19, #TRN_BT]
    scvtf   d0, x0
    adrp    x1, md_1e9
    ldr     d1, [x1, :lo12:md_1e9]
    fmul    d0, d0, d1
    ldr     d1, [x22, #O_TMTMP]
    fdiv    d0, d0, d1
    mov     w0, #1
    bl      write_f64_2dp
    mov     w0, #1
    adrp    x1, msg_tps_nl
    add     x1, x1, :lo12:msg_tps_nl
    bl      write_cstr
    ldp     x29, x30, [sp, #48]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

print_sample_block:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x29, [sp, #16]
    stp     x30, x22, [sp, #32]         /* save x22 — main's loop counter; we
                                           clobber it below as the opt_data base */
    sub     sp, sp, #16                 /* [sp] = sample rng */
    adrp    x22, opt_data
    add     x22, x22, :lo12:opt_data
    mov     x20, x0
    ldr     x8, =0x9E3779B97F4A7C15
    eor     x8, x8, x20
    orr     x8, x8, #1
    str     x8, [sp]
    /* wave-11: TUI sample capture (mirrors x86 main.asm:1574-1587).  In TUI
     * mode capture the sample into tui.S's Live Sample buffer + re-render the
     * frame; plain mode writes the header/footer to stdout as before. */
    ldr     x0, [x22, #O_TUIACT]
    cbnz    x0, .Ltui_sample_begin
    mov     w0, #1
    adrp    x1, msg_samp_hdr
    add     x1, x1, :lo12:msg_samp_hdr
    bl      write_cstr
    mov     w0, #1
    mov     x1, x20
    bl      write_u64
    mov     w0, #1
    adrp    x1, msg_samp_hdr2
    add     x1, x1, :lo12:msg_samp_hdr2
    bl      write_cstr
    b       .Lpsb_generate
.Ltui_sample_begin:
    mov     x0, x20                      /* step */
    bl      tui_sample_begin
.Lpsb_generate:
    ldr     w9, [x22, #O_TEMP]
    fmov    s0, w9
    ldr     w10, [x22, #O_TOPP]
    fmov    s1, w10
    ldr     x0, [x22, #O_PROMPT]
    ldr     x1, [x22, #O_STOK]
    mov     x2, sp
    bl      gpt_sample
    ldr     x0, [x22, #O_TUIACT]
    cbz     x0, .Lpsb_plain_end
    bl      tui_sample_end
    bl      tui_render
    b       .Lpsb_restore
.Lpsb_plain_end:
    mov     w0, #1
    adrp    x1, msg_samp_end
    add     x1, x1, :lo12:msg_samp_end
    bl      write_cstr
.Lpsb_restore:
    add     sp, sp, #16
    ldp     x30, x22, [sp, #32]         /* restore x22 (main's loop counter) */
    ldp     x21, x29, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* ---- number formatting (4dp/6dp local; 2dp in syscalls.S) ------------ */
write_f64_4dp:
    mov     x1, #10000
    mov     w2, #4
    b       write_f64_ndp
write_f64_6dp:
    ldr     x1, =1000000
    mov     w2, #6
write_f64_ndp:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #80]
    mov     x19, x0                     /* fd */
    mov     x20, x1                     /* scale */
    mov     w21, w2                     /* digits */
    ucvtf   d1, x20
    fmul    d0, d0, d1
    adrp    x8, md_half
    ldr     d1, [x8, :lo12:md_half]
    fadd    d0, d0, d1
    fcvtzs  x0, d0
    cmp     x0, #0
    b.lt    .Lwn_zero
    udiv    x22, x0, x20
    mul     x9, x22, x20
    sub     x23, x0, x9                 /* frac */
    mov     x0, x19
    mov     x1, x22
    bl      write_u64
    add     x24, sp, #64
    mov     w8, #'.'
    strb    w8, [x24]
    mov     x10, x23
    mov     x11, x21
.Lwn_dl:
    mov     x1, #10
    udiv    x12, x10, x1
    mul     x12, x12, x1
    sub     x13, x10, x12
    add     x13, x13, #'0'
    strb    w13, [x24, x11]
    sub     x11, x11, #1
    udiv    x10, x10, x1
    cbnz    x11, .Lwn_dl
    mov     x0, x19
    mov     x1, x24
    add     x2, x21, #1
    bl      sys_write_all
    b       .Lwn_ret
.Lwn_zero:
    mov     x22, xzr
    mov     x23, xzr
    b       .Lwn_p_after
.Lwn_p_after:
    mov     x0, x19
    mov     x1, x22
    bl      write_u64
    add     x24, sp, #64
    mov     w8, #'.'
    strb    w8, [x24]
    mov     x10, xzr
    mov     x11, x21
    b       .Lwn_dl
.Lwn_ret:
    ldp     x29, x30, [sp, #80]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

/* ---- TUI entry points provided by tui.o (tui.S, wave-11 port) ----------
 * tui_isatty_stdout / tui_init / tui_record_train / tui_record_val /
 * tui_sample_begin / tui_sample_end / tui_render / tui_finish, plus
 * g_sample_capture + tui_sample_push_byte (the model.S gpt_sample hook),
 * are all defined in tui.S and resolved at link.  The pre-port weak stubs
 * that let main.S link plain-only are removed now that tui.o is always
 * linked into asm-gpt-a64. */

    .section .rodata
    .align 2
mc_f:
    .float 0.00001
    .float 10000.0
    .float 1.0
    .float 0.001
    .float 0.1
    .float 0.8
    .float 0.95
ck_magicv:
    .int CKPT_MAGIC
    .int CKPT_VERSION
    .align 3
md_half:
    .double 0.5
md_1e6:
    .double 1000000.0
md_1e9:
    .double 1000000000.0

flg_data:          .asciz "--data"
flg_steps:         .asciz "--steps"
flg_threads:       .asciz "--threads"
flg_batch:         .asciz "--batch"
flg_seq:           .asciz "--seq"
flg_dim:           .asciz "--dim"
flg_layers:        .asciz "--layers"
flg_heads:         .asciz "--heads"
flg_hidden:        .asciz "--hidden"
flg_lr:            .asciz "--lr"
flg_wd:            .asciz "--wd"
flg_grad_clip:     .asciz "--grad-clip"
flg_warmup:        .asciz "--warmup"
flg_seed:          .asciz "--seed"
flg_t:             .asciz "-t"
flg_eval_every:    .asciz "--eval-every"
flg_eval_batches:  .asciz "--eval-batches"
flg_log_every:     .asciz "--log-every"
flg_sample_every:  .asciz "--sample-every"
flg_sample_tokens: .asciz "--sample-tokens"
flg_temp:          .asciz "--temp"
flg_topp:          .asciz "--topp"
flg_save:          .asciz "--save"
flg_load:          .asciz "--load"
flg_sample_only:   .asciz "--sample-only"
flg_tui:           .asciz "--tui"
flg_plain:         .asciz "--plain"
flg_prompt:        .asciz "--prompt"
flg_dump_debug:    .asciz "--dump-debug"
flg_h:             .asciz "-h"
flg_help:          .asciz "--help"
def_prompt:        .asciz "\n"

msg_nl:            .byte 10, 0
msg_hdr_1:         .asciz "[asm-gpt-train] Pure AArch64 Mini-GPT (FP32 NEON, zero libc) | L="
msg_hdr_d:         .asciz " D="
msg_hdr_h:         .asciz " H="
msg_hdr_ff:        .asciz " FF="
msg_hdr_v:         .asciz " V="
msg_hdr_p:         .asciz " params="
msg_hdr_2:         .asciz "[asm-gpt-train] B="
msg_hdr_t:         .asciz " T="
msg_hdr_steps:     .asciz " steps="
msg_hdr_thr:       .asciz " threads="
msg_hdr_tr:        .asciz " train_tok="
msg_hdr_va:        .asciz " val_tok="
msg_init_val:      .asciz "[asm-gpt-train] step 0 (init) | val_loss="
msg_step:          .asciz "step "
msg_slash:         .asciz "/"
msg_loss:          .asciz " | train_loss="
msg_val:           .asciz " | val_loss="
msg_gnorm:         .asciz " | gnorm="
msg_lr:            .asciz " | lr="
msg_ms_sep:        .asciz " | "
msg_ms_tps:        .asciz " ms ("
msg_tps_nl:        .asciz " tok/s)\n"
msg_samp_hdr:      .asciz "--- sample @ step "
msg_samp_hdr2:     .asciz " ---\n"
msg_samp_end:      .asciz "\n--- end sample ---\n"
msg_saved:         .asciz "[asm-gpt-train] saved checkpoint: "
msg_done_1:        .asciz "[asm-gpt-train] done: "
msg_done_2:        .asciz " steps in "
msg_done_3:        .asciz " s ("
msg_done_4:        .asciz " ms/step, "
msg_done_5:        .asciz " train tok/s, threads="
msg_close_nl:      .asciz ")\n"
msg_err_need_load: .asciz "error: --sample-only requires --load <ckpt>\n"
msg_err_data:      .asciz "error: failed to load dataset\n"
msg_err_data_short: .asciz "error: dataset too short for --seq (the train and val splits need seq + 1 bytes each)\n"
msg_err_ckpt:      .asciz "error: failed to load checkpoint\n"
msg_err_save:      .asciz "error: failed to save checkpoint\n"
msg_err_oom:       .asciz "error: mmap arena allocation failed\n"
msg_err_shape:     .asciz "error: --dim, --hidden and head_dim must be multiples of 16, and --heads must divide --dim\n"
msg_usage:         .asciz "asm-gpt-train (pure AArch64 Mini-GPT trainer, zero libc) — flags: see 03-minigpt-train/README.md\n"
dbg_f_meta:        .asciz "meta.bin"
dbg_f_init_w:      .asciz "init_weights.bin"
dbg_f_bx:          .asciz "batch_x.bin"
dbg_f_by:          .asciz "batch_y.bin"
dbg_f_g0:          .asciz "step0_grads.bin"
dbg_f_losses:      .asciz "losses.bin"
dbg_f_lrs:         .asciz "lrs.bin"

    .bss
    .align 4
s_mstack:
    .zero 524288
    .align 3
opt_data:
    .zero O_SIZE
    .align 2
dbg_losses:
    .zero 16384                        /* 4096 * f32 — per-step loss */
dbg_lrs:
    .zero 16384                        /* 4096 * f32 — per-step lr */
