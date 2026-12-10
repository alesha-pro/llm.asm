/* ===========================================================================
 * 06 Zero-App-OS — zapp_ai port, batch B1: the foundations.
 * Lift of src/zapp_ai.asm lines 186-379 (the private libc subset + fmt_u64
 * that the rest of the 4508-line module calls).  Kept in its own file so the
 * module boundaries match the x86 build.
 *
 * Lift rules applied here (memory RETRO #291/#296/#22/#133/#285):
 *   - SysV -> AAPCS64 arguments are mapped POSITIONALLY, never by reusing the
 *     source's role names.
 *   - every callee-saved register touched is saved (these routines deliberately
 *     use only caller-saved x0-x17, so they preserve x19-x30 for free).
 *   - gas has no NASM per-function local labels: `.loop`/`.done` would collide
 *     across functions, so every label is prefixed with its function.
 *   - 32-bit writes zero-extend: byte operands are masked with `and`/`ubfm`,
 *     never `mov xN, wM` (gas rejects that form).
 * ========================================================================= */

    .set FP_PRESERVE, 0                 /* no frame-pointer frame here */

    .section .rodata
    .balign 16
/* zapp_ai.asm:189-192 */
    .globl str_hex_lower
str_hex_lower:
    .asciz "0123456789abcdef"
    .globl str_hex_upper
str_hex_upper:
    .asciz "0123456789ABCDEF"
    .globl str_null
str_null:
    .asciz "(null)"
    .globl str_empty
str_empty:
    .asciz ""

    .text

/* ---------------------------------------------------------------------------
 * void *zapp_memset(void *dst, int c, size_t n)      x86 zapp_ai.asm:200
 * x86: rdi=dst, esi=c, rdx=n -> rax=dst;  AAPCS64: x0, w1, x2 -> x0.
 * Scalar byte loop == the x86 `rep stosb`.  A72 NEON fill is an optimisation
 * candidate (the objective's "Pi4 acceleration" pass), not part of the lift.
 * ------------------------------------------------------------------------- */
    .globl zapp_memset
    .globl memset
    .type  zapp_memset, @function
zapp_memset:
memset:
    mov   x8, x0
    and   w4, w1, #0xFF
    cbz   x2, .Lms_done
.Lms_lp:
    strb  w4, [x0], #1
    subs  x2, x2, #1
    b.ne  .Lms_lp
.Lms_done:
    mov   x0, x8
    ret
    .size zapp_memset, .-zapp_memset

/* ---------------------------------------------------------------------------
 * void *zapp_memcpy(void *dst, const void *src, size_t n)   x86 :214
 * x86: rdi, rsi, rdx -> rax=dst;  AAPCS64: x0, x1, x2 -> x0.
 * ------------------------------------------------------------------------- */
    .globl zapp_memcpy
    .globl memcpy
    .type  zapp_memcpy, @function
zapp_memcpy:
memcpy:
    mov   x8, x0
    cbz   x2, .Lmc_done
.Lmc_lp:
    ldrb  w9, [x1], #1
    strb  w9, [x0], #1
    subs  x2, x2, #1
    b.ne  .Lmc_lp
.Lmc_done:
    mov   x0, x8
    ret
    .size zapp_memcpy, .-zapp_memcpy

/* ---------------------------------------------------------------------------
 * void *zapp_memmove(void *dst, const void *src, size_t n)  x86 :227
 * Backward copy whenever dst > src (the x86 does this even for non-overlapping
 * ranges — copied verbatim, it is still correct), forward when dst < src,
 * nothing when equal or n == 0.
 * ------------------------------------------------------------------------- */
    .globl zapp_memmove
    .globl memmove
    .type  zapp_memmove, @function
zapp_memmove:
memmove:
    mov   x8, x0
    cbz   x2, .Lmv_done
    cmp   x0, x1
    b.eq  .Lmv_done
    b.lo  .Lmv_fwd                     /* unsigned dst < src -> forward */
    add   x0, x0, x2
    sub   x0, x0, #1
    add   x1, x1, x2
    sub   x1, x1, #1
.Lmv_blp:
    ldrb  w9, [x1], #-1
    strb  w9, [x0], #-1
    subs  x2, x2, #1
    b.ne  .Lmv_blp
    b     .Lmv_done
.Lmv_fwd:
.Lmv_flp:
    ldrb  w9, [x1], #1
    strb  w9, [x0], #1
    subs  x2, x2, #1
    b.ne  .Lmv_flp
.Lmv_done:
    mov   x0, x8
    ret
    .size zapp_memmove, .-zapp_memmove

/* ---------------------------------------------------------------------------
 * size_t zapp_strlen(const char *s)                 x86 :254
 * NULL-safe -> 0.
 * ------------------------------------------------------------------------- */
    .globl zapp_strlen
    .type  zapp_strlen, @function
zapp_strlen:
    mov   x8, xzr
    cbz   x0, .Lsl_done
.Lsl_lp:
    ldrb  w9, [x0, x8]
    cbz   w9, .Lsl_done
    add   x8, x8, #1
    b     .Lsl_lp
.Lsl_done:
    mov   x0, x8
    ret
    .size zapp_strlen, .-zapp_strlen

/* ---------------------------------------------------------------------------
 * int zapp_strcmp(const char *a, const char *b)     x86 :270
 * -> eax = (uint8)*a - (uint8)*b at the first difference / at NUL.
 * ------------------------------------------------------------------------- */
    .globl zapp_strcmp
    .type  zapp_strcmp, @function
zapp_strcmp:
.Lsc_lp:
    ldrb  w8, [x0]
    ldrb  w9, [x1]
    cmp   w8, w9
    b.ne  .Lsc_diff
    cbz   w8, .Lsc_eq
    add   x0, x0, #1
    add   x1, x1, #1
    b     .Lsc_lp
.Lsc_diff:
    sub   w0, w8, w9
    ret
.Lsc_eq:
    mov   w0, wzr
    ret
    .size zapp_strcmp, .-zapp_strcmp

/* ---------------------------------------------------------------------------
 * int zapp_strncmp(const char *a, const char *b, size_t n)   x86 :292
 * ------------------------------------------------------------------------- */
    .globl zapp_strncmp
    .type  zapp_strncmp, @function
zapp_strncmp:
    mov   x8, xzr
.Lsn_lp:
    cmp   x8, x2
    b.hs  .Lsn_eq
    ldrb  w9, [x0, x8]
    ldrb  w10, [x1, x8]
    cmp   w9, w10
    b.ne  .Lsn_diff
    cbz   w9, .Lsn_diff                /* equal NULs -> 0 via the sub below */
    add   x8, x8, #1
    b     .Lsn_lp
.Lsn_diff:
    sub   w0, w9, w10
    ret
.Lsn_eq:
    mov   w0, wzr
    ret
    .size zapp_strncmp, .-zapp_strncmp

/* ---------------------------------------------------------------------------
 * uint32 fmt_u64(char *buf, size_t cap, uint64 v, uint32 base, uint32 upper,
 *                uint32 pad_width, uint8 pad_ch)          x86 zapp_ai.asm:318
 *
 * Positional lift of the x86 internal convention rdi,rsi,rdx,ecx,r8d,r9d,r10b
 * -> x0,x1,x2,w3,w4,w5,w6 (RETRO #291).  Semantics, reproduced by the C model
 * of the same control flow:
 *   - digits go into a 32-byte scratch buffer LSB-first, capped at 30 digits;
 *   - v == 0 emits the single digit '0';
 *   - padding is emitted while (count_so_far < pad_width);
 *   - a byte is written only while out+1 < cap, so index cap-1 is never
 *     touched and NO terminator is written by this function;
 *   - the return value is the untruncated character count (snprintf style).
 * ------------------------------------------------------------------------- */
    .globl fmt_u64
    .type  fmt_u64, @function
fmt_u64:
    sub   sp, sp, #48
    mov   x12, x0                       /* park buf: x4 still holds `upper` */
    mov   x0, x2                        /* x0 = v (the division accumulator) */
    mov   w2, w3                        /* w2 = base */
    mov   w8, w5                        /* w8 = pad_width */
    and   w9, w6, #0xFF                 /* w9 = pad_ch */
    adrp  x3, str_hex_lower
    add   x3, x3, :lo12:str_hex_lower
    cbz   w4, .LfU_dig_ok
    adrp  x3, str_hex_upper
    add   x3, x3, :lo12:str_hex_upper
.LfU_dig_ok:
    mov   x4, x12                       /* buf */
    mov   x6, sp                       /* tmp */
    mov   x5, xzr                      /* n = 0 */
    cbnz  x0, .LfU_div
    mov   w10, #0x30                   /* '0' */
    strb  w10, [x6]
    mov   w5, #1
    b     .LfU_pad
.LfU_div:
    cmp   x5, #30
    b.ge  .LfU_pad
    udiv  x10, x0, x2                  /* q = v / base */
    msub  x11, x10, x2, x0             /* r = v - q*base */
    mov   x0, x10
    ldrb  w11, [x3, x11]
    strb  w11, [x6, x5]
    add   x5, x5, #1
    cbnz  x0, .LfU_div
.LfU_pad:
    mov   x0, xzr                      /* out = 0 */
    mov   x7, x5                       /* i = n */
.LfU_pl:
    cmp   x7, x8
    b.ge  .LfU_digits
    add   x10, x0, #1
    cmp   x10, x1
    b.ge  .LfU_ps
    strb  w9, [x4, x0]
.LfU_ps:
    mov   x0, x10
    add   x7, x7, #1
    b     .LfU_pl
.LfU_digits:
    mov   x7, x5
    sub   x7, x7, #1                   /* i = n - 1 */
.LfU_dl:
    cmp   x7, #0
    b.lt  .LfU_done
    add   x10, x0, #1
    cmp   x10, x1
    b.ge  .LfU_ds
    ldrb  w11, [x6, x7]
    strb  w11, [x4, x0]
.LfU_ds:
    mov   x0, x10
    sub   x7, x7, #1
    b     .LfU_dl
.LfU_done:
    add   sp, sp, #48
    ret
    .size fmt_u64, .-fmt_u64

/* ===========================================================================
 * BATCH B2 — the printf family (src/zapp_ai.asm:381-653).
 *
 * va_list translation (the one unavoidable ABI difference, documented rather
 * than hidden): the SysV ap is {u32 gp_offset, u32 fp_offset, void *overflow,
 * void *reg_save} with the GP window ending at 48 (6 registers rdi..r9 minus
 * the 0 used here -> offsets 0..40 reachable).  AAPCS64 has 8 GP argument
 * registers, so the SAME struct shape is kept and only the bound changes to
 * 64; reg_save is an 8-entry array indexed by the register number, exactly as
 * the x86 producer does it.  There is no float vararg path (no %f exists in
 * this formatter), so fp_offset is dropped.
 *
 * arm64 ap layout:  +0 u32 gp_offset | +8 u64 overflow | +16 u64 reg_save
 * ========================================================================= */

    .macro VSB reg                    /* == the x86 VSN_PUTC (zapp_ai.asm:385) */
    add   x9, x23, #1
    cmp   x9, x20
    b.ge  9f
    strb  \reg, [x19, x23]
9:  add   x23, x23, #1
    .endm

    .macro VSG dst                    /* == the x86 VA_ARG_GP (zapp_ai.asm:394) */
    ldr   w9, [x22]
    cmp   x9, #64
    b.hs  7f
    ldr   x10, [x22, #16]
    ldr   \dst, [x10, x9]
    add   w9, w9, #8
    str   w9, [x22]
    b     8f
7:  ldr   x10, [x22, #8]
    ldr   \dst, [x10]
    add   x10, x10, #8
    str   x10, [x22, #8]
8:
    .endm

/* ---------------------------------------------------------------------------
 * int32 zapp_vsnprintf(char *buf, size_t cap, const char *fmt, ap *ap)
 * x86 zapp_ai.asm:414.  rdi,rsi,rdx,rcx -> x0,x1,x2,x3.  Internals keep the
 * x86 role map: r12->x19 buf, r13->x20 cap, r14->x21 p, r15->x22 ap,
 * rbx->x23 pos, rbp->x24 is_long, r9->x25 width, r10b->x26 pad_ch,
 * tmp[32] -> x27 (the frame bottom).
 * ------------------------------------------------------------------------- */
    .globl zapp_vsnprintf
    .type  zapp_vsnprintf, @function
zapp_vsnprintf:
    sub   sp, sp, #160
    stp   x19, x20, [sp, #64]
    stp   x21, x22, [sp, #80]
    stp   x23, x24, [sp, #96]
    stp   x25, x26, [sp, #112]
    stp   x27, x28, [sp, #128]
    /* x30 needs its own slot: [sp,#128] covers bytes 128..143, so the previous
     * `str x30, [sp,#136]` landed on the saved x28 and every caller that held a
     * live x28 across a printf call silently received a code address back
     * (found in batch B6: llen came out as zapp_snprintf+0x3c).  tmp is 0..31 and
     * the va copy 32..63, so the frame has to be 160 for the link register. */
    str   x30, [sp, #144]
    mov   x19, x0
    mov   x20, x1
    mov   x21, x2
    mov   x22, x3
    mov   x23, xzr                   /* pos = 0 */
    mov   x27, sp                    /* tmp[32] */
.Lvs_loop:
    ldrb  w4, [x21]
    cbz   w4, .Lvs_done
    cmp   w4, #0x25                  /* '%' */
    b.eq  .Lvs_pct
    VSB   w4
    add   x21, x21, #1
    b     .Lvs_loop
.Lvs_pct:
    add   x21, x21, #1
    mov   w26, #0x20                 /* pad_ch = ' ' */
    ldrb  w4, [x21]
    cmp   w4, #0x30                  /* '0' */
    b.ne  .Lvs_width
    mov   w26, #0x30
    add   x21, x21, #1
.Lvs_width:
    mov   x25, xzr                   /* width = 0 */
.Lvs_wlp:
    ldrb  w4, [x21]
    sub   w4, w4, #0x30
    cmp   w4, #9
    b.hi  .Lvs_long                  /* unsigned: also catches chars < '0' */
    mov   w5, #10
    mul   x25, x25, x5
    add   x25, x25, x4
    add   x21, x21, #1
    b     .Lvs_wlp
.Lvs_long:
    mov   x24, xzr                   /* is_long = 0 */
.Lvs_lloop:
    ldrb  w4, [x21]
    cmp   w4, #0x6C                  /* 'l' */
    b.ne  .Lvs_disp
    mov   w24, #1
    add   x21, x21, #1
    b     .Lvs_lloop
.Lvs_disp:
    ldrb  w4, [x21]
    cbz   w4, .Lvs_done
    add   x21, x21, #1
    cmp   w4, #0x25
    b.eq  .Lvs_pct_spec
    cmp   w4, #0x63                  /* 'c' */
    b.eq  .Lvs_c
    cmp   w4, #0x73                  /* 's' */
    b.eq  .Lvs_s
    cmp   w4, #0x64                  /* 'd' */
    b.eq  .Lvs_signed
    cmp   w4, #0x69                  /* 'i' */
    b.eq  .Lvs_signed
    cmp   w4, #0x75                  /* 'u' */
    b.eq  .Lvs_unsigned
    cmp   w4, #0x78                  /* 'x' */
    b.eq  .Lvs_hexlo
    cmp   w4, #0x58                  /* 'X' */
    b.eq  .Lvs_hexhi
    mov   w5, w4                     /* unknown: emit '%' then the char */
    mov   w4, #0x25
    VSB   w4
    VSB   w5
    b     .Lvs_loop
.Lvs_pct_spec:
    mov   w4, #0x25
    VSB   w4
    b     .Lvs_loop
.Lvs_c:
    VSG   x5
    and   w4, w5, #0xFF
    VSB   w4
    b     .Lvs_loop
.Lvs_s:
    VSG   x5
    cbnz  x5, .Lvs_s_lp
    adrp  x5, str_null
    add   x5, x5, :lo12:str_null
.Lvs_s_lp:
    ldrb  w4, [x5]
    cbz   w4, .Lvs_loop
    VSB   w4
    add   x5, x5, #1
    b     .Lvs_s_lp
.Lvs_signed:
    VSG   x5
    cbnz  x24, .Lvs_signed_64
    sxtw  x5, w5                     /* movsxd: int argument */
.Lvs_signed_64:
    cmp   x5, #0
    b.ge  .Lvs_signed_pos
    mov   w4, #0x2D                  /* '-' */
    VSB   w4
    neg   x5, x5
    cmp   x25, #0
    b.le  .Lvs_signed_pos
    sub   x25, x25, #1               /* the sign occupies one width slot */
.Lvs_signed_pos:
    mov   x6, #10
    mov   x7, xzr
    b     .Lvs_num
.Lvs_unsigned:
    VSG   x5
    cbnz  x24, .Lvs_u64
    mov   w5, w5                     /* zero-extend: unsigned int */
.Lvs_u64:
    mov   x6, #10
    mov   x7, xzr
    b     .Lvs_num
.Lvs_hexlo:
    VSG   x5
    cbnz  x24, .Lvs_x64                  /* NOTE: the x86 jumps to .x_64, i.e.
                                         * PAST the zero-extend but BEFORE the
                                         * base setup — merging that label away
                                         * would leave base/upper stale. */
    mov   w5, w5                         /* unsigned int */
.Lvs_x64:
    mov   x6, #16
    mov   x7, xzr
    b     .Lvs_num
.Lvs_hexhi:
    VSG   x5
    cbnz  x24, .Lvs_X64
    mov   w5, w5
.Lvs_X64:
    mov   x6, #16
    mov   w7, #1
.Lvs_num:                            /* x5=v x6=base x7=upper, x25/x26 */
    mov   x0, x27
    mov   x1, #32
    mov   x2, x5
    mov   w3, w6
    mov   w4, w7
    mov   w5, w25
    mov   w6, w26
    bl    fmt_u64
    cmp   w0, #31
    b.le  .Lvs_cp_init
    mov   w0, #31                    /* count = min(k, 31) */
.Lvs_cp_init:
    mov   x28, xzr
.Lvs_cp_lp:
    cmp   x28, x0
    b.ge  .Lvs_loop
    ldrb  w4, [x27, x28]
    VSB   w4
    add   x28, x28, #1
    b     .Lvs_cp_lp
.Lvs_done:
    cbz   x20, .Lvs_ret              /* cap == 0 -> no terminator */
    mov   x0, x23
    cmp   x0, x20
    b.lo  .Lvs_term
    sub   x0, x20, #1                /* terminator at cap-1 */
.Lvs_term:
    strb  wzr, [x19, x0]
.Lvs_ret:
    mov   w0, w23
    ldp   x27, x28, [sp, #128]
    ldp   x25, x26, [sp, #112]
    ldp   x23, x24, [sp, #96]
    ldp   x21, x22, [sp, #80]
    ldp   x19, x20, [sp, #64]
    ldr   x30, [sp, #144]
    add   sp, sp, #160
    ret
    .size zapp_vsnprintf, .-zapp_vsnprintf

/* ---------------------------------------------------------------------------
 * int32 zapp_snprintf(char *buf, size_t cap, const char *fmt, ...)
 * x86 zapp_ai.asm:608.  Named args take x0-x2, so the varargs window starts at
 * register 3 (gp_offset = 24) with 5 register slots (x3..x7) and the rest in
 * the caller's argument stack area = incoming sp+8.
 * ------------------------------------------------------------------------- */
    .globl zapp_snprintf
    .type  zapp_snprintf, @function
zapp_snprintf:
    sub   sp, sp, #112
    str   x30, [sp, #104]
    str   x3, [sp, #24]              /* reg_save[3] */
    str   x4, [sp, #32]
    str   x5, [sp, #40]
    str   x6, [sp, #48]
    str   x7, [sp, #56]              /* reg_save[7] */
    mov   w8, #24
    str   w8, [sp, #64]              /* ap.gp_offset */
    add   x9, sp, #112               /* ap.overflow = the incoming sp: unlike
                                     * x86-64, `bl` does not push a return
                                     * address here, so the caller's argument
                                     * slots start at incoming sp+0 (the x86
                                     * producer used rbp+16 for exactly that
                                     * pushed 8 + saved rbp) */
    str   x9, [sp, #72]
    mov   x10, sp                    /* ap.reg_save */
    str   x10, [sp, #80]
    add   x3, sp, #64
    bl    zapp_vsnprintf
    ldr   x30, [sp, #104]
    add   sp, sp, #112
    ret
    .size zapp_snprintf, .-zapp_snprintf

/* ---------------------------------------------------------------------------
 * void ai_printf(const char *fmt, ...)      x86 zapp_ai.asm:630
 * Formats into a 1 KiB buffer then hands it to the unified console.  fmt takes
 * x0, so the varargs window starts at register 1 (gp_offset = 8).
 * ------------------------------------------------------------------------- */
    .globl ai_printf
    .type  ai_printf, @function
ai_printf:
    sub   sp, sp, #1120
    mov   x9, x0                     /* fmt */
    str   x30, [sp, #1112]
    str   x1, [sp, #1032]            /* reg_save[1] */
    str   x2, [sp, #1040]
    str   x3, [sp, #1048]
    str   x4, [sp, #1056]
    str   x5, [sp, #1064]
    str   x6, [sp, #1072]
    str   x7, [sp, #1080]            /* reg_save[7] */
    mov   w8, #8
    str   w8, [sp, #1088]            /* ap.gp_offset */
    add   x10, sp, #1120             /* ap.overflow = the incoming sp (see the
                                     * zapp_snprintf note on A64 stack args) */
    str   x10, [sp, #1096]
    add   x10, sp, #1024
    str   x10, [sp, #1104]           /* ap.reg_save */
    mov   x0, sp                     /* buf = tmp[1024] */
    mov   x1, #1024                  /* cap */
    mov   x2, x9
    add   x3, sp, #1088
    bl    zapp_vsnprintf
    mov   x0, sp
    bl    console_write_cstr
    ldr   x30, [sp, #1112]
    add   sp, sp, #1120
    ret
    .size ai_printf, .-ai_printf

/* ===========================================================================
 * BATCH B3 — SECTION 2 text layer (src/zapp_ai.asm:658-981)
 *   skip_think_and_fence, clean_uasm_line, extract_uasm_clean,
 *   text_starts_with_patch
 *
 * These are `static` on x86; they are .globl here only so the kernel test
 * harness can drive them directly.  Intermediate labels from the source are
 * reproduced rather than merged away: RETRO #306 (batch B2) was exactly a
 * dropped intermediate label silently skipping required setup.
 *
 * The marker strings come from tok.inc, auto-extracted from the x86 .rodata,
 * because a hand-typed "<|im_start|>" in the first draft of these tests was
 * actually 12 bytes and silently turned every think-block case into a no-op.
 * ========================================================================= */

    .section .rodata
    .include "macros.inc"
    .include "tok.inc"
/* consts.inc / strpool.inc are generated by tools/extract_rodata.py from the
 * x86 sources: every rodata string and every %define of SECTION 3 onwards comes
 * from the program, never from a transcription, so a mistyped literal cannot
 * silently change a UI assertion.  Names the port already defines are dropped
 * by the generator, hence no duplicates. */

/* PHYS_DIRECT_BASE is zero here, not the x86 512 GiB: boot.S builds an identity map,
 * so physical and virtual are the same number.  The override lives in
 * tools/extract_rodata.py (ARCH_OVERRIDE) rather than in a .set below, because
 * consts.inc is rewritten on every extraction and a fix placed here would be
 * silently reverted the next time the generator ran. */

/* Arm64-only: the top of backed RAM, and the reason the nvdimm probe loop needs a
 * bound the x86 version does not.
 *
 * Makefile:40 runs `-M virt -m 512M`, so DRAM is [0x40000000, 0x60000000).  The five
 * probes in nvdimm_probes are 4..8 GiB -- every one of them ABOVE that range.  The MMU
 * identity-maps 0..37 GiB as NormalWB, so the access translates cleanly and then faults
 * anyway, because a page-table entry says nothing about whether qemu put RAM behind it.
 * x86 gets away with the same code because its direct map is a region the bootloader
 * populates, not a window onto whatever DRAM happens to exist.
 *
 * Hence the bound in .Lai_nv_loop: a probe above RAM_END is not "not a model", it is
 * unreadable, and reading it costs a panic instead of a skip.  Written by hand rather
 * than extracted because x86 has no such name, so there is nothing to collide with.
 * Coupled to the Makefile's -m and documented as such: raising -m without raising this
 * leaves real RAM unprobed, which fails safe -- the model is simply not found. */
    .set RAM_END, 0xC0000000   /* m139: -m 2G -> DRAM [0x40000000,0xC0000000) */

    .include "consts.inc"
    .include "strpool.inc"
    .text

/* skip ' ', '\t', '\r', '\n' — the x86 four-cmp chain, fall-through on miss
 * so back-to-back expansions never reference a stale numeric label. */
    .macro WSIP r
9:  ldrb  w9, [\r]
    cmp   w9, #0x20
    b.eq  8f
    cmp   w9, #9
    b.eq  8f
    cmp   w9, #13
    b.eq  8f
    cmp   w9, #10
    b.ne  7f
8:  add   \r, \r, #1
    b     9b
7:
    .endm

/* ---------------------------------------------------------------------------
 * const char *skip_think_and_fence(const char *raw, bool *unclosed)
 * x86 :670.  rdi,rsi -> x0,x1 ; rax -> x0.
 * Role map: r12->x19 p, r13->x20 unclosed, rbx->x21 scan.
 * ------------------------------------------------------------------------- */
    .globl skip_think_and_fence
    .type  skip_think_and_fence, @function
skip_think_and_fence:
    stp   x19, x20, [sp, #-16]!
    stp   x21, x30, [sp, #-16]!
    mov   x19, x0
    mov   x20, x1
    cbz   x20, .Lstf_noclr
    strb  wzr, [x20]                   /* *unclosed = false */
.Lstf_noclr:
    cbnz  x19, .Lstf_ws1
    adrp  x0, str_empty                /* NULL input: the x86 returns the empty
                                        * literal, not NULL */
    add   x0, x0, :lo12:str_empty
    b     .Lstf_ret
.Lstf_ws1:
    WSIP  x19
    mov   x0, x19                      /* the x86 reloads rdi: w0 holds a byte
                                        * from the whitespace scan */
    adrp  x1, str_think_open
    add   x1, x1, :lo12:str_think_open
    mov   x2, #7
    bl    zapp_strncmp
    cbnz  w0, .Lstf_ws2
    add   x21, x19, #7                 /* end = p + 7 */
.Lstf_find:
    ldrb  w0, [x21]
    cbz   w0, .Lstf_unclosed
    mov   x0, x21                      /* the x86 `mov rdi, rbx` */
    adrp  x1, str_think_close
    add   x1, x1, :lo12:str_think_close
    mov   x2, #8
    bl    zapp_strncmp
    cbz   w0, .Lstf_found
    add   x21, x21, #1
    b     .Lstf_find
.Lstf_found:
    add   x19, x21, #8                 /* p = end + 8 */
    b     .Lstf_ws2
.Lstf_unclosed:
    cbz   x20, .Lstf_retp
    mov   w0, #1
    strb  w0, [x20]
    b     .Lstf_retp                   /* returns p, NOT the scan end */
.Lstf_ws2:
    WSIP  x19
.Lstf_fence:
    ldrb  w0, [x19]
    cmp   w0, #0x60                    /* '`' */
    b.ne  .Lstf_retp
    ldrb  w0, [x19, #1]
    cmp   w0, #0x60
    b.ne  .Lstf_retp
    ldrb  w0, [x19, #2]
    cmp   w0, #0x60
    b.ne  .Lstf_retp
.Lstf_feol:
    ldrb  w0, [x19]
    cbz   w0, .Lstf_retp
    cmp   w0, #10
    b.eq  .Lstf_fnl
    add   x19, x19, #1
    b     .Lstf_feol
.Lstf_fnl:
    add   x19, x19, #1
.Lstf_retp:
    mov   x0, x19
.Lstf_ret:
    ldp   x21, x30, [sp], #16
    ldp   x19, x20, [sp], #16
    ret
    .size skip_think_and_fence, .-skip_think_and_fence

/* ---------------------------------------------------------------------------
 * bool clean_uasm_line(const char *ls, const char *le,
 *                      const char **out_ls, const char **out_le)
 * x86 :774.  rdi,rsi,rdx,rcx -> x0,x1,x2,x3 ; eax -> w0.
 * Leaf: only scratch registers, nothing to preserve.
 * ------------------------------------------------------------------------- */
    .globl clean_uasm_line
    .type  clean_uasm_line, @function
clean_uasm_line:
    mov   x8, x0                       /* q = ls */
.Lcul_semi:
    cmp   x8, x1
    b.hs  .Lcul_left
    ldrb  w9, [x8]
    cmp   w9, #0x3b                    /* ';' */
    b.eq  .Lcul_found
    add   x8, x8, #1
    b     .Lcul_semi
.Lcul_found:
    mov   x1, x8                       /* le = q */
.Lcul_left:
    cmp   x0, x1
    b.hs  .Lcul_false
    ldrb  w9, [x0]
    cmp   w9, #0x20
    b.eq  .Lcul_tl
    cmp   w9, #9
    b.eq  .Lcul_tl
    cmp   w9, #13                      /* '\r' */
    b.ne  .Lcul_right
.Lcul_tl:
    add   x0, x0, #1
    b     .Lcul_left
.Lcul_right:
    cmp   x1, x0
    b.ls  .Lcul_false
    ldrb  w9, [x1, #-1]
    cmp   w9, #0x20
    b.eq  .Lcul_tr
    cmp   w9, #9
    b.eq  .Lcul_tr
    cmp   w9, #13
    b.ne  .Lcul_comment
.Lcul_tr:
    sub   x1, x1, #1
    b     .Lcul_right
.Lcul_comment:
    cmp   x0, x1
    b.hs  .Lcul_false
    ldrb  w9, [x0]
    cmp   w9, #0x23                    /* '#' */
    b.eq  .Lcul_false
    cmp   w9, #0x2f                    /* '/' */
    b.ne  .Lcul_ok
    add   x8, x0, #1
    cmp   x8, x1
    b.hs  .Lcul_ok
    ldrb  w9, [x0, #1]
    cmp   w9, #0x2f
    b.eq  .Lcul_false
.Lcul_ok:
    str   x0, [x2]
    str   x1, [x3]
    mov   w0, #1
    ret
.Lcul_false:
    mov   w0, wzr
    ret
    .size clean_uasm_line, .-clean_uasm_line

/* ---------------------------------------------------------------------------
 * int extract_uasm_clean(const char *raw, char *dst, int cap)
 * x86 :842.  rdi,rsi,edx -> x0,x1,w2 ; eax -> w0.
 * r12->x23 dst, r13d->w24 cap, r14->x19 p, r15d->w20 out,
 * [rsp]=cls->[sp], [rsp+8]=cle->[sp,#8] (held in x21/x22 after the call),
 * rdi=ls->x25, rsi=le->x26, rbx=llen->w25.
 * ------------------------------------------------------------------------- */
    .globl extract_uasm_clean
    .type  extract_uasm_clean, @function
extract_uasm_clean:
    sub   sp, sp, #96
    stp   x19, x20, [sp, #16]
    stp   x21, x22, [sp, #32]
    stp   x23, x24, [sp, #48]
    stp   x25, x26, [sp, #64]
    str   x30, [sp, #80]
    mov   x23, x1                      /* dst */
    mov   w24, w2                      /* cap */
    mov   x1, xzr                      /* unclosed = NULL */
    bl    skip_think_and_fence
    mov   x19, x0                      /* p */
    mov   w20, wzr                     /* out = 0 */
.Lxc_loop:
    ldrb  w0, [x19]
    cbz   w0, .Lxc_done
    add   w0, w20, #2
    cmp   w0, w24
    b.ge  .Lxc_done                    /* signed, as the x86 jge */
    ldrb  w0, [x19]
    cmp   w0, #0x60
    b.ne  .Lxc_eol
    ldrb  w0, [x19, #1]
    cmp   w0, #0x60
    b.ne  .Lxc_eol
    ldrb  w0, [x19, #2]
    cmp   w0, #0x60
    b.eq  .Lxc_done
.Lxc_eol:
    mov   x25, x19                     /* ls = p */
.Lxc_eolp:
    ldrb  w0, [x19]
    cbz   w0, .Lxc_got
    cmp   w0, #10
    b.eq  .Lxc_got
    add   x19, x19, #1
    b     .Lxc_eolp
.Lxc_got:
    mov   x26, x19                     /* le = p */
    ldrb  w0, [x19]
    cmp   w0, #10
    b.ne  .Lxc_clean
    add   x19, x19, #1
.Lxc_clean:
    mov   x0, x25
    mov   x1, x26
    mov   x2, sp
    add   x3, sp, #8
    bl    clean_uasm_line
    cbz   w0, .Lxc_loop
    ldp   x21, x22, [sp]               /* cls, cle */
    add   x4, x21, #2                  /* closing fence? */
    cmp   x4, x22
    b.hs  .Lxc_copy
    ldrb  w0, [x21]
    cmp   w0, #0x60
    b.ne  .Lxc_copy
    ldrb  w0, [x21, #1]
    cmp   w0, #0x60
    b.ne  .Lxc_copy
    ldrb  w0, [x21, #2]
    cmp   w0, #0x60
    b.ne  .Lxc_copy
    b     .Lxc_done
.Lxc_copy:
    sub   x4, x22, x21
    mov   w25, w4                      /* llen */
    add   w0, w20, w25
    add   w0, w0, #2
    cmp   w0, w24
    b.ge  .Lxc_done
    add   x0, x23, x20
    mov   x1, x21
    mov   x2, x4
    bl    zapp_memcpy
    add   w20, w20, w25
    mov   w0, #10
    strb  w0, [x23, x20]
    add   w20, w20, #1
    b     .Lxc_loop
.Lxc_done:
    mov   w0, wzr
    strb  w0, [x23, x20]
    mov   w0, w20
    ldr   x30, [sp, #80]
    ldp   x25, x26, [sp, #64]
    ldp   x23, x24, [sp, #48]
    ldp   x21, x22, [sp, #32]
    ldp   x19, x20, [sp, #16]
    add   sp, sp, #96
    ret
    .size extract_uasm_clean, .-extract_uasm_clean

/* ---------------------------------------------------------------------------
 * bool text_starts_with_patch(const char *raw)     x86 :938
 * rdi -> x0 ; eax -> w0
 * ------------------------------------------------------------------------- */
    .globl text_starts_with_patch
    .type  text_starts_with_patch, @function
text_starts_with_patch:
    sub   sp, sp, #32
    str   x19, [sp, #16]
    str   x30, [sp, #24]
    strb  wzr, [sp]                    /* local bool unclosed */
    mov   x1, sp
    bl    skip_think_and_fence
    mov   x19, x0                      /* park the pointer first: unlike the
                                        * x86 `cmp byte [rsp],0`, loading the
                                        * flag on A64 goes through a register
                                        * and would kill the return value */
    ldrb  w0, [sp]
    cbnz  w0, .Ltsp_false
    WSIP  x19
    mov   x0, x19                      /* the x86 reloads rdi */
    adrp  x1, str_patch_kw
    add   x1, x1, :lo12:str_patch_kw
    mov   x2, #5
    bl    zapp_strncmp
    cbnz  w0, .Ltsp_false
    ldrb  w0, [x19, #5]
    cmp   w0, #0x20
    b.eq  .Ltsp_true
    cmp   w0, #9
    b.eq  .Ltsp_true
.Ltsp_false:
    mov   w0, wzr
    b     .Ltsp_ret
.Ltsp_true:
    mov   w0, #1
.Ltsp_ret:
    ldr   x19, [sp, #16]
    ldr   x30, [sp, #24]
    add   sp, sp, #32
    ret
    .size text_starts_with_patch, .-text_starts_with_patch

/* ---------------------------------------------------------------------------
 * bool parse_patch_header(const char *ls, const char *le,
 *                         int *out_start, int *out_end)   x86 :987
 * rdi,rsi,rdx,rcx -> x0,x1,x2,x3 ; eax -> w0
 * r12->x19 ls, r13->x20 le, r14->x21 out_start, r15->x22 out_end,
 * rbx->x23 q, r8d->w24 s, r9d->w25 e.
 * The magnitude guard is checked BEFORE the multiply, exactly as the x86 does,
 * which is what lets "PATCH  1000001 5" through while "PATCH 9999999 5" fails
 * (established by running the C model, not by reasoning about it).
 * ------------------------------------------------------------------------- */
    .globl parse_patch_header
    .type  parse_patch_header, @function
parse_patch_header:
    sub   sp, sp, #80
    stp   x19, x20, [sp, #16]
    stp   x21, x22, [sp, #32]
    stp   x23, x24, [sp, #48]
    stp   x25, x30, [sp, #64]        /* w24/w25 are the s/e accumulators, so they
                                     * are callee-saved here too: leaving them
                                     * unrestored silently destroyed the caller's
                                     * n_lines/n_blocks in apply_uasm_patches
                                     * (RETRO #296) */
    mov   x19, x0
    mov   x20, x1
    mov   x21, x2
    mov   x22, x3
    sub   x4, x20, x19
    cmp   x4, #6
    b.lt  .Lpph_fail                 /* signed, as the x86 jl */
    mov   x0, x19
    adrp  x1, str_patch_kw
    add   x1, x1, :lo12:str_patch_kw
    mov   x2, #5
    bl    zapp_strncmp
    cbnz  w0, .Lpph_fail
    ldrb  w0, [x19, #5]
    cmp   w0, #0x20
    b.eq  .Lpph_ws1
    cmp   w0, #9
    b.ne  .Lpph_fail
.Lpph_ws1:
    add   x23, x19, #5               /* q = ls + 5 */
.Lpph_w1lp:
    cmp   x23, x20
    b.hs  .Lpph_fail
    ldrb  w0, [x23]
    cmp   w0, #0x20
    b.eq  .Lpph_w1inc
    cmp   w0, #9
    b.ne  .Lpph_ps
.Lpph_w1inc:
    add   x23, x23, #1
    b     .Lpph_w1lp
.Lpph_ps:
    sub   w0, w0, #0x30
    cmp   w0, #9
    b.hi  .Lpph_fail
    mov   w2, #0x86A0
    movk  w2, #0x1, lsl #16          /* the guard constant 100000 */
    mov   w24, wzr                   /* s = 0 */
.Lpph_slp:
    cmp   x23, x20
    b.hs  .Lpph_after_s
    ldrb  w0, [x23]
    sub   w0, w0, #0x30
    cmp   w0, #9
    b.hi  .Lpph_after_s
    cmp   w24, w2
    b.gt  .Lpph_fail
    mov   w1, #10
    mul   w24, w24, w1
    add   w24, w24, w0
    add   x23, x23, #1
    b     .Lpph_slp
.Lpph_after_s:
    cmp   x23, x20
    b.hs  .Lpph_fail
    ldrb  w0, [x23]
    cmp   w0, #0x20
    b.eq  .Lpph_w2lp
    cmp   w0, #9
    b.ne  .Lpph_fail
.Lpph_w2lp:
    cmp   x23, x20
    b.hs  .Lpph_fail
    ldrb  w0, [x23]
    cmp   w0, #0x20
    b.eq  .Lpph_w2inc
    cmp   w0, #9
    b.ne  .Lpph_pe
.Lpph_w2inc:
    add   x23, x23, #1
    b     .Lpph_w2lp
.Lpph_pe:
    sub   w0, w0, #0x30
    cmp   w0, #9
    b.hi  .Lpph_fail
    mov   w2, #0x86A0
    movk  w2, #0x1, lsl #16          /* the guard constant 100000 */
    mov   w25, wzr                   /* e = 0 */
.Lpph_elp:
    cmp   x23, x20
    b.hs  .Lpph_ws3
    ldrb  w0, [x23]
    sub   w0, w0, #0x30
    cmp   w0, #9
    b.hi  .Lpph_ws3
    cmp   w25, w2
    b.gt  .Lpph_fail
    mov   w1, #10
    mul   w25, w25, w1
    add   w25, w25, w0
    add   x23, x23, #1
    b     .Lpph_elp
.Lpph_ws3:                           /* .after_e falls into .ws3_loop */
    cmp   x23, x20
    b.hs  .Lpph_chk
    ldrb  w0, [x23]
    cmp   w0, #0x20
    b.eq  .Lpph_w3inc
    cmp   w0, #9
    b.eq  .Lpph_w3inc
    cmp   w0, #13
    b.ne  .Lpph_fail
.Lpph_w3inc:
    add   x23, x23, #1
    b     .Lpph_ws3
.Lpph_chk:
    cmp   x23, x20
    b.ne  .Lpph_fail
    str   w24, [x21]
    str   w25, [x22]
    mov   w0, #1
    b     .Lpph_ret
.Lpph_fail:
    mov   w0, wzr
.Lpph_ret:
    ldp   x25, x30, [sp, #64]
    ldp   x23, x24, [sp, #48]
    ldp   x21, x22, [sp, #32]
    ldp   x19, x20, [sp, #16]
    add   sp, sp, #80
    ret
    .size parse_patch_header, .-parse_patch_header

/* ---------------------------------------------------------------------------
 * bool emit_bytes(char *dst, size_t cap, size_t *out_ptr, const char *s,
 *                 size_t len, int add_nl)                     x86 :1128
 * rdi,rsi,rdx,rcx,r8,r9d -> x0,x1,x2,x3,x4,w5 ; eax -> w0
 * rbx->x20 out_ptr, r12->x19 dst, r13d->w22 add_nl, r14->x21 len,
 * and the cap moves to x23 because it must survive the memcpy call.
 * ------------------------------------------------------------------------- */
    .globl emit_bytes
    .type  emit_bytes, @function
emit_bytes:
    stp   x19, x20, [sp, #-48]!
    stp   x21, x22, [sp, #16]
    stp   x23, x30, [sp, #32]
    mov   x19, x0
    mov   x23, x1
    mov   x20, x2
    mov   x21, x4
    mov   w22, w5
    mov   x6, x21                    /* need = len */
    cbz   w22, .Leb_need
    add   x6, x6, #1                 /* + the newline */
.Leb_need:
    add   x6, x6, #1                 /* + the NUL the caller will append */
    ldr   x7, [x20]                  /* cur = *out_ptr */
    add   x6, x6, x7
    cmp   x6, x23
    b.hi  .Leb_fail                  /* unsigned, as the x86 ja */
    cbz   x21, .Leb_nl
    add   x0, x19, x7
    mov   x1, x3
    mov   x2, x21
    bl    zapp_memcpy
    ldr   x7, [x20]
    add   x7, x7, x21
    str   x7, [x20]
.Leb_nl:
    cbz   w22, .Leb_ok
    ldr   x7, [x20]
    mov   w8, #10
    strb  w8, [x19, x7]
    add   x7, x7, #1
    str   x7, [x20]
.Leb_ok:
    mov   w0, #1
    b     .Leb_ret
.Leb_fail:
    mov   w0, wzr
.Leb_ret:
    ldp   x23, x30, [sp, #32]
    ldp   x21, x22, [sp, #16]
    ldp   x19, x20, [sp], #48
    ret
    .size emit_bytes, .-emit_bytes

/* strip leading blanks (the x86 .blk_trim_l / .body_trim_l loops: ' ', '\t',
 * '\r' — note that '\n' is NOT stripped here, unlike the WSIP scanner) */
    .macro TRL rls, rle
8:  cmp   \rls, \rle
    b.hs  7f
    ldrb  w9, [\rls]
    cmp   w9, #0x20
    b.eq  6f
    cmp   w9, #9
    b.eq  6f
    cmp   w9, #13
    b.ne  7f
6:  add   \rls, \rls, #1
    b     8b
7:
    .endm

/* strip trailing blanks (the x86 .blk_trim_r / .body_trim_r loops) */
    .macro TRR rls, rle
8:  cmp   \rle, \rls
    b.ls  7f
    ldrb  w9, [\rle, #-1]
    cmp   w9, #0x20
    b.eq  6f
    cmp   w9, #9
    b.eq  6f
    cmp   w9, #13
    b.ne  7f
6:  sub   \rle, \rle, #1
    b     8b
7:
    .endm

/* ---------------------------------------------------------------------------
 * int apply_uasm_patches(const char *src, const char *patch_text,
 *                        char *dst, size_t dst_cap)          x86 :1185
 * x0,x1,x2,x3 -> w0 (length or -1).
 *
 * The x86 keeps three tables in an 8336-byte frame.  A64 cannot address that
 * frame the same way: LDP/STP carry only a +-512 byte immediate, so the callee
 * saves sit at the bottom of an 8704-byte frame and each table is reached
 * through a base register derived from sp:
 *   sp+256   u32 src_offs[1024]    sp+4352  u16 src_lens[1024]
 *   sp+6400  ZappPatchBlock blocks[64] (32B each: start dd, end dd, bs dq,
 *                                     be dq, order dd — identical to PB_*)
 *   x22 = sp+8448 scratch:  out +0, s +8, e +12, ds +16, de +20,
 *                          cls +24, cle +32, unclosed +40,
 *                          body_start +48, line_start +56, body_end +64
 * (blocks = x22-2048, src_offs = x22-8192, which is what .Lap_emit_line uses)
 * x19 src, x20 dst, x21 dst_cap, x22 &scratch, x23 p/bp cursor,
 * x24 n_lines, x25 n_blocks, x26 cur, x27 i, x28 &blocks[i].
 * 8384 is not encodable in an A64 add/sub immediate (not imm12 and not
 * imm12<<12), so the frame is sized through a register.
 * ------------------------------------------------------------------------- */
    .set APOUT,  0
    .set AP_S,   8
    .set AP_E,   12
    .set AP_DS,  16
    .set AP_DE,  20
    .set AP_CLS, 24
    .set AP_CLE, 32
    .set AP_UNC, 40
    .set AP_BS,  48
    .set AP_LS,  56
    .set AP_BE,  64
    .globl apply_uasm_patches
    .type  apply_uasm_patches, @function
apply_uasm_patches:
    mov   x8, #8704
    sub   sp, sp, x8
    stp   x19, x20, [sp]              /* LDP/STP imm7 spans only +-512 bytes, so
                                       * the saves sit at the bottom of the frame
                                       * and every table is reached through a
                                       * computed base register */
    stp   x21, x22, [sp, #16]
    stp   x23, x24, [sp, #32]
    stp   x25, x26, [sp, #48]
    stp   x27, x28, [sp, #64]
    str   x30, [sp, #80]
    mov   x19, x0                    /* src */
    mov   x20, x2                    /* dst */
    mov   x21, x3                    /* dst_cap */
    mov   x8, #8448
    add   x22, sp, x8                /* the scratch base */
    cbz   x0, .Lap_fail
    cbz   x1, .Lap_fail
    cbz   x2, .Lap_fail
    cbz   x3, .Lap_fail
    strb  wzr, [x20]                 /* dst[0] = 0 */

    /* 1. index the 1-based lines of src */
    mov   x4, x19
    mov   w24, wzr
.Lap_src:
    ldrb  w9, [x4]
    cbz   w9, .Lap_src_done
    mov   w10, #1024
    cmp   w24, w10
    b.ge  .Lap_fail
    mov   x6, x4                     /* ls */
.Lap_seol:
    ldrb  w9, [x4]
    cbz   w9, .Lap_sgot
    cmp   w9, #10
    b.eq  .Lap_sgot
    add   x4, x4, #1
    b     .Lap_seol
.Lap_sgot:
    sub   x7, x4, x6                 /* llen */
    cbz   x7, .Lap_slen_ok
    sub   x8, x7, #1
    ldrb  w9, [x6, x8]
    cmp   w9, #13
    b.ne  .Lap_slen_ok
    sub   x7, x7, #1
.Lap_slen_ok:
    mov   w10, #0xFFFF
    cmp   x7, x10
    b.hi  .Lap_fail
    sub   x8, x6, x19                /* offset within src */
    add   x11, sp, #256                /* src_offs */
    str   w8, [x11, x24, lsl #2]
    add   x11, x11, #4096              /* src_lens */
    strh  w7, [x11, x24, lsl #1]
    add   w24, w24, #1
    ldrb  w9, [x4]
    cmp   w9, #10
    b.ne  .Lap_src
    add   x4, x4, #1
    b     .Lap_src
.Lap_src_done:

    /* 2. optional think block + opening fence; an unclosed one is fatal */
    strb  wzr, [x22, #AP_UNC]
    mov   x0, x1                     /* patch_text (x1 survives phase 1: no calls) */
    add   x1, x22, #AP_UNC
    bl    skip_think_and_fence
    ldrb  w9, [x22, #AP_UNC]
    cbnz  w9, .Lap_fail
    mov   x23, x0

    /* 3. PATCH <start> <end> ... END blocks */
    mov   w25, wzr
.Lap_blk:
    ldrb  w9, [x23]
    cbz   w9, .Lap_blk_done
    mov   x5, x23                    /* ls */
.Lap_keol:
    ldrb  w9, [x23]
    cbz   w9, .Lap_kgot
    cmp   w9, #10
    b.eq  .Lap_kgot
    add   x23, x23, #1
    b     .Lap_keol
.Lap_kgot:
    mov   x6, x23                    /* le */
    ldrb  w9, [x23]
    cmp   w9, #10
    b.ne  .Lap_ktrim
    add   x23, x23, #1
.Lap_ktrim:
    TRL   x5, x6
    cmp   x5, x6
    b.hs  .Lap_blk
    TRR   x5, x6
    cmp   x6, x5
    b.ls  .Lap_blk
    sub   x9, x6, x5                 /* a closing fence ends the block list */
    cmp   x9, #3
    b.lt  .Lap_khdr
    ldrb  w10, [x5]
    cmp   w10, #0x60
    b.ne  .Lap_khdr
    ldrb  w10, [x5, #1]
    cmp   w10, #0x60
    b.ne  .Lap_khdr
    ldrb  w10, [x5, #2]
    cmp   w10, #0x60
    b.eq  .Lap_blk_done
.Lap_khdr:
    mov   x0, x5
    mov   x1, x6
    add   x2, x22, #AP_S
    add   x3, x22, #AP_E
    bl    parse_patch_header
    cbz   w0, .Lap_fail
    ldr   w7, [x22, #AP_S]
    ldr   w8, [x22, #AP_E]
    cbnz  w8, .Lap_krange
    cmp   w7, #1                     /* insert: 1 <= s <= n_lines+1 */
    b.lt  .Lap_fail
    add   w9, w24, #1
    cmp   w7, w9
    b.gt  .Lap_fail
    b     .Lap_kbody
.Lap_krange:                         /* replace: 1 <= s <= e <= n_lines */
    cmp   w7, #1
    b.lt  .Lap_fail
    cmp   w8, w7
    b.lt  .Lap_fail
    cmp   w8, w24
    b.gt  .Lap_fail
.Lap_kbody:
    str   x23, [x22, #AP_BS]         /* body_start */
    str   xzr, [x22, #AP_BE]         /* body_end = NULL */
.Lap_blp:
    ldrb  w9, [x23]
    cbz   w9, .Lap_bdone
    str   x23, [x22, #AP_LS]         /* line_start */
    mov   x5, x23
.Lap_bdeol:
    ldrb  w9, [x23]
    cbz   w9, .Lap_bdgot
    cmp   w9, #10
    b.eq  .Lap_bdgot
    add   x23, x23, #1
    b     .Lap_bdeol
.Lap_bdgot:
    mov   x6, x23
    ldrb  w9, [x23]
    cmp   w9, #10
    b.ne  .Lap_bdtrim
    add   x23, x23, #1
.Lap_bdtrim:
    TRL   x5, x6
    TRR   x5, x6
    sub   x9, x6, x5
    cmp   x9, #3
    b.ne  .Lap_bdfence
    mov   x0, x5                     /* the bare "END" line terminates the body */
    adrp  x1, str_end_kw
    add   x1, x1, :lo12:str_end_kw
    mov   x2, #3
    bl    zapp_strncmp
    cbnz  w0, .Lap_bdfence
    ldr   x9, [x22, #AP_LS]
    str   x9, [x22, #AP_BE]
    b     .Lap_bdone
.Lap_bdfence:
    sub   x9, x6, x5
    cmp   x9, #3
    b.lt  .Lap_bdnest
    ldrb  w10, [x5]
    cmp   w10, #0x60
    b.ne  .Lap_bdnest
    ldrb  w10, [x5, #1]
    cmp   w10, #0x60
    b.ne  .Lap_bdnest
    ldrb  w10, [x5, #2]
    cmp   w10, #0x60
    b.eq  .Lap_fail                  /* a fence inside a body is fatal */
.Lap_bdnest:
    mov   x0, x5
    mov   x1, x6
    add   x2, x22, #AP_DS
    add   x3, x22, #AP_DE
    bl    parse_patch_header
    cbnz  w0, .Lap_fail              /* a nested header inside a body is fatal */
    b     .Lap_blp
.Lap_bdone:
    ldr   x9, [x22, #AP_BE]
    cbz   x9, .Lap_fail
    mov   w10, #64                   /* ZAPP_PATCH_MAX_BLOCKS */
    cmp   w25, w10
    b.ge  .Lap_fail
    lsl   x10, x25, #5
    sub   x12, x22, #2048            /* blocks base */
    add   x12, x12, x10
    ldr   w9, [x22, #AP_S]
    str   w9, [x12]
    ldr   w9, [x22, #AP_E]
    str   w9, [x12, #4]
    ldr   x13, [x22, #AP_BS]
    str   x13, [x12, #8]
    ldr   x13, [x22, #AP_BE]
    str   x13, [x12, #16]
    str   w25, [x12, #24]
    add   w25, w25, #1
    b     .Lap_blk
.Lap_blk_done:
    cbz   w25, .Lap_fail

    /* 4. insertion sort by (start, end, order); the cmp chain mirrors the x86
     *    exactly — blocks[j] < key stops the scan WITHOUT rewinding j (a first
     *    transcription that sent j to -1 inverted two independent blocks and
     *    the overlap pass then rejected them). */
    mov   w27, #1
.Lap_sort_o:
    cmp   w27, w25
    b.ge  .Lap_sort_done
    lsl   x9, x27, #5
    sub   x6, x22, #2048
    add   x6, x6, x9                 /* &blocks[i] */
    ldr   w12, [x6]                  /* key: start */
    ldr   w13, [x6, #4]              /*        end */
    ldr   x14, [x6, #8]              /*        bs  */
    ldr   x15, [x6, #16]             /*        be  */
    ldr   w16, [x6, #24]             /*        order */
    sub   w5, w27, #1                /* j */
    sub   x6, x6, #32                /* &blocks[j] */
.Lap_sort_i:
    cmp   w5, #0
    b.lt  .Lap_sort_ins
    ldr   w9, [x6]
    cmp   w9, w12
    b.gt  .Lap_sort_sh
    b.lt  .Lap_sort_ins
    ldr   w9, [x6, #4]
    cmp   w9, w13
    b.gt  .Lap_sort_sh
    b.lt  .Lap_sort_ins
    ldr   w9, [x6, #24]
    cmp   w9, w16
    b.le  .Lap_sort_ins
.Lap_sort_sh:
    ldr   x17, [x6]
    str   x17, [x6, #32]
    ldr   x17, [x6, #8]
    str   x17, [x6, #40]
    ldr   x17, [x6, #16]
    str   x17, [x6, #48]
    ldr   x17, [x6, #24]
    str   x17, [x6, #56]
    sub   x6, x6, #32
    sub   w5, w5, #1
    b     .Lap_sort_i
.Lap_sort_ins:
    str   w12, [x6, #32]
    str   w13, [x6, #36]
    str   x14, [x6, #40]
    str   x15, [x6, #48]
    str   w16, [x6, #56]
    add   w27, w27, #1
    b     .Lap_sort_o
.Lap_sort_done:

    /* 5. reject overlapping replace ranges */
    mov   w27, wzr
.Lap_ovl:
    add   w9, w27, #1
    cmp   w9, w25
    b.ge  .Lap_ovl_done
    lsl   x9, x27, #5
    sub   x6, x22, #2048
    add   x6, x6, x9
    ldr   w10, [x6, #4]
    cmp   w10, #0
    b.le  .Lap_ovl_next
    ldr   w11, [x6, #32]
    cmp   w11, w10
    b.le  .Lap_fail
.Lap_ovl_next:
    add   w27, w27, #1
    b     .Lap_ovl
.Lap_ovl_done:

    /* 6. emit: pre-lines, body, advance, then the tail */
    str   xzr, [x22, #APOUT]
    mov   w26, #1
    mov   w27, wzr
.Lap_eblk:
    cmp   w27, w25
    b.ge  .Lap_etail
    lsl   x9, x27, #5
    sub   x28, x22, #2048
    add   x28, x28, x9               /* b = &blocks[i] */
.Lap_epre:
    ldr   w9, [x28]
    cmp   w26, w9
    b.ge  .Lap_ebody
    bl    .Lap_emit_line
    cbz   w0, .Lap_fail_clear
    add   w26, w26, #1
    b     .Lap_epre
.Lap_ebody:
    ldr   x23, [x28, #8]
.Lap_eblp:
    ldr   x9, [x28, #16]
    cmp   x23, x9
    b.hs  .Lap_ebdone
    mov   x5, x23                    /* bls */
.Lap_ebeol:
    ldr   x9, [x28, #16]
    cmp   x23, x9
    b.hs  .Lap_ebgot
    ldrb  w9, [x23]
    cmp   w9, #10
    b.eq  .Lap_ebgot
    add   x23, x23, #1
    b     .Lap_ebeol
.Lap_ebgot:
    mov   x6, x23                    /* ble */
    ldr   x9, [x28, #16]
    cmp   x23, x9
    b.hs  .Lap_ebclean
    ldrb  w9, [x23]
    cmp   w9, #10
    b.ne  .Lap_ebclean
    add   x23, x23, #1
.Lap_ebclean:
    mov   x0, x5
    mov   x1, x6
    add   x2, x22, #AP_CLS
    add   x3, x22, #AP_CLE
    bl    clean_uasm_line
    cbz   w0, .Lap_eblp
    ldr   x3, [x22, #AP_CLS]
    ldr   x4, [x22, #AP_CLE]
    sub   x4, x4, x3
    mov   x0, x20
    mov   x1, x21
    mov   x2, x22
    mov   w5, #1
    bl    emit_bytes
    cbz   w0, .Lap_fail_clear
    b     .Lap_eblp
.Lap_ebdone:
    ldr   w9, [x28, #4]
    cmp   w9, #0
    b.le  .Lap_ebnext
    add   w26, w9, #1
.Lap_ebnext:
    add   w27, w27, #1
    b     .Lap_eblk
.Lap_etail:
    cmp   w26, w24
    b.gt  .Lap_finish
    bl    .Lap_emit_line
    cbz   w0, .Lap_fail_clear
    add   w26, w26, #1
    b     .Lap_etail
.Lap_finish:
    ldr   x9, [x22, #APOUT]
    strb  wzr, [x20, x9]
    mov   w0, w9
    b     .Lap_ret
.Lap_fail_clear:
    strb  wzr, [x20]
.Lap_fail:
    mov   w0, #-1
.Lap_ret:
    ldp   x27, x28, [sp, #64]
    ldp   x25, x26, [sp, #48]
    ldp   x23, x24, [sp, #32]
    ldp   x21, x22, [sp, #16]
    ldp   x19, x20, [sp]
    ldr   x30, [sp, #80]
    mov   x8, #8704
    add   sp, sp, x8
    ret

/* .Lap_emit_line: append src line (cur) plus a newline.  cur in w26, x19 src,
 * x20 dst, x21 cap, x22 = the caller's sp + 8192 (so the tables live at
 * x22-8192 and x22-4096); returns w0 from emit_bytes.  Reached with bl from
 * inside apply_uasm_patches only. */
.Lap_emit_line:
    sub   x10, x26, #1                   /* cur - 1 */
    sub   x11, x22, #8192                /* the caller's frame base */
    ldr   w12, [x11, x10, lsl #2]        /* src_offs[cur-1] */
    add   x13, x11, #4096                /* src_lens base */
    ldrh  w4, [x13, x10, lsl #1]         /* len = src_lens[cur-1] */
    mov   x3, x19
    add   x3, x3, x12                    /* s = src + offset */
    mov   x0, x20
    mov   x1, x21
    mov   x2, x22
    mov   w5, #1                         /* always newline-terminated */
    b     emit_bytes                     /* tail branch keeps the caller's frame */

    .size apply_uasm_patches, .-apply_uasm_patches

/* ---------------------------------------------------------------------------
 * SECTION 3 (batch B5a): the split-screen UI chrome.
 *
 * static void ui_draw_text(int x, int y, const char *s, uint32_t fg,
 *                          uint32_t bg, int max_chars)               x86 :1733
 * x0,x1,x2,x3,w4,w5.  A plain 8-pixel cell walk with a character budget; the
 * x86 role map edi/esi/rdx/ecx/r8d/r9d -> w0/w1/x2/w3/w4/w5 is positional, and
 * fb_draw_char_8x16 already takes (x, y, ch, fg, bg) in w0..w4.
 * ------------------------------------------------------------------------- */
    .globl ui_draw_text
    .type  ui_draw_text, @function
ui_draw_text:
    stp   x19, x20, [sp, #-64]!
    stp   x21, x22, [sp, #16]
    stp   x23, x24, [sp, #32]
    str   x30, [sp, #48]
    mov   w19, w0                    /* x */
    mov   w20, w1                    /* y */
    mov   x21, x2                    /* s */
    mov   w22, w3                    /* fg */
    mov   w23, w4                    /* bg */
    mov   w24, w5                    /* max_chars */
.Ludt_loop:
    cbz   w24, .Ludt_done            /* test ebx,ebx; jz .done */
    ldrb  w2, [x21]
    cbz   w2, .Ludt_done             /* test dl,dl; jz .done */
    mov   w0, w19
    mov   w1, w20
    mov   w3, w22
    mov   w4, w23
    bl    fb_draw_char_8x16
    add   w19, w19, #8               /* add r12d, 8 */
    add   x21, x21, #1               /* inc r14 */
    sub   w24, w24, #1               /* dec ebx */
    b     .Ludt_loop
.Ludt_done:
    ldr   x30, [sp, #48]
    ldp   x23, x24, [sp, #32]
    ldp   x21, x22, [sp, #16]
    ldp   x19, x20, [sp], #64
    ret
    .size ui_draw_text, .-ui_draw_text

/* ============================================================================
 * batch B5b: the remaining SECTION 3 chrome.
 *
 * The x86 passes colours as 32-bit immediates no MOVZ can encode, so each is
 * materialised with "ldr wN, =0x00RRGGBB" (gas emits a literal pool entry).  That
 * keeps the constant visible at the call site, which matters when a pixel
 * assertion fails and the reader needs to know which rect painted what.
 * ==========================================================================*/

/* static void ui_set_viewport_state(const char *badge, uint32_t border_color,
 *                                   uint32_t badge_bg, uint32_t badge_fg)
 *                                                                 x86 :1779 */
    .globl ui_set_viewport_state
    .type  ui_set_viewport_state, @function
ui_set_viewport_state:
    adrp  x8, g_split_mode
    ldr   w8, [x8, :lo12:g_split_mode]
    cbz   w8, .Lusv_ret                  /* the x86 checks before any push */
    stp   x19, x20, [sp, #-48]!
    stp   x21, x22, [sp, #16]
    str   x30, [sp, #32]
    mov   x19, x0                        /* badge */
    mov   w20, w1                        /* border_color */
    mov   w21, w2                        /* badge_bg */
    mov   w22, w3                        /* badge_fg */

    mov   w0, #372                       /* the right viewport header bar */
    mov   w1, #36
    mov   w2, #644
    mov   w3, #22
    ldr   w4, =0x00132033
    bl    fb_fill_rect

    mov   w0, #380
    mov   w1, #39
    adrp  x2, str_ui_sandbox_hdr
    add   x2, x2, :lo12:str_ui_sandbox_hdr
    ldr   w3, =0x008BB8E8
    ldr   w4, =0x00132033
    mov   w5, #38
    bl    ui_draw_text

    mov   w0, #760                       /* the status badge plate */
    mov   w1, #38
    mov   w2, #252
    mov   w3, #18
    mov   w4, w21
    bl    fb_fill_rect

    mov   w0, #768
    mov   w1, #39
    mov   x2, x19
    mov   w3, w22
    mov   w4, w21
    mov   w5, #30
    bl    ui_draw_text

    mov   w0, #(VIEW_X - 2)              /* the 2px border, four rects */
    mov   w1, #(VIEW_Y - 2)
    mov   w2, #(VIEW_W + 4)
    mov   w3, #2
    mov   w4, w20
    bl    fb_fill_rect

    mov   w0, #(VIEW_X - 2)
    mov   w1, #(VIEW_Y + VIEW_H)
    mov   w2, #(VIEW_W + 4)
    mov   w3, #2
    mov   w4, w20
    bl    fb_fill_rect

    mov   w0, #(VIEW_X - 2)
    mov   w1, #VIEW_Y
    mov   w2, #2
    mov   w3, #VIEW_H
    mov   w4, w20
    bl    fb_fill_rect

    mov   w0, #(VIEW_X + VIEW_W)
    mov   w1, #VIEW_Y
    mov   w2, #2
    mov   w3, #VIEW_H
    mov   w4, w20
    bl    fb_fill_rect

    ldr   x30, [sp, #32]
    ldp   x21, x22, [sp, #16]
    ldp   x19, x20, [sp], #48
.Lusv_ret:
    ret
    .size ui_set_viewport_state, .-ui_set_viewport_state

/* static void ui_draw_controls_card(const char *telemetry_line)   x86 :1866
 * Frame: +0..95 = the info buffer for the default line, +96.. = callee saves.
 * The x86 passes the total cpu count as a 7th (stack) argument; A64 has eight
 * argument registers so it goes in x6 and no stack slot is needed -- the four
 * varargs land in x3..x6, inside the window zapp_snprintf seeds at offset 24.
 * The total-online count comes from zapp_smp's g_ctrl_num_cpus, the arm64
 * counterpart of the x86 zapp_ai-local g_smp_cpus (src :167). */
    .globl ui_draw_controls_card
    .type  ui_draw_controls_card, @function
ui_draw_controls_card:
    adrp  x8, g_split_mode
    ldr   w8, [x8, :lo12:g_split_mode]
    cbz   w8, .Lucc_ret
    sub   sp, sp, #176
    stp   x19, x20, [sp, #96]
    stp   x21, x22, [sp, #112]
    stp   x23, x24, [sp, #128]
    stp   x25, x30, [sp, #144]
    mov   x19, x0                        /* telemetry_line */

    mov   w0, #372                       /* the card plate */
    mov   w1, #566
    mov   w2, #644
    mov   w3, #188
    ldr   w4, =0x000F1826
    bl    fb_fill_rect

    mov   w0, #372                       /* and its 1px border, four rects */
    mov   w1, #566
    mov   w2, #644
    mov   w3, #1
    ldr   w4, =0x00243A56
    bl    fb_fill_rect

    mov   w0, #372
    mov   w1, #(566 + 187)
    mov   w2, #644
    mov   w3, #1
    ldr   w4, =0x00243A56
    bl    fb_fill_rect

    mov   w0, #372
    mov   w1, #566
    mov   w2, #1
    mov   w3, #188
    ldr   w4, =0x00243A56
    bl    fb_fill_rect

    mov   w0, #(372 + 643)
    mov   w1, #566
    mov   w2, #1
    mov   w3, #188
    ldr   w4, =0x00243A56
    bl    fb_fill_rect

    mov   w0, #384                       /* the six caption lines, as spelled out
                                          * on x86: distinct y and fg each */
    mov   w1, #574
    adrp  x2, str_ui_ctrl_0
    add   x2, x2, :lo12:str_ui_ctrl_0
    ldr   w3, =0x0055FFAA
    ldr   w4, =0x000F1826
    mov   w5, #77
    bl    ui_draw_text

    mov   w0, #384
    mov   w1, #596
    adrp  x2, str_ui_ctrl_1
    add   x2, x2, :lo12:str_ui_ctrl_1
    ldr   w3, =0x00FFD166
    ldr   w4, =0x000F1826
    mov   w5, #77
    bl    ui_draw_text

    mov   w0, #384
    mov   w1, #614
    adrp  x2, str_ui_ctrl_2
    add   x2, x2, :lo12:str_ui_ctrl_2
    ldr   w3, =0x00E8EEF8
    ldr   w4, =0x000F1826
    mov   w5, #77
    bl    ui_draw_text

    mov   w0, #384
    mov   w1, #632
    adrp  x2, str_ui_ctrl_3
    add   x2, x2, :lo12:str_ui_ctrl_3
    ldr   w3, =0x00E8EEF8
    ldr   w4, =0x000F1826
    mov   w5, #77
    bl    ui_draw_text

    mov   w0, #384
    mov   w1, #650
    adrp  x2, str_ui_ctrl_4
    add   x2, x2, :lo12:str_ui_ctrl_4
    ldr   w3, =0x00A8DADC
    ldr   w4, =0x000F1826
    mov   w5, #77
    bl    ui_draw_text

    mov   w0, #384
    mov   w1, #668
    adrp  x2, str_ui_ctrl_5
    add   x2, x2, :lo12:str_ui_ctrl_5
    ldr   w3, =0x00A8DADC
    ldr   w4, =0x000F1826
    mov   w5, #77
    bl    ui_draw_text

    mov   w0, #382                       /* the divider */
    mov   w1, #692
    mov   w2, #624
    mov   w3, #1
    ldr   w4, =0x00243A56
    bl    fb_fill_rect

    cbz   x19, .Lucc_default             /* telemetry NULL or "" -> build one */
    ldrb  w8, [x19]
    cbz   w8, .Lucc_default
    mov   x2, x19
    b     .Lucc_draw

.Lucc_default:
    adrp  x0, g_llm
    add   x0, x0, :lo12:g_llm
    bl    zapp_llm_quant_name
    mov   x23, x0                        /* quant_name */
    bl    zapp_smp_active_cpus
    mov   w24, w0                        /* active_cpus */
    adrp  x8, g_ctrl_num_cpus
    ldr   w25, [x8, :lo12:g_ctrl_num_cpus]
    mov   x0, sp                         /* info[96] */
    mov   w1, #96
    adrp  x2, str_ui_ctrl_info
    add   x2, x2, :lo12:str_ui_ctrl_info
    mov   x3, x23
    adrp  x4, g_model_size
    ldr   x4, [x4, :lo12:g_model_size]
    lsr   x4, x4, #20                    /* MiB, as on x86: shr r8, 20 */
    mov   w5, w24
    mov   w6, w25
    bl    zapp_snprintf
    mov   x2, sp

.Lucc_draw:
    mov   w0, #384
    mov   w1, #702
    ldr   w3, =0x0066CCFF
    ldr   w4, =0x000F1826
    mov   w5, #77
    bl    ui_draw_text

    mov   w0, #384
    mov   w1, #724
    adrp  x2, str_ui_ctrl_tip
    add   x2, x2, :lo12:str_ui_ctrl_tip
    ldr   w3, =0x008899AA
    ldr   w4, =0x000F1826
    mov   w5, #77
    bl    ui_draw_text

    ldp   x25, x30, [sp, #144]
    ldp   x23, x24, [sp, #128]
    ldp   x21, x22, [sp, #112]
    ldp   x19, x20, [sp, #96]
    add   sp, sp, #176
.Lucc_ret:
    ret
    .size ui_draw_controls_card, .-ui_draw_controls_card

/* static void ui_init_split_screen(void)                            x86 :2022 */
    .globl ui_init_split_screen
    .type  ui_init_split_screen, @function
ui_init_split_screen:
    /* It calls, so it must keep x30: the x86 original needed no push because
     * `call` puts the return address on the stack while `bl` overwrites x30 --
     * without this the final ret jumped at itself (RETRO #281, third bite). */
    stp   x29, x30, [sp, #-16]!
    adrp  x8, g_split_mode
    mov   w9, #1
    str   w9, [x8, :lo12:g_split_mode]   /* the x86 sets the flag first: every
                                          * callee below is gated on it */
    ldr   w0, =0x000A0F18
    bl    fb_clear_app

    mov   w0, #362                       /* the vertical divider */
    mov   w1, #32
    mov   w2, #2
    mov   w3, #736
    ldr   w4, =0x00243A56
    bl    fb_fill_rect

    mov   w0, #6                         /* the left panel header */
    mov   w1, #36
    mov   w2, #352
    mov   w3, #22
    ldr   w4, =0x00132033
    bl    fb_fill_rect

    mov   w0, #14
    mov   w1, #39
    adrp  x2, str_ui_left_hdr
    add   x2, x2, :lo12:str_ui_left_hdr
    ldr   w3, =0x0066CCFF
    ldr   w4, =0x00132033
    mov   w5, #42
    bl    ui_draw_text

    bl    fb_console_clear

    mov   w0, #VIEW_X                    /* the viewport placeholder */
    mov   w1, #VIEW_Y
    mov   w2, #VIEW_W
    mov   w3, #VIEW_H
    ldr   w4, =0x00070B12
    bl    fb_fill_rect

    adrp  x0, str_ui_ready_badge
    add   x0, x0, :lo12:str_ui_ready_badge
    ldr   w1, =0x002A486B
    ldr   w2, =0x001B2B44
    ldr   w3, =0x00AADDFF
    bl    ui_set_viewport_state

    mov   w0, #(VIEW_X + 136)
    mov   w1, #(VIEW_Y + 210)
    adrp  x2, str_ui_splash_1
    add   x2, x2, :lo12:str_ui_splash_1
    ldr   w3, =0x0055FFAA
    ldr   w4, =0x00070B12
    mov   w5, #46
    bl    ui_draw_text

    mov   w0, #(VIEW_X + 116)
    mov   w1, #(VIEW_Y + 238)
    adrp  x2, str_ui_splash_2
    add   x2, x2, :lo12:str_ui_splash_2
    ldr   w3, =0x0088AACC
    ldr   w4, =0x00070B12
    mov   w5, #50
    bl    ui_draw_text

    mov   x0, xzr
    bl    ui_draw_controls_card
    ldp   x29, x30, [sp], #16
    ret
    .size ui_init_split_screen, .-ui_init_split_screen

/* The state block the pipeline will own, as on x86 (src :171-177): the LLM
 * state plus the model byte count the controls card prints in MiB. */
    .section .rodata
    .balign 8
/* nvdimm_probes (x86 src:1676): five candidate physical addresses for the model,
 * tried in order when there is no multiboot handoff.  dep_census cannot see this
 * one -- it is reached by lea, not by call, which is the fourth instance of
 * fact #458 in this port. */
    .globl nvdimm_probes
nvdimm_probes:
    .quad 0x100000000, 0x140000000, 0x180000000, 0x1C0000000, 0x200000000
    /* m139: ARM64 candidate -- no nvdimm/multiboot handoff on -M virt, and the
     * five x86 probes (4..8 GiB) sit above RAM.  qemu -device loader places the
     * .asmbin here (within the -m 2G DRAM [0x40000000,0xC0000000)). */
    .quad 0x80000000

    .section .bss
    .balign 8
    .globl g_model_phys
    .globl g_arena_phys
    .globl g_ai_ready
    .globl g_patch_mode
    .globl g_llm
    .globl g_model_size
    .globl g_smp_cpus
    .globl g_prompt_buf
    .globl g_gen_raw_buf
    .globl g_uasm_buf
    .globl g_patched_buf
    .globl g_hud_line
/* x86 src:172-183, same order.  g_model_phys / g_arena_phys are what zapp_ai_init
 * records for the model and the arena it picked; g_patch_mode is the byte
 * run_ai_pipeline tests to choose between patching and rewriting; g_smp_cpus is
 * the pool size zapp_smp_init returned.  The buffers are the pipeline's staging
 * area.  Sizes come from consts.inc, not typed here -- extract_rodata.py now emits
 * every constant the sources define minus the names this tree already claims, so
 * PROMPT_BUF_SIZE / UASM_BUF_SIZE / HUD_LINE_SIZE arrive on their own instead of
 * being hand-typed as 49152 / 32768 / 256. */
g_model_phys:
    .space 8
g_arena_phys:
    .space 8
g_ai_ready:
    .space 1
g_patch_mode:
    .space 1
    .balign 16
g_llm:
    .space ZLLM_SIZE                      /* ZappLlmState */
g_model_size:
    .space 8
g_smp_cpus:
    .space 4
g_prompt_buf:
    .space PROMPT_BUF_SIZE
g_gen_raw_buf:
    .space GEN_RAW_BUF_SIZE
g_uasm_buf:
    .space UASM_BUF_SIZE
g_patched_buf:
    .space PATCHED_BUF_SIZE
g_hud_line:
    .space HUD_LINE_SIZE
    .text

/* ============================================================================
 * batch B6: the prompt builders and the forensics helpers (SECTION 3 tail).
 * ==========================================================================*/

/* static void build_generate_prompt(const char *task, char *dst, size_t cap)
 *                                                                 x86 :2686
 * x0=task, x1=dst, x2=cap.  The x86 reshuffles into (dst, cap, fmt, sys, task)
 * and tail-jumps into zapp_snprintf; the same tail jump is used here, so the
 * 32-byte frame of the snprintf chain is not nested twice. */
    .globl build_generate_prompt
    .type  build_generate_prompt, @function
build_generate_prompt:
    mov   x4, x0                        /* task, the 5th argument (x86: r8) */
    mov   x0, x1                        /* dst */
    mov   x1, x2                        /* cap */
    adrp  x2, str_gen_prompt_fmt
    add   x2, x2, :lo12:str_gen_prompt_fmt
    adrp  x3, SYSTEM_PROMPT_SHORT
    add   x3, x3, :lo12:SYSTEM_PROMPT_SHORT
    b     zapp_snprintf
    .size build_generate_prompt, .-build_generate_prompt

/* static const char *exc_name(uint64_t vec)                             x86 :2830
 * The vector numbers are the x86 exception names the sandbox forensics report
 * with; arm64 faults are mapped onto them where the sandbox builds the record. */
    .globl exc_name
    .type  exc_name, @function
exc_name:
    cbz   x0, .Len_de
    cmp   x0, #6
    b.eq  .Len_ud
    cmp   x0, #13
    b.eq  .Len_gp
    cmp   x0, #14
    b.eq  .Len_pf
    adrp  x0, str_exc_other
    add   x0, x0, :lo12:str_exc_other
    ret
.Len_de:
    adrp  x0, str_exc_de
    add   x0, x0, :lo12:str_exc_de
    ret
.Len_ud:
    adrp  x0, str_exc_ud
    add   x0, x0, :lo12:str_exc_ud
    ret
.Len_gp:
    adrp  x0, str_exc_gp
    add   x0, x0, :lo12:str_exc_gp
    ret
.Len_pf:
    adrp  x0, str_exc_pf
    add   x0, x0, :lo12:str_exc_pf
    ret
    .size exc_name, .-exc_name

/* static void compute_fb160_stats(uint32_t *out_nonbg, uint32_t *out_colors)
 *                                                                 x86 :2858
 * x0, x1.  Counts pixels whose low 24 bits are non-zero and the number of
 * distinct such colours, capped at 64 by the size of the scratch table.  The
 * x86 keeps the table in a 256-byte rsp region; the same is done here, with the
 * callee saves placed above it. */
    .globl compute_fb160_stats
    .type  compute_fb160_stats, @function
compute_fb160_stats:
    sub   sp, sp, #336
    stp   x19, x20, [sp, #256]
    stp   x21, x22, [sp, #272]
    stp   x23, x24, [sp, #288]
    stp   x25, x30, [sp, #304]
    mov   x19, x0
    mov   x20, x1
    mov   x21, xzr                     /* i */
    mov   x22, xzr                     /* nonbg */
    mov   x23, xzr                     /* ncolors */
    adrp  x24, g_fb160_buf
    add   x24, x24, :lo12:g_fb160_buf
    mov   w25, #FB160_PIXELS
.Lfs_pix:
    cmp   x21, x25
    b.hs  .Lfs_done
    ldr   w8, [x24, x21, lsl #2]
    and   w8, w8, #0x00FFFFFF
    cbz   w8, .Lfs_next
    add   x22, x22, #1
    cmp   x23, #64
    b.hs  .Lfs_next
    mov   x9, xzr                      /* j */
.Lfs_uniq:
    cmp   x9, x23
    b.hs  .Lfs_add
    ldr   w10, [sp, x9, lsl #2]
    cmp   w10, w8
    b.eq  .Lfs_next
    add   x9, x9, #1
    b     .Lfs_uniq
.Lfs_add:
    str   w8, [sp, x23, lsl #2]
    add   x23, x23, #1
.Lfs_next:
    add   x21, x21, #1
    b     .Lfs_pix
.Lfs_done:
    str   w22, [x19]
    str   w23, [x20]
    ldp   x25, x30, [sp, #304]
    ldp   x23, x24, [sp, #288]
    ldp   x21, x22, [sp, #272]
    ldp   x19, x20, [sp, #256]
    add   sp, sp, #336
    ret
    .size compute_fb160_stats, .-compute_fb160_stats

/* static void build_repair_prompt(const char *task, const char *broken_uasm,
 *      const char *observation, char *dst, size_t cap, int patch_mode)  x86 :2698
 * x0..x5 positionally.  x19 p, x20 dst, x21 cap, x22 pos, x23 ln, x24 task,
 * x25 observation, x26 patch_mode, x27 ls, x28 llen.  The x86 spills observation,
 * patch_mode and ln into its frame because it runs out of scratch; eleven callee
 * saved registers cover them here. */
    .globl build_repair_prompt
    .type  build_repair_prompt, @function
build_repair_prompt:
    stp   x19, x20, [sp, #-96]!
    stp   x21, x22, [sp, #16]
    stp   x23, x24, [sp, #32]
    stp   x25, x26, [sp, #48]
    stp   x27, x28, [sp, #64]
    str   x30, [sp, #80]
    mov   x24, x0
    mov   x19, x1
    mov   x25, x2
    mov   x20, x3
    mov   x21, x4
    mov   w26, w5

    mov   x0, x20
    mov   x1, x21
    adrp  x2, str_rep_hdr_fmt
    add   x2, x2, :lo12:str_rep_hdr_fmt
    adrp  x3, SYSTEM_PROMPT_SHORT
    add   x3, x3, :lo12:SYSTEM_PROMPT_SHORT
    mov   x4, x24
    bl    zapp_snprintf
    sxtw  x22, w0                      /* pos, sign-extended as on x86 */
    mov   x23, #1                      /* ln */
.Lrp_loop:
    ldrb  w8, [x19]
    cbz   w8, .Lrp_done
    add   x8, x22, #128                /* stop when the tail could not fit */
    cmp   x8, x21
    b.hs  .Lrp_done
    mov   x27, x19                     /* ls */
.Lrp_eol:
    ldrb  w8, [x19]
    cbz   w8, .Lrp_got
    cmp   w8, #10
    b.eq  .Lrp_got
    add   x19, x19, #1
    b     .Lrp_eol
.Lrp_got:
    sub   x28, x19, x27                /* llen */
    ldrb  w8, [x19]
    cmp   w8, #10
    b.ne  .Lrp_chk_empty
    add   x19, x19, #1
.Lrp_chk_empty:
    cbnz  x28, .Lrp_emit
    ldrb  w8, [x19]
    cbnz  w8, .Lrp_emit
    b     .Lrp_done                    /* a trailing blank line ends the block */
.Lrp_emit:
    add   x0, x20, x22                 /* dst + pos */
    mov   x1, x21
    sub   x1, x1, x22                  /* cap - pos */
    adrp  x2, str_rep_ln_fmt
    add   x2, x2, :lo12:str_rep_ln_fmt
    mov   w3, w23                      /* the pre-increment line number */
    add   x23, x23, #1
    bl    zapp_snprintf
    sxtw  x8, w0
    add   x22, x22, x8
    add   x8, x22, x28
    add   x8, x8, #2                   /* the line plus its newline and NUL */
    cmp   x8, x21
    b.hs  .Lrp_loop                    /* no room: counted but not copied */
    add   x0, x20, x22
    mov   x1, x27
    mov   x2, x28
    bl    zapp_memcpy
    add   x22, x22, x28
    add   x8, x20, x22
    mov   w9, #10
    strb  w9, [x8]
    add   x22, x22, #1
    strb  wzr, [x20, x22]
    b     .Lrp_loop
.Lrp_done:
    add   x0, x20, x22
    mov   x1, x21
    sub   x1, x1, x22
    cbnz  w26, .Lrp_patch
    adrp  x2, str_rep_tail_full
    add   x2, x2, :lo12:str_rep_tail_full
    b     .Lrp_tail
.Lrp_patch:
    adrp  x2, str_rep_tail_patch
    add   x2, x2, :lo12:str_rep_tail_patch
.Lrp_tail:
    mov   x3, x25
    bl    zapp_snprintf
    ldr   x30, [sp, #80]
    ldp   x27, x28, [sp, #64]
    ldp   x25, x26, [sp, #48]
    ldp   x23, x24, [sp, #32]
    ldp   x21, x22, [sp, #16]
    ldp   x19, x20, [sp], #96
    ret
    .size build_repair_prompt, .-build_repair_prompt

/* ============================================================================
 * batch B7: SECTION 4A, the monitored Ring-3 execution and its forensics.
 * ==========================================================================*/

/* void sandbox_reset_160(void)                                        x86 sandbox.asm:322
 * Clears the 160x120 framebuffer and the user data page set, then makes the
 * freshly assembled code fetchable.  The x86 reloads cr3 for that; on AArch64 the
 * pages are already mapped identity, so what is actually required is cleaning the
 * data cache and invalidating the instruction cache over the code buffer: the
 * Cortex-A72 has separate L1 I and D caches and does not keep them coherent for
 * self-modifying code (QEMU's TCG papers over this, real Pi4 silicon does not).
 * DC CVAU + IC IVAU by address, then DSB ISH + ISB, is the ARMv8 sequence for it. */
    .globl sandbox_reset_160
    .type  sandbox_reset_160, @function
sandbox_reset_160:
    stp   x19, x20, [sp, #-32]!
    stp   x21, x30, [sp, #16]          /* it calls: RETRO #281 */
    adrp  x19, g_fb160_buf
    add   x19, x19, :lo12:g_fb160_buf
    mov   x0, x19
    mov   x1, xzr
    ldr   x2, =(FB160_PAGES * 4096)
    bl    zapp_memset
    adrp  x20, g_user_data_buf
    add   x20, x20, :lo12:g_user_data_buf
    mov   x0, x20
    mov   x1, xzr
    ldr   x2, =65536            /* the x86 clears exactly 64 KiB here, not the whole
                                 * USER_DATA_PAGES window: using the page count would
                                 * wipe sixteen times more of .bss than the original
                                 * does (1:1 discipline) */
    bl    zapp_memset

    adrp  x21, g_user_code_buf
    add   x21, x21, :lo12:g_user_code_buf
    ldr   x1, =(USER_CODE_PAGES * 4096)
    add   x1, x21, x1
1:  dc    cvau, x21
    ic    ivau, x21
    add   x21, x21, #64
    cmp   x21, x1
    b.lt  1b
    dsb   ish
    isb
    ldp   x21, x30, [sp, #16]
    ldp   x19, x20, [sp], #32
    ret
    .size sandbox_reset_160, .-sandbox_reset_160

/* static void run160_monitored(src, len, max_frames, hud_ok_title,
 *                              check_visual, RunOutcome *out)     x86 zapp_ai.asm:2904
 * x0..x5 positionally.  Frame 224: [0..119] the SandboxResult the x86 keeps at
 * rsp+16, scalars at 120..143, callee saves at 144..175 (well inside the LDP
 * plus-512 window, RETRO #319).  x19 src, x20 len, x21 out, x22 frame,
 * x23 input5, x24/x25 scratch held across calls -- the printf family preserves
 * x19-x28 as of dfb553d, so none of them needs a memory slot here. */
    .globl run160_monitored
    .type  run160_monitored, @function
run160_monitored:
    sub   sp, sp, #224
    stp   x19, x20, [sp, #144]        /* the pairs are 16 bytes apart: an stp writes
                                      * two registers, so 144/152/160/168 (spaced by
                                      * 8) had every later pair landing on the
                                      * previous pair's second slot -- caught by the
                                      * frame slot map the same round this function
                                      * was written, before any test exercised it */
    stp   x21, x22, [sp, #160]
    stp   x23, x24, [sp, #176]
    stp   x25, x30, [sp, #192]
    mov   x19, x0
    mov   x20, x1
    mov   x21, x5
    str   w2, [sp, #128]                /* max_frames */
    str   x3, [sp, #120]                /* hud_ok_title */
    str   w4, [sp, #132]                /* check_visual */
    str   wzr, [sp, #136]               /* nb */
    str   wzr, [sp, #140]               /* nc */

    mov   x0, x21
    mov   x1, xzr
    ldr   x2, =RO_SIZE
    bl    zapp_memset

    mov   x0, x19
    mov   x1, x20
    adrp  x2, g_user_code_buf
    add   x2, x2, :lo12:g_user_code_buf
    ldr   w3, =USER_CODE_MAX
    bl    uasm_assemble
    cmp   x0, #0
    b.ge  .Lr1m_ok

    /* assembly error */
    mov   w8, #RUN_ASM_ERR
    str   w8, [x21, #RO_STATUS]
    adrp  x8, g_uasm_err_line
    ldr   w8, [x8, :lo12:g_uasm_err_line]
    str   w8, [x21, #RO_LINE]
    adrp  x9, g_uasm_err_msg
    ldr   x24, [x9, :lo12:g_uasm_err_msg]
    cbnz  x24, .Lr1m_emsg
    adrp  x24, str_syntax_err
    add   x24, x24, :lo12:str_syntax_err
.Lr1m_emsg:
    add   x0, x21, #RO_OBS
    mov   w1, #256
    adrp  x2, str_uasm_err_obs
    add   x2, x2, :lo12:str_uasm_err_obs
    ldr   w3, [x21, #RO_LINE]
    mov   x4, x24
    bl    zapp_snprintf
    add   x0, x21, #RO_SHORT_HUD
    mov   w1, #180
    adrp  x2, str_uasm_err_hud
    add   x2, x2, :lo12:str_uasm_err_hud
    ldr   w3, [x21, #RO_LINE]
    mov   x4, x24
    bl    zapp_snprintf
    b     .Lr1m_ret

.Lr1m_ok:
    mov   x25, x0                       /* the byte count, ai_printf's 2nd argument */
    adrp  x0, str_uasm_ok
    add   x0, x0, :lo12:str_uasm_ok
    mov   x1, x25
    adrp  x2, g_uasm_n_insns
    ldr   w2, [x2, :lo12:g_uasm_n_insns]
    bl    ai_printf

    adrp  x8, g_split_mode
    ldr   w8, [x8, :lo12:g_split_mode]
    cbz   w8, .Lr1m_full
    mov   w0, #VIEW_X
    mov   w1, #VIEW_Y
    mov   w2, #VIEW_W
    mov   w3, #VIEW_H
    ldr   w4, =0x00070B12
    bl    fb_fill_rect
    adrp  x0, str_live_ring3
    add   x0, x0, :lo12:str_live_ring3
    ldr   w1, =0x0038EF7D
    ldr   w2, =0x00123828
    ldr   w3, =0x0055FFAA
    bl    ui_set_viewport_state
    b     .Lr1m_start
.Lr1m_full:
    ldr   w0, =0x000A0E14
    bl    fb_clear_app

.Lr1m_start:
    bl    sandbox_reset_160
    bl    ps2_flush_keys
    ldr   w0, =0x00123828
    ldr   w1, =0x0055FFAA
    ldr   x2, [sp, #120]
    bl    fb_draw_hud_bar
    mov   w22, wzr                      /* frame */

.Lr1m_loop:
    ldr   w8, [sp, #128]
    cbz   w8, .Lr1m_run
    cmp   w22, w8
    b.ge  .Lr1m_done
.Lr1m_run:
    bl    ps2_sample_input5
    mov   w23, w0
    adrp  x8, g_esc_pressed
    ldrb  w8, [x8, :lo12:g_esc_pressed]
    cbnz  w8, .Lr1m_abort
    adrp  x8, g_abi_page
    add   x8, x8, :lo12:g_abi_page
    ldrb  w8, [x8, #0x70]
    cbnz  w8, .Lr1m_abort

    /* ticks_ms = (frame * 1000) / 60, unsigned as on x86 */
    uxtw  x9, w22
    ldr   x10, =1000
    mul   x9, x9, x10
    ldr   x10, =60
    udiv  x9, x9, x10
    mov   x0, x9
    mov   w1, w23
    ldr   w2, =150                      /* timeout_ms */
    mov   x3, sp                        /* &res */
    bl    sandbox_run_frame160



    ldr   x8, [sp, #SBR_REASON]
    cmp   x8, #SB_REASON_FAULT
    b.eq  .Lr1m_fault
    cmp   x8, #SB_REASON_TIMEOUT
    b.eq  .Lr1m_timeout
    cmp   x8, #SB_REASON_ABORT
    b.eq  .Lr1m_abort

    adrp  x0, g_fb160_buf
    add   x0, x0, :lo12:g_fb160_buf
    bl    fb_blit_160x120_6x
    ldr   x8, [sp, #SBR_RAX]
    cmp   x8, #1
    b.ne  .Lr1m_midvis
    add   w22, w22, #1
    b     .Lr1m_done

.Lr1m_midvis:
    ldr   w8, [sp, #132]
    cbz   w8, .Lr1m_delay
    ldr   w8, [sp, #128]
    cbnz  w8, .Lr1m_delay
    cmp   w22, #59
    b.ne  .Lr1m_delay
    add   x0, sp, #136
    add   x1, sp, #140
    bl    compute_fb160_stats
    ldr   w8, [sp, #136]
    cmp   w8, #32
    b.lo  .Lr1m_visfail
    ldr   w9, [sp, #140]
    cmp   w9, #2
    b.hs  .Lr1m_delay
.Lr1m_visfail:
    bl    ps2_flush_keys
    mov   w8, #RUN_VISUAL_ERR
    str   w8, [x21, #RO_STATUS]
    add   w9, w22, #1
    str   w9, [x21, #RO_FRAMES]
    ldr   w8, [sp, #136]
    str   w8, [x21, #RO_NONBG]
    ldr   w8, [sp, #140]
    str   w8, [x21, #RO_COLORS]
    b     .Lr1m_visfmt

.Lr1m_delay:
    ldr   w0, =4000
    ldr   w8, [sp, #128]
    cbnz  w8, .Lr1m_dodelay
    ldr   w0, =16000
.Lr1m_dodelay:
    bl    pit_delay_us
    add   w22, w22, #1
    b     .Lr1m_loop

.Lr1m_abort:
    bl    ps2_flush_keys
    mov   w8, #RUN_ABORT
    str   w8, [x21, #RO_STATUS]
    str   w22, [x21, #RO_FRAMES]
    add   x0, sp, #136
    add   x1, sp, #140
    bl    compute_fb160_stats
    ldr   w8, [sp, #136]
    str   w8, [x21, #RO_NONBG]
    ldr   w8, [sp, #140]
    str   w8, [x21, #RO_COLORS]
    b     .Lr1m_ret

.Lr1m_done:
    bl    ps2_flush_keys
    mov   w8, #RUN_OK
    str   w8, [x21, #RO_STATUS]
    str   w22, [x21, #RO_FRAMES]
    add   x0, sp, #136
    add   x1, sp, #140
    bl    compute_fb160_stats
    ldr   w8, [sp, #136]
    str   w8, [x21, #RO_NONBG]
    ldr   w8, [sp, #140]
    str   w8, [x21, #RO_COLORS]
    ldr   w8, [sp, #132]
    cbz   w8, .Lr1m_ret                   /* check_visual off */
    ldr   w8, [x21, #RO_NONBG]
    cmp   w8, #32
    b.lo  .Lr1m_postvis
    ldr   w8, [x21, #RO_COLORS]
    cmp   w8, #2
    b.hs  .Lr1m_ret
.Lr1m_postvis:
    mov   w8, #RUN_VISUAL_ERR
    str   w8, [x21, #RO_STATUS]
.Lr1m_visfmt:
    add   x0, x21, #RO_OBS
    mov   w1, #256
    adrp  x2, str_vis_obs
    add   x2, x2, :lo12:str_vis_obs
    ldr   w3, [x21, #RO_NONBG]
    ldr   w4, [x21, #RO_COLORS]
    bl    zapp_snprintf
    add   x0, x21, #RO_SHORT_HUD
    mov   w1, #180
    adrp  x2, str_vis_hud
    add   x2, x2, :lo12:str_vis_hud
    ldr   w3, [x21, #RO_NONBG]
    ldr   w4, [x21, #RO_COLORS]
    bl    zapp_snprintf
    b     .Lr1m_ret

.Lr1m_fault:
    bl    ps2_flush_keys
    mov   w8, #RUN_FAULT
    str   w8, [x21, #RO_STATUS]
    str   w22, [x21, #RO_FRAMES]
    ldr   x8, [sp, #SBR_VEC]
    str   x8, [x21, #RO_VEC]
    ldr   x8, [sp, #SBR_RIP]
    str   x8, [x21, #RO_RIP]
    ldr   x8, [sp, #SBR_CR2]
    str   x8, [x21, #RO_CR2]
    ldr   x8, [sp, #SBR_ERR]
    str   x8, [x21, #RO_ERR]
    /* line = the RIP is inside the user code window ? uasm_lookup_line(rip - base) */
    ldr   x0, [x21, #RO_RIP]
    ldr   x1, =USER_CODE_VA
    cmp   x0, x1
    b.lo  .Lr1m_flt_ok
    sub   x0, x0, x1
    bl    uasm_lookup_line
    b     1f
.Lr1m_flt_ok:
    mov   w0, wzr
1:  str   w0, [x21, #RO_LINE]
    ldr   x0, [x21, #RO_VEC]
    bl    exc_name
    mov   x24, x0
    ldr   x8, [x21, #RO_VEC]
    cmp   x8, #14
    b.eq  .Lr1m_pf
    cmp   x8, #13
    b.eq  .Lr1m_gp
    add   x0, x21, #RO_OBS
    mov   w1, #256
    adrp  x2, str_exc_obs
    add   x2, x2, :lo12:str_exc_obs
    mov   x3, x24
    ldr   x4, [x21, #RO_RIP]
    ldr   w5, [x21, #RO_LINE]
    mov   x6, x22                       /* the 7th argument: on x86 a stack slot,
                                        * on A64 simply x6 (fact #305) */
    bl    zapp_snprintf
    add   x0, x21, #RO_SHORT_HUD
    mov   w1, #180
    adrp  x2, str_exc_hud
    add   x2, x2, :lo12:str_exc_hud
    mov   x3, x24
    ldr   w4, [x21, #RO_LINE]
    mov   w5, w22
    bl    zapp_snprintf
    b     .Lr1m_ret
.Lr1m_pf:
    add   x0, x21, #RO_OBS
    mov   w1, #256
    adrp  x2, str_pf_obs
    add   x2, x2, :lo12:str_pf_obs
    ldr   x3, [x21, #RO_RIP]
    ldr   w4, [x21, #RO_LINE]
    mov   w5, w22
    ldr   x6, [x21, #RO_CR2]            /* 7th and 8th arguments ride in x6/x7 */
    ldr   x7, [x21, #RO_ERR]
    bl    zapp_snprintf
    add   x0, x21, #RO_SHORT_HUD
    mov   w1, #180
    adrp  x2, str_pf_hud
    add   x2, x2, :lo12:str_pf_hud
    ldr   w3, [x21, #RO_LINE]
    ldr   x4, [x21, #RO_CR2]
    bl    zapp_snprintf
    b     .Lr1m_ret
.Lr1m_gp:
    add   x0, x21, #RO_OBS
    mov   w1, #256
    adrp  x2, str_gp_obs
    add   x2, x2, :lo12:str_gp_obs
    ldr   x3, [x21, #RO_RIP]
    ldr   w4, [x21, #RO_LINE]
    mov   w5, w22
    ldr   x6, [x21, #RO_ERR]
    bl    zapp_snprintf
    add   x0, x21, #RO_SHORT_HUD
    mov   w1, #180
    adrp  x2, str_gp_hud
    add   x2, x2, :lo12:str_gp_hud
    ldr   w3, [x21, #RO_LINE]
    ldr   x4, [x21, #RO_ERR]
    bl    zapp_snprintf
    b     .Lr1m_ret

.Lr1m_timeout:
    bl    ps2_flush_keys
    mov   w8, #RUN_TIMEOUT
    str   w8, [x21, #RO_STATUS]
    str   w22, [x21, #RO_FRAMES]
    ldr   x8, [sp, #SBR_RIP]
    str   x8, [x21, #RO_RIP]
    ldr   x0, [x21, #RO_RIP]
    ldr   x1, =USER_CODE_VA
    cmp   x0, x1
    b.lo  .Lr1m_to_ok
    sub   x0, x0, x1
    bl    uasm_lookup_line
    b     1f
.Lr1m_to_ok:
    mov   w0, wzr
1:  str   w0, [x21, #RO_LINE]
    add   x0, x21, #RO_OBS
    mov   w1, #256
    adrp  x2, str_to_obs
    add   x2, x2, :lo12:str_to_obs
    mov   w3, w22
    ldr   x4, [x21, #RO_RIP]
    mov   w5, w0
    bl    zapp_snprintf
    add   x0, x21, #RO_SHORT_HUD
    mov   w1, #180
    adrp  x2, str_to_hud
    add   x2, x2, :lo12:str_to_hud
    ldr   w3, [x21, #RO_LINE]
    mov   w4, w22
    bl    zapp_snprintf

.Lr1m_ret:
    ldp   x25, x30, [sp, #192]
    ldp   x23, x24, [sp, #176]
    ldp   x21, x22, [sp, #160]
    ldp   x19, x20, [sp, #144]
    add   sp, sp, #224
    ret
    .size run160_monitored, .-run160_monitored
/* gas's `mov rd, #imm` is a single-instruction alias and only covers an immediate
 * that fits one MOVZ/MOVN field.  The HUD palette entries are 24-bit and the
 * nanosecond divisor is 10^6, so both need MOVZ+MOVK.  One macro keeps the eight
 * call sites readable instead of spelling out the halves. */

/* ============================================================================
 * batch B6 tail: the two StreamCtx callbacks run_ai_pipeline hands to
 * zapp_llm_generate_raw.  They are reached only through lea (the callback
 * pointers are stored into the job/StreamCtx), so dep_census never sees them --
 * fact #458 again, and mem verify is what caught them.
 * ==========================================================================*/

/* static int ai_prefill_cb(int done_toks, int total_toks, StreamCtx *sc)
 *                                        x86 :2466, 106 source lines
 * x0=done_toks, x1=total_toks, x2=sc -> w0 (1 = abort, 0 = continue)
 *
 * x86 role map: r12->x19 done_toks, r13->x20 total_toks, r14->x21 sc,
 *               rbx->x22 el_ms, r15->x23 pct
 *
 * The x86 parks three values on the stack for zapp_snprintf's 7th, 8th and 9th
 * arguments because x86-64 has six integer argument registers.  AArch64 has
 * eight, so the first two of those become x6/x7 and only the last still needs a
 * stack slot.  Same positional remap as r8/r9 -> x4/x5 in the GEMM workers
 * (#291), just pointing the other way.  x6/x7 are caller-saved, so the two
 * fractions live in frame slots and are reloaded before every call. */
    .globl ai_prefill_cb
    .type  ai_prefill_cb, @function
ai_prefill_cb:
    sub   sp, sp, #176
    stp   x19, x20, [sp, #96]
    stp   x21, x22, [sp, #112]
    stp   x23, x24, [sp, #128]
    stp   x29, x30, [sp, #144]
    mov   x29, sp
    mov   w19, w0                      /* done_toks */
    mov   w20, w1                      /* total_toks */
    mov   x21, x2                      /* sc */
    str   w20, [x21, #SC_PROMPT_TOKS]

    bl    ps2_poll_all
    adrp  x8, g_esc_pressed
    add   x8, x8, :lo12:g_esc_pressed
    ldrb  w8, [x8]
    cbnz  w8, .Lpc_abort

    bl    timer_ns
    ldr   x9, [x21, #SC_T_START_NS]
    mov   w22, #1                      /* el_ms floors at 1: the tps division
                                        * below divides by it, and a zero
                                        * elapsed time would divide by zero */
    cmp   x0, x9
    b.le  .Lpc_el_ok
    sub   x0, x0, x9
    LOAD_IMM32 w9, 1000000
    udiv  x0, x0, x9
    cbz   x0, .Lpc_el_ok
    mov   x22, x0
.Lpc_el_ok:
    /* pct = total_toks > 0 ? done_toks * 100 / total_toks : 0 */
    mov   x23, xzr
    cmp   w20, #0
    b.le  .Lpc_pct_ok
    sxtw  x0, w19
    mov   w9, #100
    mul   x0, x0, x9
    sxtw  x9, w20
    udiv  x0, x0, x9
    mov   x23, x0
.Lpc_pct_ok:
    /* tps_x10 = done_toks > 0 ? done_toks * 10000 / el_ms : 0 */
    mov   x0, xzr
    cmp   w19, #0
    b.le  .Lpc_tps_ok
    sxtw  x0, w19
    mov   w9, #10000
    mul   x0, x0, x9
    udiv  x0, x0, x22
.Lpc_tps_ok:
    mov   w9, #10
    udiv  x10, x0, x9                  /* tps/10  */
    msub  x0, x10, x9, x0              /* tps%10  */
    str   x10, [sp]                    /* 7th argument */
    str   x0, [sp, #8]                 /* 8th argument */

    bl    zapp_smp_active_cpus
    str   x0, [sp, #16]                /* 9th argument -- the only stack one */

    adrp  x0, g_hud_line
    add   x0, x0, :lo12:g_hud_line
    mov   w1, #HUD_LINE_SIZE
    adrp  x2, str_prefill_hud
    add   x2, x2, :lo12:str_prefill_hud
    mov   w3, w19
    mov   w4, w20
    mov   x5, x23
    ldr   x6, [sp]
    ldr   x7, [sp, #8]
    bl    zapp_snprintf

    ldr   w0, [x21, #SC_HUD_BG]
    ldr   w1, [x21, #SC_HUD_FG]
    adrp  x2, g_hud_line
    add   x2, x2, :lo12:g_hud_line
    bl    fb_draw_hud_bar

    add   x0, sp, #32                  /* badge[36] */
    mov   w1, #36
    adrp  x2, str_prefill_badge
    add   x2, x2, :lo12:str_prefill_badge
    mov   w3, w19
    mov   w4, w20
    mov   x5, x23
    ldr   x6, [sp]
    ldr   x7, [sp, #8]
    bl    zapp_snprintf

    /* The red viewport border means "a repair is pending"; the badge keeps its
     * normal colour either way.  0x009B111E does not fit a CMP immediate (12
     * bits), so it goes through a register. */
    add   x0, sp, #32
    ldr   w2, [x21, #SC_HUD_BG]
    ldr   w3, [x21, #SC_HUD_FG]
    LOAD_IMM32 w1, 0x004CC9F0
    LOAD_IMM32 w8, 0x009B111E
    cmp   w2, w8
    b.ne  .Lpc_border_ok
    LOAD_IMM32 w1, 0x00FF3355
.Lpc_border_ok:
    bl    ui_set_viewport_state
    mov   w0, #0
    b     .Lpc_ret
.Lpc_abort:
    mov   w0, #1
.Lpc_ret:
    ldp   x29, x30, [sp, #144]
    ldp   x23, x24, [sp, #128]
    ldp   x21, x22, [sp, #112]
    ldp   x19, x20, [sp, #96]
    add   sp, sp, #176
    ret
    .size ai_prefill_cb, .-ai_prefill_cb

/* static int ai_stream_cb(const char *piece, int plen, int step, void *sc)
 *                                        x86 :2572, 114 source lines
 * x0=piece, x1=plen, x2=step, x3=sc -> w0 (1 = abort, 0 = continue)
 *
 * x86 role map: r12->x19 piece, r13->x20 plen, r14->x21 step, r15->x22 sc,
 *               rbx->x23 the putc index, then rbx->x24 dec_ms and r12->x25 tps/10
 *
 * Its zapp_snprintf call has exactly eight arguments, so on AArch64 all eight
 * live in x0-x7 and the frame needs no stack-argument area at all -- unlike
 * ai_prefill_cb's nine.  The two callbacks therefore differ in frame shape for a
 * reason that is invisible in the x86 source. */
    .globl ai_stream_cb
    .type  ai_stream_cb, @function
ai_stream_cb:
    sub   sp, sp, #176
    stp   x19, x20, [sp, #96]
    stp   x21, x22, [sp, #112]
    stp   x23, x24, [sp, #128]
    stp   x29, x30, [sp, #144]
    mov   x29, sp
    mov   x19, x0                      /* piece */
    mov   w20, w1                      /* plen */
    mov   w21, w2                      /* step */
    mov   x22, x3                      /* sc */

    bl    timer_ns
    str   x0, [sp, #16]                /* now */
    cbnz  w21, .Lsc_not_first
    str   x0, [x22, #SC_T_FIRST_TOK_NS]
    ldr   w2, [x22, #SC_HUD_BG]
    ldr   w3, [x22, #SC_HUD_FG]
    LOAD_IMM32 w1, 0x004CC9F0
    LOAD_IMM32 w8, 0x009B111E
    cmp   w2, w8
    b.ne  .Lsc_sb_ok
    LOAD_IMM32 w1, 0x00FF3355
.Lsc_sb_ok:
    adrp  x0, str_stream_badge
    add   x0, x0, :lo12:str_stream_badge
    bl    ui_set_viewport_state

.Lsc_not_first:
    add   w9, w21, #1
    str   w9, [x22, #SC_GEN_TOKS]

    /* The index stays 64-bit: gas rejects a 32-bit index register in the LDR
     * register-offset form (#505), and ldrsb is in that encoding family. */
    mov   x23, xzr                     /* i */
.Lsc_putc:
    cmp   x23, x20
    b.ge  .Lsc_putc_done
    ldrsb w0, [x19, x23]
    bl    console_putc
    add   x23, x23, #1
    b     .Lsc_putc
.Lsc_putc_done:
    tst   w21, #3                      /* poll every 4 tokens */
    b.ne  .Lsc_chk_hud
    bl    ps2_poll_all
    adrp  x8, g_esc_pressed
    add   x8, x8, :lo12:g_esc_pressed
    ldrb  w8, [x8]
    cbnz  w8, .Lsc_abort

.Lsc_chk_hud:
    tst   w21, #7
    b.eq  .Lsc_do_hud
    cmp   w21, #1
    b.ne  .Lsc_cont

.Lsc_do_hud:
    ldr   x0, [sp, #16]                /* now */
    ldr   x9, [x22, #SC_T_FIRST_TOK_NS]
    mov   w24, #1                      /* dec_ms floors at 1, same reason */
    cmp   x0, x9
    b.le  .Lsc_dec_ok
    sub   x0, x0, x9
    LOAD_IMM32 w9, 1000000
    udiv  x0, x0, x9
    cbz   x0, .Lsc_dec_ok
    mov   x24, x0
.Lsc_dec_ok:
    add   w9, w21, #1
    sxtw  x0, w9
    mov   w9, #10000
    mul   x0, x0, x9
    udiv  x0, x0, x24                  /* tps_x10 */
    mov   w9, #10
    udiv  x10, x0, x9                  /* tps/10 */
    msub  x0, x10, x9, x0              /* tps%10 */
    /* x24 (dec_ms) is dead past the udiv above, so tps/10 reuses it -- the same
     * reuse the x86 makes when it overwrites r12 (piece) with rax at this point.
     * Writing x25 here instead was caught by check_abi: "writes x25 without
     * saving", and the frame only saves x19-x24. */
    mov   x24, x10                     /* tps/10 */
    str   x0, [sp]                     /* tps%10 -- x0 does not survive the call */

    bl    zapp_smp_active_cpus
    str   x0, [sp, #8]                 /* active_cpus, ditto */

    /* Eight arguments, so x0-x7 and no stack slots: the x86 needed [rsp] and
     * [rsp+8] for the last two and this one does not. */
    adrp  x0, g_hud_line
    add   x0, x0, :lo12:g_hud_line
    mov   w1, #HUD_LINE_SIZE
    adrp  x2, str_stream_hud
    add   x2, x2, :lo12:str_stream_hud
    ldr   x3, [x22, #SC_MODE_LABEL]
    add   w4, w21, #1
    mov   x5, x24
    ldr   x6, [sp]
    ldr   x7, [sp, #8]
    bl    zapp_snprintf

    ldr   w0, [x22, #SC_HUD_BG]
    ldr   w1, [x22, #SC_HUD_FG]
    adrp  x2, g_hud_line
    add   x2, x2, :lo12:g_hud_line
    bl    fb_draw_hud_bar

.Lsc_cont:
    mov   w0, #0
    b     .Lsc_ret
.Lsc_abort:
    mov   w0, #1
.Lsc_ret:
    ldp   x29, x30, [sp, #144]
    ldp   x23, x24, [sp, #128]
    ldp   x21, x22, [sp, #112]
    ldp   x19, x20, [sp, #96]
    add   sp, sp, #176
    ret
    .size ai_stream_cb, .-ai_stream_cb
/* ============================================================================
 * batch B6: run_ai_pipeline -- the 715-source-line orchestrator (x86 src:3395).
 *
 * x86 role map: r12->x19 olen, r13->x20 t_end.  Everything else stays in frame
 * slots, which is why the function needs no more than two callee-saved registers
 * even though it makes sixty-odd calls.
 *
 * The frame keeps the x86 offsets verbatim -- the job of translating this function
 * is positional remapping, not re-derivation -- so `out` is at [sp,#48], ok_hud at
 * [sp,#800], telem at [sp,#992], rlabel at [sp,#1088], the StreamCtx at [sp,#1136]
 * and the saved arguments/counters at [sp,#1184..1269], exactly as on x86.  The
 * saved registers go above them at [sp,#1320] because STP's signed offset only
 * reaches +-512 (fact #319) and 1320 is far beyond that, so the base is computed
 * once in the prologue and again in the epilogue.
 * ==========================================================================*/
    .globl run_ai_pipeline
    .type  run_ai_pipeline, @function
run_ai_pipeline:
    /* The not-loaded early-out needs no frame: it prints and returns. */
    adrp  x8, g_ai_ready
    add   x8, x8, :lo12:g_ai_ready
    ldrb  w8, [x8]
    cbnz  w8, .Lpipe_ready
    LOAD_IMM32 w0, 0x00FF5566
    bl    fb_console_set_fg
    adrp  x0, str_ai_not_loaded
    add   x0, x0, :lo12:str_ai_not_loaded
    bl    ai_printf
    mov   w0, #0
    ret

.Lpipe_ready:
    sub   sp, sp, #1424
    /* Individual stores rather than stp, for two reasons that turn out to be the
     * same reason.  STP/LDP's signed offset reaches only +-512 (fact #319) and
     * the save area sits at [sp,#1320], far beyond it -- while STR/LDR's unsigned
     * offset reaches 32 KB, so single accesses fit.  And check_abi only recognises
     * a save through [sp,#imm]: with a computed base it reported "calls without
     * saving x30 / writes x19 without saving" for a prologue that was in fact
     * correct.  A big frame is common enough in this port that the tool should
     * learn computed bases, but until it does, staying inside [sp,#imm] keeps the
     * gate honest instead of training me to ignore its findings. */
    str   x19, [sp, #1320]
    str   x20, [sp, #1328]
    str   x21, [sp, #1336]
    str   x22, [sp, #1344]
    str   x23, [sp, #1352]
    str   x24, [sp, #1360]
    str   x25, [sp, #1368]
    str   x26, [sp, #1376]
    str   x27, [sp, #1384]
    str   x28, [sp, #1392]
    str   x29, [sp, #1400]
    str   x30, [sp, #1408]
    mov   x29, sp

    str   x0, [sp, #1184]             /* task_prompt */
    str   x1, [sp, #1192]             /* initial_broken_uasm */
    str   w2, [sp, #1232]             /* max_frames */
    str   w3, [sp, #1236]             /* max_repairs */
    str   x4, [sp, #1200]             /* test_tag */
    str   wzr, [sp, #1208]            /* last_prefill_ms */
    str   wzr, [sp, #1216]            /* last_decode_ms */
    str   wzr, [sp, #1224]            /* last_tps_x10 */
    str   wzr, [sp, #1244]            /* total_prompt_toks */
    str   wzr, [sp, #1248]            /* total_gen_toks */
    str   wzr, [sp, #1252]            /* repair_attempt */
    strb  wzr, [sp, #1268]            /* had_repair */
    strb  wzr, [sp, #1269]            /* has_patch_err */
    strb  wzr, [sp, #544]             /* patch_err_obs[0] = '\0' */

    LOAD_IMM32 w0, 0x0066CCFF
    bl    fb_console_set_fg
    ldr   x1, [sp, #1184]
    adrp  x0, str_task_hdr
    add   x0, x0, :lo12:str_task_hdr
    bl    ai_printf

    ldr   x1, [sp, #1192]
    cbz   x1, .Lpipe_scratch

    /* Resume from a supplied broken program: copy it into g_uasm_buf, clamped to
     * UASM_BUF_SIZE-1 so the NUL below always lands inside the buffer. */
    mov   x0, x1
    bl    zapp_strlen
    mov   x19, x0                     /* blen, reused as olen later */
    LOAD_IMM32 x9, UASM_BUF_SIZE
    cmp   x19, x9
    b.lt  .Lpipe_blen_ok
    sub   x19, x9, #1
.Lpipe_blen_ok:
    adrp  x0, g_uasm_buf
    add   x0, x0, :lo12:g_uasm_buf
    ldr   x1, [sp, #1192]
    mov   x2, x19
    bl    zapp_memcpy
    adrp  x0, g_uasm_buf
    add   x0, x0, :lo12:g_uasm_buf
    strb  wzr, [x0, x19]

    LOAD_IMM32 w0, 0x00FFD166
    bl    fb_console_set_fg
    adrp  x0, str_launching_r3
    add   x0, x0, :lo12:str_launching_r3
    bl    ai_printf
    b     .Lpipe_loop_init

.Lpipe_scratch:
    ldr   x0, [sp, #1184]
    adrp  x1, g_prompt_buf
    add   x1, x1, :lo12:g_prompt_buf
    LOAD_IMM32 x2, PROMPT_BUF_SIZE
    bl    build_generate_prompt

    bl    zapp_smp_active_cpus
    adrp  x0, g_hud_line
    add   x0, x0, :lo12:g_hud_line
    LOAD_IMM32 x1, HUD_LINE_SIZE
    adrp  x2, str_hud_gen_init
    add   x2, x2, :lo12:str_hud_gen_init
    mov   w3, w0
    bl    zapp_snprintf

    LOAD_IMM32 w0, 0x00142848
    LOAD_IMM32 w1, 0x0066CCFF
    adrp  x2, g_hud_line
    add   x2, x2, :lo12:g_hud_line
    bl    fb_draw_hud_bar

    adrp  x0, str_badge_gen
    add   x0, x0, :lo12:str_badge_gen
    LOAD_IMM32 w1, 0x004CC9F0
    LOAD_IMM32 w2, 0x00142848
    LOAD_IMM32 w3, 0x0066CCFF
    bl    ui_set_viewport_state

    LOAD_IMM32 w0, 0x00A8DADC
    bl    fb_console_set_fg
    adrp  x0, str_streaming_uasm
    add   x0, x0, :lo12:str_streaming_uasm
    bl    ai_printf
    LOAD_IMM32 w0, 0x00E8EEF8
    bl    fb_console_set_fg

    /* StreamCtx sc at [sp,#1136]: zero it, then set the label and palette. */
    add   x0, sp, #1136
    mov   w1, wzr
    LOAD_IMM32 x2, SC_SIZE
    bl    zapp_memset
    adrp  x9, str_mode_ai_gen
    add   x9, x9, :lo12:str_mode_ai_gen
    str   x9, [sp, #1136 + SC_MODE_LABEL]
    LOAD_IMM32 w9, 0x00142848
    str   w9, [sp, #1136 + SC_HUD_BG]
    LOAD_IMM32 w9, 0x0066CCFF
    str   w9, [sp, #1136 + SC_HUD_FG]
    bl    timer_ns
    str   x0, [sp, #1136 + SC_T_START_NS]

    str   wzr, [sp, #1260]            /* ptok */
    str   wzr, [sp, #1264]            /* gtok */
    bl    ps2_flush_keys
    bl    zapp_smp_wake

    /* zapp_llm_generate_raw takes eleven arguments.  On x86-64 the last five are
     * stack arguments; on AArch64 the first eight are registers, so the token
     * counters and the two callbacks move into x6/x7 and only the three that were
     * arguments 9-11 on x86 keep a stack slot -- arguments 9, 10 and 11 here are
     * the SAME three, because generate_raw's own port reads them at [sp,#96/104/112]
     * after its prologue.  Position, not role, decides (fact #291). */
    add   x9, sp, #1260
    str   x9, [sp]                    /* 7th: &ptok  -> x6 */
    add   x9, sp, #1264
    str   x9, [sp, #8]                /* 8th: &gtok  -> x7 */
    adrp  x9, ai_stream_cb
    add   x9, x9, :lo12:ai_stream_cb
    str   x9, [sp, #16]               /* 9th */
    adrp  x9, ai_prefill_cb
    add   x9, x9, :lo12:ai_prefill_cb
    str   x9, [sp, #24]               /* 10th */
    add   x9, sp, #1136
    str   x9, [sp, #32]               /* 11th: &sc */

    adrp  x0, g_llm
    add   x0, x0, :lo12:g_llm
    adrp  x1, g_prompt_buf
    add   x1, x1, :lo12:g_prompt_buf
    adrp  x2, g_gen_raw_buf
    add   x2, x2, :lo12:g_gen_raw_buf
    LOAD_IMM32 w3, GEN_RAW_BUF_SIZE
    mov   w4, #2600                   /* max_new_tokens */
    mov   w5, #1                      /* stop_on_fence */
    ldr   x6, [sp]
    ldr   x7, [sp, #8]
    bl    zapp_llm_generate_raw
    mov   w19, w0                     /* olen */

    bl    zapp_smp_sleep
    bl    timer_ns
    mov   x20, x0                     /* t_end */

    ldr   w9, [sp, #1260]
    ldr   w10, [sp, #1244]
    add   w10, w10, w9
    str   w10, [sp, #1244]
    ldr   w9, [sp, #1264]
    ldr   w10, [sp, #1248]
    add   w10, w10, w9
    str   w10, [sp, #1248]

    /* prefill_ms = (first_tok - start) / 1e6, decode_ms = (t_end - first_tok) / 1e6 */
    ldr   x9, [sp, #1136 + SC_T_FIRST_TOK_NS]
    ldr   x10, [sp, #1136 + SC_T_START_NS]
    cmp   x9, x10
    b.le  .Lpipe_pf_done
    sub   x9, x9, x10
    LOAD_IMM32 x10, 1000000
    udiv  x9, x9, x10
    str   x9, [sp, #1208]
.Lpipe_pf_done:
    ldr   x9, [sp, #1136 + SC_T_FIRST_TOK_NS]
    cbz   x9, .Lpipe_dec_chk
    cmp   x20, x9
    b.le  .Lpipe_dec_chk
    sub   x20, x20, x9
    LOAD_IMM32 x9, 1000000
    udiv  x20, x20, x9
    str   x20, [sp, #1216]
.Lpipe_dec_chk:
    ldr   x9, [sp, #1216]
    cbnz  x9, .Lpipe_tps
    mov   x9, #1
    str   x9, [sp, #1216]             /* a zero divisor would fault the udiv below */
.Lpipe_tps:
    ldr   w9, [sp, #1264]
    sxtw  x9, w9
    mov   w10, #10000
    mul   x9, x9, x10
    ldr   x10, [sp, #1216]
    udiv  x9, x9, x10
    str   x9, [sp, #1224]             /* last_tps_x10 */

    mov   w10, #10
    udiv  x11, x9, x10                /* tps/10  */
    msub  x9, x11, x10, x9            /* tps%10  */

    /* str_gen_done has six conversions, so seven arguments: all seven fit in
     * x0-x6 and nothing goes on the stack. */
    adrp  x0, str_gen_done
    add   x0, x0, :lo12:str_gen_done
    ldr   w1, [sp, #1264]
    ldr   x2, [sp, #1216]
    ldr   w3, [sp, #1260]
    ldr   x4, [sp, #1208]
    mov   x5, x11
    mov   x6, x9
    bl    ai_printf

    cmp   w19, #-2
    b.ne  .Lpipe_chk_err
    LOAD_IMM32 w0, 0x00222A3A
    LOAD_IMM32 w1, 0x00AADDFF
    adrp  x2, str_gen_cancelled
    add   x2, x2, :lo12:str_gen_cancelled
    bl    fb_draw_hud_bar
    mov   w0, #0
    b     .Lpipe_ret
.Lpipe_chk_err:
    cmp   w19, #0
    b.gt  .Lpipe_extract

    LOAD_IMM32 w0, 0x008A1118
    LOAD_IMM32 w1, 0x00FFFFFF
    adrp  x2, str_gen_failed
    add   x2, x2, :lo12:str_gen_failed
    bl    fb_draw_hud_bar
    mov   w0, #0
    b     .Lpipe_ret

.Lpipe_extract:
    adrp  x0, g_gen_raw_buf
    add   x0, x0, :lo12:g_gen_raw_buf
    adrp  x1, g_uasm_buf
    add   x1, x1, :lo12:g_uasm_buf
    LOAD_IMM32 x2, UASM_BUF_SIZE
    bl    extract_uasm_clean

.Lpipe_loop_init:
    ldr   w9, [sp, #1236]             /* max_repairs */
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w8, [x8]
    cbz   w8, .Lpipe_eff_ok
    mov   w9, #6                      /* patch mode gets a fixed six attempts */
.Lpipe_eff_ok:
    str   w9, [sp, #1240]             /* eff_max_repairs */
    str   wzr, [sp, #1256]            /* attempt */
.Lpipe_loop:
    ldr   w9, [sp, #1256]
    ldr   w10, [sp, #1240]
    cmp   w9, w10
    b.gt  .Lpipe_false

    /* ok_hud at [sp,#800], three variants.  The number of arguments each one
     * needs comes from its format string, not from the x86 register shuffling:
     * str_ok_hud_rep has four conversions (args 4-7), str_ok_hud_gen two
     * (args 4-5), str_ok_hud_r3 none.  On x86 the r3 branch passes no extra
     * argument at all and the gen branch leaves rdx holding the div remainder,
     * which is exactly what its second conversion reads. */
    ldrb  w9, [sp, #1268]            /* had_repair */
    cbnz  w9, .Lpipe_hud_repaired
    ldr   x9, [sp, #1192]            /* initial_broken_uasm */
    cbnz  x9, .Lpipe_hud_r3

    ldr   x9, [sp, #1224]
    mov   w10, #10
    udiv  x11, x9, x10               /* tps/10 */
    msub  x9, x11, x10, x9           /* tps%10 */
    add   x0, sp, #800
    mov   w1, #180
    adrp  x2, str_ok_hud_gen
    add   x2, x2, :lo12:str_ok_hud_gen
    mov   x3, x11
    mov   x4, x9
    bl    zapp_snprintf
    b     .Lpipe_hud_ready
.Lpipe_hud_r3:
    add   x0, sp, #800
    mov   w1, #180
    adrp  x2, str_ok_hud_r3
    add   x2, x2, :lo12:str_ok_hud_r3
    bl    zapp_snprintf
    b     .Lpipe_hud_ready
.Lpipe_hud_repaired:
    ldr   x9, [sp, #1224]
    mov   w10, #10
    udiv  x11, x9, x10               /* tps/10 */
    msub  x9, x11, x10, x9           /* tps%10 */
    add   x0, sp, #800
    mov   w1, #180
    adrp  x2, str_ok_hud_rep
    add   x2, x2, :lo12:str_ok_hud_rep
    ldr   w3, [sp, #1252]            /* repair_attempt */
    ldr   w4, [sp, #1240]            /* eff_max_repairs */
    mov   x5, x11
    mov   x6, x9
    bl    zapp_snprintf

.Lpipe_hud_ready:
    ldrb  w9, [sp, #1269]            /* has_patch_err */
    cbz   w9, .Lpipe_run160

    add   x0, sp, #48                /* out */
    mov   w1, wzr
    LOAD_IMM32 x2, RO_SIZE
    bl    zapp_memset
    mov   w9, #RUN_ASM_ERR
    str   w9, [sp, #48 + RO_STATUS]
    add   x0, sp, #48 + RO_OBS
    mov   w1, #256
    adrp  x2, str_fmt_s
    add   x2, x2, :lo12:str_fmt_s
    add   x3, sp, #544               /* patch_err_obs */
    bl    zapp_snprintf
    add   x0, sp, #48 + RO_SHORT_HUD
    mov   w1, #180
    adrp  x2, str_patch_fmt_hud
    add   x2, x2, :lo12:str_patch_fmt_hud
    bl    zapp_snprintf
    strb  wzr, [sp, #1269]
    b     .Lpipe_chk_outcome

.Lpipe_run160:
    adrp  x0, g_uasm_buf
    add   x0, x0, :lo12:g_uasm_buf
    bl    zapp_strlen
    mov   x9, x0                     /* the length -- x0 is about to be reloaded */
    adrp  x0, g_uasm_buf
    add   x0, x0, :lo12:g_uasm_buf
    mov   x1, x9
    ldr   w2, [sp, #1232]            /* max_frames */
    add   x3, sp, #800               /* ok_hud */
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w4, [x8]
    add   x5, sp, #48                /* &out */
    bl    run160_monitored

.Lpipe_chk_outcome:
    ldr   w9, [sp, #48 + RO_STATUS]
    cmp   w9, #RUN_OK
    b.eq  .Lpipe_success
    cmp   w9, #RUN_ABORT
    b.eq  .Lpipe_success
    b     .Lpipe_faulted

.Lpipe_success:
    ldr   x9, [sp, #1224]
    mov   w10, #10
    udiv  x11, x9, x10               /* tps/10 */
    msub  x9, x11, x10, x9           /* tps%10 */

    /* str_telem_fmt has six conversions and zapp_snprintf already takes three
     * fixed arguments, so this is a nine-argument call: x0-x7 plus one stack
     * slot.  The x86 parked all six of its extra values on the stack because it
     * only has six argument registers; here four of them become x4-x7. */
    add   x0, sp, #992               /* telem[96] */
    mov   w1, #96
    adrp  x2, str_telem_fmt
    add   x2, x2, :lo12:str_telem_fmt
    ldr   w3, [sp, #1248]            /* total_gen_toks */
    mov   x4, x11
    mov   x5, x9
    ldr   w6, [sp, #1252]            /* repair_attempt */
    ldr   w7, [sp, #48 + RO_FRAMES]
    ldr   w9, [sp, #48 + RO_COLORS]
    str   x9, [sp]                   /* the 9th argument */
    bl    zapp_snprintf

    add   x0, sp, #992
    bl    ui_draw_controls_card

    ldr   x1, [sp, #1200]            /* test_tag */
    cbz   x1, .Lpipe_interactive

    ldr   x9, [sp, #1224]
    mov   w10, #10
    udiv  x11, x9, x10               /* tps/10 */
    msub  x9, x11, x10, x9           /* tps%10 */

    /* str_stage3_pass has eleven conversions: twelve arguments, so x0-x7 and
     * four stack slots.  Argument 2 is test_tag, which the x86 leaves in rsi
     * from the test three lines above and never reloads -- positional mapping
     * has to notice that or the first conversion reads garbage. */
    adrp  x0, str_stage3_pass
    add   x0, x0, :lo12:str_stage3_pass
    ldr   w2, [sp, #1252]            /* repair_attempt */
    ldr   w3, [sp, #48 + RO_FRAMES]
    ldr   w4, [sp, #48 + RO_NONBG]
    ldr   w5, [sp, #48 + RO_COLORS]
    ldr   w6, [sp, #1244]            /* total_prompt_toks */
    ldr   w7, [sp, #1248]            /* total_gen_toks */
    /* x11/x9 hold tps/10 and tps%10 from the divide above, so the two ms loads
     * must not reuse x9 or the twelfth argument would be a timestamp. */
    ldr   x12, [sp, #1208]
    str   x12, [sp]                  /* 9th: last_prefill_ms */
    ldr   x12, [sp, #1216]
    str   x12, [sp, #8]              /* 10th: last_decode_ms */
    str   x11, [sp, #16]             /* 11th: tps/10 */
    str   x9, [sp, #24]              /* 12th: tps%10 */
    bl    ai_printf

.Lpipe_interactive:
    ldr   w9, [sp, #1232]
    cbnz  w9, .Lpipe_true
    LOAD_IMM32 w0, 0x00123828
    LOAD_IMM32 w1, 0x0055FFAA
    adrp  x2, str_hud_exited
    add   x2, x2, :lo12:str_hud_exited
    bl    fb_draw_hud_bar

    adrp  x0, str_badge_exited
    add   x0, x0, :lo12:str_badge_exited
    LOAD_IMM32 w1, 0x002A486B
    LOAD_IMM32 w2, 0x001B2B44
    LOAD_IMM32 w3, 0x00AADDFF
    bl    ui_set_viewport_state

    LOAD_IMM32 w0, 0x0055FFAA
    bl    fb_console_set_fg
    adrp  x0, str_app_exited
    add   x0, x0, :lo12:str_app_exited
    ldr   w1, [sp, #48 + RO_FRAMES]
    bl    ai_printf

.Lpipe_true:
    mov   w0, #1
    b     .Lpipe_ret

.Lpipe_faulted:
    /* Red HUD and red viewport border, then the forensic text. */
    ldr   x9, [sp, #1240]
    str   x9, [sp]                   /* 7th argument: eff_max_repairs */
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w8, [x8]
    cbnz  w8, .Lpipe_flt_word_ok
    adrp  x4, str_word_repairing
    add   x4, x4, :lo12:str_word_repairing
    b     .Lpipe_flt_word
.Lpipe_flt_word_ok:
    adrp  x4, str_word_patching
    add   x4, x4, :lo12:str_word_patching
.Lpipe_flt_word:
    adrp  x0, g_hud_line
    add   x0, x0, :lo12:g_hud_line
    LOAD_IMM32 x1, HUD_LINE_SIZE
    adrp  x2, str_fault_hud_fmt
    add   x2, x2, :lo12:str_fault_hud_fmt
    add   x3, sp, #48 + RO_SHORT_HUD
    ldr   w5, [sp, #1256]
    add   w5, w5, #1                 /* attempt + 1 */
    ldr   w6, [sp, #1240]
    bl    zapp_snprintf

    LOAD_IMM32 w0, 0x009B111E
    LOAD_IMM32 w1, 0x00FFFFFF
    adrp  x2, g_hud_line
    add   x2, x2, :lo12:g_hud_line
    bl    fb_draw_hud_bar

    adrp  x0, str_badge_fault
    add   x0, x0, :lo12:str_badge_fault
    LOAD_IMM32 w1, 0x00FF3355
    LOAD_IMM32 w2, 0x009B111E
    LOAD_IMM32 w3, 0x00FFFFFF
    bl    ui_set_viewport_state

    adrp  x8, g_split_mode
    add   x8, x8, :lo12:g_split_mode
    ldr   w8, [x8]
    cbz   w8, .Lpipe_flt_log
    ldr   w9, [sp, #48 + RO_FRAMES]
    cbnz  w9, .Lpipe_flt_log
    mov   w0, #VIEW_X
    mov   w1, #VIEW_Y
    mov   w2, #VIEW_W
    mov   w3, #VIEW_H
    LOAD_IMM32 w4, 0x0018070B
    bl    fb_fill_rect

    mov   w0, #(VIEW_X + 140)
    mov   w1, #(VIEW_Y + 190)
    adrp  x2, str_vp_fault_1
    add   x2, x2, :lo12:str_vp_fault_1
    LOAD_IMM32 w3, 0x00FF5566
    LOAD_IMM32 w4, 0x0018070B
    mov   w5, #42
    bl    ui_draw_text

    mov   w0, #(VIEW_X + 48)
    mov   w1, #(VIEW_Y + 222)
    add   x2, sp, #48 + RO_SHORT_HUD
    LOAD_IMM32 w3, 0x00FFFFFF
    LOAD_IMM32 w4, 0x0018070B
    mov   w5, #68
    bl    ui_draw_text

    mov   w0, #(VIEW_X + 100)
    mov   w1, #(VIEW_Y + 258)
    adrp  x2, str_vp_fault_2
    add   x2, x2, :lo12:str_vp_fault_2
    LOAD_IMM32 w3, 0x00FFD166
    LOAD_IMM32 w4, 0x0018070B
    mov   w5, #52
    bl    ui_draw_text
.Lpipe_flt_log:
    LOAD_IMM32 w0, 0x00FF5566
    bl    fb_console_set_fg
    adrp  x0, str_fault_caught
    add   x0, x0, :lo12:str_fault_caught
    add   x1, sp, #48 + RO_OBS
    bl    ai_printf

    ldr   w9, [sp, #1256]            /* attempt */
    ldr   w10, [sp, #1240]           /* eff_max_repairs */
    cmp   w9, w10
    b.lt  .Lpipe_repair                /* signed: attempt < eff_max_repairs */

    /* Out of attempts.  str_rep_exhausted has three conversions, so the two
     * eff_max_repairs values at args 5 and 6 are both real. */
    adrp  x0, g_hud_line
    add   x0, x0, :lo12:g_hud_line
    LOAD_IMM32 x1, HUD_LINE_SIZE
    adrp  x2, str_rep_exhausted
    add   x2, x2, :lo12:str_rep_exhausted
    add   x3, sp, #48 + RO_SHORT_HUD
    ldr   w4, [sp, #1240]
    ldr   w5, [sp, #1240]
    bl    zapp_snprintf

    LOAD_IMM32 w0, 0x008A1118
    LOAD_IMM32 w1, 0x00FFFFFF
    adrp  x2, g_hud_line
    add   x2, x2, :lo12:g_hud_line
    bl    fb_draw_hud_bar

    ldr   x1, [sp, #1200]            /* test_tag */
    cbz   x1, .Lpipe_false
    adrp  x0, str_stage3_fail
    add   x0, x0, :lo12:str_stage3_fail
    ldr   w1, [sp, #1252]            /* repair_attempt */
    add   x2, sp, #48 + RO_OBS
    bl    ai_printf
    b     .Lpipe_false

.Lpipe_repair:
    ldr   w9, [sp, #1232]
    cbnz  w9, .Lpipe_no_pause
    LOAD_IMM32 w0, 900000            /* 900 ms; over 16 bits, so MOVZ+MOVK */
    bl    pit_delay_us               /* only when the caller asked for no frames */
.Lpipe_no_pause:
    ldr   w9, [sp, #1256]
    add   w9, w9, #1
    str   w9, [sp, #1252]            /* repair_attempt = attempt + 1 */
    mov   w9, #1
    strb  w9, [sp, #1268]            /* had_repair = true */

    ldr   x0, [sp, #1184]            /* task_prompt */
    adrp  x1, g_uasm_buf
    add   x1, x1, :lo12:g_uasm_buf
    add   x2, sp, #48 + RO_OBS
    adrp  x3, g_prompt_buf
    add   x3, x3, :lo12:g_prompt_buf
    LOAD_IMM32 x4, PROMPT_BUF_SIZE
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w5, [x8]
    bl    build_repair_prompt

    LOAD_IMM32 w0, 0x009B111E
    LOAD_IMM32 w1, 0x00FFFFFF
    adrp  x2, g_hud_line
    add   x2, x2, :lo12:g_hud_line
    bl    fb_draw_hud_bar

    LOAD_IMM32 w0, 0x00FFD166
    bl    fb_console_set_fg
    adrp  x0, str_hw_intercept
    add   x0, x0, :lo12:str_hw_intercept
    bl    ai_printf

    bl    zapp_smp_active_cpus
    mov   x9, x0                     /* active_cpus, arg 5 of the next call */
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w8, [x8]
    cbnz  w8, .Lpipe_hdr_patch
    adrp  x1, str_word_REPAIR
    add   x1, x1, :lo12:str_word_REPAIR
    b     .Lpipe_hdr_ok
.Lpipe_hdr_patch:
    adrp  x1, str_word_PATCH
    add   x1, x1, :lo12:str_word_PATCH
.Lpipe_hdr_ok:
    adrp  x0, str_ai_rep_hdr
    add   x0, x0, :lo12:str_ai_rep_hdr
    ldr   w2, [sp, #1252]
    ldr   w3, [sp, #1240]
    mov   w4, w9
    bl    ai_printf

    LOAD_IMM32 w0, 0x00A8FFCC
    bl    fb_console_set_fg

    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w8, [x8]
    cbnz  w8, .Lpipe_rl_patch
    adrp  x2, str_rlabel_repair
    add   x2, x2, :lo12:str_rlabel_repair
    b     .Lpipe_rl_ok
.Lpipe_rl_patch:
    adrp  x2, str_rlabel_patch
    add   x2, x2, :lo12:str_rlabel_patch
.Lpipe_rl_ok:
    add   x0, sp, #1088              /* rlabel[48] */
    mov   w1, #48
    ldr   w3, [sp, #1252]
    bl    zapp_snprintf

    add   x0, sp, #1136
    mov   w1, wzr
    LOAD_IMM32 x2, SC_SIZE
    bl    zapp_memset
    add   x9, sp, #1088
    str   x9, [sp, #1136 + SC_MODE_LABEL]
    LOAD_IMM32 w9, 0x009B111E
    str   w9, [sp, #1136 + SC_HUD_BG]
    LOAD_IMM32 w9, 0x00FFFFFF
    str   w9, [sp, #1136 + SC_HUD_FG]
    bl    timer_ns
    str   x0, [sp, #1136 + SC_T_START_NS]

    str   wzr, [sp, #1260]
    str   wzr, [sp, #1264]
    bl    ps2_flush_keys
    bl    zapp_smp_wake

    add   x9, sp, #1260
    str   x9, [sp]
    add   x9, sp, #1264
    str   x9, [sp, #8]
    adrp  x9, ai_stream_cb
    add   x9, x9, :lo12:ai_stream_cb
    str   x9, [sp, #16]
    adrp  x9, ai_prefill_cb
    add   x9, x9, :lo12:ai_prefill_cb
    str   x9, [sp, #24]
    add   x9, sp, #1136
    str   x9, [sp, #32]

    mov   w4, #2600
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w8, [x8]
    cbz   w8, .Lpipe_rmax_ok
    mov   w4, #384                   /* a patch is a few hundred bytes */
.Lpipe_rmax_ok:
    adrp  x0, g_llm
    add   x0, x0, :lo12:g_llm
    adrp  x1, g_prompt_buf
    add   x1, x1, :lo12:g_prompt_buf
    adrp  x2, g_gen_raw_buf
    add   x2, x2, :lo12:g_gen_raw_buf
    LOAD_IMM32 w3, GEN_RAW_BUF_SIZE
    mov   w5, #1
    ldr   x6, [sp]
    ldr   x7, [sp, #8]
    bl    zapp_llm_generate_raw
    mov   w19, w0                    /* olen */

    bl    zapp_smp_sleep
    bl    timer_ns
    mov   x20, x0                    /* t_end */

    ldr   w9, [sp, #1260]
    ldr   w10, [sp, #1244]
    add   w10, w10, w9
    str   w10, [sp, #1244]
    ldr   w9, [sp, #1264]
    ldr   w10, [sp, #1248]
    add   w10, w10, w9
    str   w10, [sp, #1248]

    ldr   x9, [sp, #1136 + SC_T_FIRST_TOK_NS]
    ldr   x10, [sp, #1136 + SC_T_START_NS]
    cmp   x9, x10
    b.le  .Lpipe_rpf_done
    sub   x9, x9, x10
    LOAD_IMM32 x10, 1000000
    udiv  x9, x9, x10
    str   x9, [sp, #1208]
.Lpipe_rpf_done:
    ldr   x9, [sp, #1136 + SC_T_FIRST_TOK_NS]
    cbz   x9, .Lpipe_rdec_chk
    cmp   x20, x9
    b.le  .Lpipe_rdec_chk
    sub   x20, x20, x9
    LOAD_IMM32 x9, 1000000
    udiv  x20, x20, x9
    str   x20, [sp, #1216]
.Lpipe_rdec_chk:
    ldr   x9, [sp, #1216]
    cbnz  x9, .Lpipe_rtps
    mov   x9, #1
    str   x9, [sp, #1216]
.Lpipe_rtps:
    ldr   w9, [sp, #1264]
    sxtw  x9, w9
    mov   w10, #10000
    mul   x9, x9, x10
    ldr   x10, [sp, #1216]
    udiv  x9, x9, x10
    str   x9, [sp, #1224]

    mov   w10, #10
    udiv  x11, x9, x10               /* tps/10 */
    msub  x9, x11, x10, x9           /* tps%10 */

    /* str_rep_done has nine conversions: ten arguments, so x0-x7 plus two stack
     * slots.  The x86 put arguments 7-10 on the stack; here 7 and 8 become x6/x7. */
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w8, [x8]
    cbnz  w8, .Lpipe_rd_patch
    adrp  x1, str_word_Repair
    add   x1, x1, :lo12:str_word_Repair
    b     .Lpipe_rd_ok
.Lpipe_rd_patch:
    adrp  x1, str_word_Patch
    add   x1, x1, :lo12:str_word_Patch
.Lpipe_rd_ok:
    adrp  x0, str_rep_done
    add   x0, x0, :lo12:str_rep_done
    ldr   w2, [sp, #1252]
    ldr   w3, [sp, #1240]
    ldr   w4, [sp, #1264]            /* gtok */
    ldr   x5, [sp, #1216]            /* last_decode_ms */
    ldr   w6, [sp, #1260]            /* ptok          -> x6, was stack arg 7 */
    ldr   x7, [sp, #1208]            /* last_prefill_ms -> x7, was stack arg 8 */
    str   x11, [sp]                  /* 9th: tps/10 */
    str   x9, [sp, #8]               /* 10th: tps%10 */
    bl    ai_printf

    cmp   w19, #-2
    b.ne  .Lpipe_rchk_err
    LOAD_IMM32 w0, 0x00222A3A
    LOAD_IMM32 w1, 0x00AADDFF
    adrp  x2, str_rep_cancelled
    add   x2, x2, :lo12:str_rep_cancelled
    bl    fb_draw_hud_bar
    b     .Lpipe_false
.Lpipe_rchk_err:
    cmp   w19, #0
    b.gt  .Lpipe_apply

    LOAD_IMM32 w0, 0x008A1118
    LOAD_IMM32 w1, 0x00FFFFFF
    adrp  x2, str_rep_failed
    add   x2, x2, :lo12:str_rep_failed
    bl    fb_draw_hud_bar
    b     .Lpipe_false

.Lpipe_apply:
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w8, [x8]
    cbnz  w8, .Lpipe_patch_apply
    adrp  x0, g_gen_raw_buf
    add   x0, x0, :lo12:g_gen_raw_buf
    bl    text_starts_with_patch
    cbnz  w0, .Lpipe_patch_apply
    b     .Lpipe_full_extract

.Lpipe_patch_apply:
    adrp  x0, g_uasm_buf
    add   x0, x0, :lo12:g_uasm_buf
    adrp  x1, g_gen_raw_buf
    add   x1, x1, :lo12:g_gen_raw_buf
    adrp  x2, g_patched_buf
    add   x2, x2, :lo12:g_patched_buf
    LOAD_IMM32 w3, PATCHED_BUF_SIZE
    bl    apply_uasm_patches
    cmp   w0, #0
    b.lt  .Lpipe_malformed

    mov   w19, w0                    /* plen */
    adrp  x0, g_uasm_buf
    add   x0, x0, :lo12:g_uasm_buf
    adrp  x1, g_patched_buf
    add   x1, x1, :lo12:g_patched_buf
    sxtw  x2, w19
    add   x2, x2, #1                 /* plen + 1: the NUL the patch did not write */
    bl    zapp_memcpy

    adrp  x0, str_patch_applied
    add   x0, x0, :lo12:str_patch_applied
    mov   w1, w19
    bl    ai_printf
    b     .Lpipe_next

.Lpipe_malformed:
    mov   w9, #1
    strb  w9, [sp, #1269]            /* has_patch_err */
    add   x0, sp, #544               /* patch_err_obs */
    mov   w1, #256
    adrp  x2, str_patch_err_obs
    add   x2, x2, :lo12:str_patch_err_obs
    bl    zapp_snprintf
    adrp  x0, str_patch_rejected
    add   x0, x0, :lo12:str_patch_rejected
    bl    ai_printf
    b     .Lpipe_next

.Lpipe_full_extract:
    adrp  x0, g_gen_raw_buf
    add   x0, x0, :lo12:g_gen_raw_buf
    adrp  x1, g_uasm_buf
    add   x1, x1, :lo12:g_uasm_buf
    LOAD_IMM32 x2, UASM_BUF_SIZE
    bl    extract_uasm_clean

.Lpipe_next:
    ldr   w9, [sp, #1256]
    add   w9, w9, #1
    str   w9, [sp, #1256]
    b     .Lpipe_loop

.Lpipe_false:
    mov   w0, wzr
.Lpipe_ret:
    ldr   x30, [sp, #1408]
    ldr   x29, [sp, #1400]
    ldr   x28, [sp, #1392]
    ldr   x27, [sp, #1384]
    ldr   x26, [sp, #1376]
    ldr   x25, [sp, #1368]
    ldr   x24, [sp, #1360]
    ldr   x23, [sp, #1352]
    ldr   x22, [sp, #1344]
    ldr   x21, [sp, #1336]
    ldr   x20, [sp, #1328]
    ldr   x19, [sp, #1320]
    add   sp, sp, #1424
    ret
    .size run_ai_pipeline, .-run_ai_pipeline
/* uint64_t find_safe_arena_512mb(uint64_t mod_start, uint64_t mod_end)
 *                                        x86 :2094, 118 source lines
 * x0=mod_start, x1=mod_end -> x0
 *
 * x86 role map: r12->x2 mmap_len, r13->x3 mmap_addr, r14->x4 best_high,
 *               r15->x5 best_low, rbx->x6 off
 *
 * A leaf: dep_census reports zero call targets, so there is no bl anywhere in the
 * body and nothing has to survive a call.  Every value therefore stays inside the
 * caller-saved window and the function needs no frame and no saves at all -- the
 * shape rmsnorm and hv_expf already have.  check_abi is satisfied because no
 * x19-x28 is written.
 *
 * On this port g_mb_magic is 0 (there is no multiboot handoff), so the mmap walk
 * below never runs here and the fallback is the only live path.  It is still
 * translated in full: the x86 path is the reference, and a function that is right
 * only on the path this target happens to take is not finished. */
    .globl find_safe_arena_512mb
    .type  find_safe_arena_512mb, @function
find_safe_arena_512mb:
    adrp  x8, g_mb_magic
    add   x8, x8, :lo12:g_mb_magic
    ldr   w8, [x8]
    LOAD_IMM32 w9, MB_BOOTLOADER_MAGIC
    cmp   w8, w9
    b.ne  .Lfa_fallback
    adrp  x8, g_mb_info
    add   x8, x8, :lo12:g_mb_info
    ldr   x8, [x8]
    cbz   x8, .Lfa_fallback

    ldr   w9, [x8]                    /* mbi[0] flags */
    tst   w9, #(1 << 6)               /* bit 6: a memory map is present */
    b.eq  .Lfa_fallback

    ldr   w2, [x8, #44]               /* mmap_len = mbi[11] */
    ldr   x3, [x8, #48]               /* mmap_addr = mbi[12], zero-extended */
    mov   x4, xzr                     /* best_high */
    mov   x5, xzr                     /* best_low */
    mov   x6, xzr                     /* off */
    LOAD_IMM32 x7, ARENA_NEED_BYTES   /* hoisted: the x86 reloads it per entry */

    /* ~0x1FFFFF, the 2 MiB alignment mask.  It does not fit an immediate and an
     * AND cannot take one at this width, so it is built once here. */
    LOAD_IMM32 x16, 0xFFE00000
    movk  x16, #0xFFFF, lsl #32

.Lfa_mmap_loop:
    add   w9, w6, #4
    cmp   x9, x2
    b.hs  .Lfa_mmap_done

    add   x9, x3, x6                  /* e = mmap_addr + off */
    ldr   w10, [x9]                   /* e->size */
    cmp   w10, #20
    b.lo  .Lfa_mmap_done              /* short entry: the map ends here */

    ldr   w11, [x9, #20]              /* e->type == 1, available */
    cmp   w11, #1
    b.ne  .Lfa_mmap_next
    ldr   x12, [x9, #12]              /* e->len */
    cmp   x12, x7
    b.lo  .Lfa_mmap_next              /* too small to hold the arena */

    ldr   x14, [x9, #4]               /* r0 = e->addr */
    add   x15, x14, x12               /* r1 = e->addr + e->len */
    /* MAX_MAPPED_PA is 12 GiB = 0x3_0000_0000, which does not fit 32 bits, so
     * LOAD_IMM32 would silently produce zero and clamp every r1 to nothing.
     * The probe caught it as "the model finds a candidate and the translation
     * does not" -- three cases, all in the walk. */
    movz  x13, #0x0000
    movk  x13, #0x0003, lsl #32
    cmp   x15, x13
    b.ls  .Lfa_r1_ok
    mov   x15, x13
.Lfa_r1_ok:
    LOAD_IMM32 x13, 0x22000000
    cmp   x14, x13
    b.hs  .Lfa_r0_clamped
    mov   x14, x13
.Lfa_r0_clamped:
    mvn   x13, x16                    /* 0x1FFFFF: ADD's immediate is 12 bits (#471) */
    add   x14, x14, x13
    and   x14, x14, x16               /* align r0 up to 2 MiB */

.Lfa_win_loop:
    add   x17, x14, x7
    cmp   x17, x15
    b.hi  .Lfa_mmap_next              /* not enough room left in this entry */

    /* Overlap test: (r0 < mod_end) && (mod_start < r0 + ARENA_NEED_BYTES) */
    cmp   x14, x1
    b.hs  .Lfa_no_overlap
    cmp   x0, x17
    b.hs  .Lfa_no_overlap

    /* Overlaps the module: jump past mod_end and try again, aligned up */
    mov   x14, x1
    mvn   x13, x16
    add   x14, x14, x13
    and   x14, x14, x16
    b     .Lfa_win_loop

.Lfa_no_overlap:
    movz  x13, #1, lsl #32            /* 4 GiB */
    cmp   x14, x13
    b.lo  .Lfa_cand_low
    cbnz  x4, .Lfa_mmap_next          /* one high candidate is enough */
    mov   x4, x14
    b     .Lfa_mmap_next
.Lfa_cand_low:
    cbnz  x5, .Lfa_mmap_next
    mov   x5, x14

.Lfa_mmap_next:
    add   w6, w10, w6                 /* off += e->size */
    add   w6, w6, #4
    b     .Lfa_mmap_loop

.Lfa_mmap_done:
    cbnz  x4, .Lfa_ret_high           /* a high candidate wins over a low one */
    cbnz  x5, .Lfa_ret_low
    b     .Lfa_fallback
.Lfa_ret_high:
    mov   x0, x4
    b     .Lfa_ret
.Lfa_ret_low:
    mov   x0, x5
    b     .Lfa_ret

.Lfa_fallback:
    movz  x13, #1, lsl #32
    /* Two traps in six lines.  The x86 loads rax with 4 GiB first and overwrites
     * it only on the other path, so branching first and assigning inside the
     * taken arm leaves x0 holding mod_start -- that is what the probe caught.
     * And x0 is the argument, so the compare has to happen BEFORE x0 is reused
     * as the result; assigning first makes the test compare the answer against
     * itself and always take the "not below" arm. */
    cmp   x0, x13                     /* the argument, while it is still one */
    mov   x0, x13                     /* the default answer: 4 GiB */
    b.hs  .Lfa_one_gib                /* mod_start >= 4 GiB: hand back 1 GiB */
    b     .Lfa_ret
.Lfa_one_gib:
    LOAD_IMM32 x0, 0x40000000
.Lfa_ret:                             /* the shared exit, also used by the
                                       * candidate returns above */
    ret
    .size find_safe_arena_512mb, .-find_safe_arena_512mb
/* void zapp_ai_print_menu(void)   x86 :2430, 36 source lines
 *
 * One controls card and seven console lines, gated on g_ai_ready.  Every call is
 * ai_printf(fmt) with no format arguments, so there is no positional remapping to
 * get wrong -- which is why this is 36 lines and needs no frame at all.  The x86
 * does `sub rsp, 8` / `add rsp, 8` around the body purely to keep 16-byte stack
 * alignment; A64 has no such requirement, so the frame disappears with it. */
    .globl zapp_ai_print_menu
    .type  zapp_ai_print_menu, @function
zapp_ai_print_menu:
    /* Nine bl's in a row and a ret at the end: x30 is technically not needed,
     * because every bl overwrites it and only the last one's target matters.
     * check_abi still flags it, and rightly so -- the chain is one inserted call
     * or one early return away from being wrong, and this file's convention is to
     * save.  The frame goes up before the g_ai_ready test so the early return
     * below can use the same exit. */
    stp   x29, x30, [sp, #-16]!
    mov   x29, sp
    adrp  x8, g_ai_ready
    add   x8, x8, :lo12:g_ai_ready
    ldrb  w8, [x8]
    cbz   w8, .Lpm_ret

    mov   w0, wzr
    bl    ui_draw_controls_card

    LOAD_IMM32 w0, 0x00FFD166
    bl    fb_console_set_fg
    adrp  x0, str_menu_hdr
    add   x0, x0, :lo12:str_menu_hdr
    bl    ai_printf

    LOAD_IMM32 w0, 0x00D8E2F0
    bl    fb_console_set_fg
    adrp  x0, str_menu_1
    add   x0, x0, :lo12:str_menu_1
    bl    ai_printf
    adrp  x0, str_menu_2
    add   x0, x0, :lo12:str_menu_2
    bl    ai_printf
    adrp  x0, str_menu_3
    add   x0, x0, :lo12:str_menu_3
    bl    ai_printf
    adrp  x0, str_menu_4
    add   x0, x0, :lo12:str_menu_4
    bl    ai_printf
    adrp  x0, str_menu_5
    add   x0, x0, :lo12:str_menu_5
    bl    ai_printf
    adrp  x0, str_menu_6
    add   x0, x0, :lo12:str_menu_6
    bl    ai_printf
    adrp  x0, str_menu_7
    add   x0, x0, :lo12:str_menu_7
    bl    ai_printf
.Lpm_ret:
    ldp   x29, x30, [sp], #16
    ret
    .size zapp_ai_print_menu, .-zapp_ai_print_menu
/* ============================================================================
 * void zapp_ai_init(void)  -- x86 src:2212, 218 source lines
 *
 * The last missing dependency of run_ai_pipeline, and the reason kernel.asm calls
 * it: this is what sets g_ai_ready and g_patch_mode, so without it the pipeline
 * would take its "AI not loaded" early-out forever.
 *
 * x86 role map: r12->x19 found_pa, r13->x20 found_sz, r14->x21 src_tag,
 *               rbx->x22 i (later active_cpus/quant_name), r15->x23 mods_cnt
 *               (later the nvdimm_probes pointer).
 *
 * Argument counts come from the format strings, per retro #518.  All six
 * printf-family calls fit inside x0-x7:
 *   str_ai_found      3 conv -> 4 args      str_ai_hud_ready 4 conv -> 7 args
 *   str_ai_arena      3 conv -> 5 args      str_ai_ready_msg 2 conv -> 4 args
 *   str_ai_cores_msg  2 conv -> 4 args      str_ai_patch_msg 0 conv -> 1 arg
 * so unlike run_ai_pipeline nothing needs a stack argument, and the x86's
 * `sub rsp, 16` -- which existed only to park the seventh argument -- vanishes.
 *
 * PHYS_DIRECT_BASE is 0x80_00000000, over 32 bits, so LOAD_IMM32 would silently
 * yield zero (fact #524); and it must survive calls while all five callee-saved
 * registers are already spoken for.  It lives in a frame slot and is reloaded at
 * each of its four uses.
 * ==========================================================================*/
    .globl zapp_ai_init
    .type  zapp_ai_init, @function
zapp_ai_init:
    sub   sp, sp, #96
    stp   x19, x20, [sp]
    stp   x21, x22, [sp, #16]
    stp   x23, x24, [sp, #32]
    stp   x29, x30, [sp, #48]
    mov   x29, sp

    /* m140: read the ARCH constant, don't hardcode x86's 512 GiB.  consts.inc
     * overrides PHYS_DIRECT_BASE to 0 for ARM64 (boot.S builds an identity
     * map); the old movz/movk baked in the x86 direct-map base, so the probe
     * computed base+probe = 0x8000000000+0x80000000 = 0x8080000000 (unmapped)
     * and zapp_strncmp panicked on it. */
    LOAD_IMM32 x9, PHYS_DIRECT_BASE
    str   x9, [sp, #72]

    bl    enable_avx2_cpu

    mov   x19, xzr                   /* found_pa */
    mov   x20, xzr                   /* found_sz */
    adrp  x21, str_src_none
    add   x21, x21, :lo12:str_src_none

    /* --- 1. multiboot1 modules --------------------------------------------- */
    adrp  x8, g_mb_magic
    add   x8, x8, :lo12:g_mb_magic
    ldr   w8, [x8]
    LOAD_IMM32 w9, MB_BOOTLOADER_MAGIC
    cmp   w8, w9
    b.ne  .Lai_probe_nvdimm
    adrp  x8, g_mb_info
    add   x8, x8, :lo12:g_mb_info
    ldr   x8, [x8]
    cbz   x8, .Lai_probe_nvdimm
    ldr   w9, [x8]
    tst   w9, #(1 << 3)              /* bit 3: a module list is present */
    b.eq  .Lai_probe_nvdimm

    ldr   w23, [x8, #20]             /* mods_cnt = mbi[5] */
    ldr   x22, [x8, #24]             /* mods   = mbi[6], zero-extended */
    str   wzr, [sp, #64]             /* i */

.Lai_mb_loop:
    ldr   w9, [sp, #64]
    cmp   w9, w23
    b.hs  .Lai_probe_nvdimm
    lsl   x9, x9, #4                 /* i * 16: Mb1Module is 16 bytes */
    ldr   w10, [x22, x9]             /* s */
    /* LDR's register-offset form has no immediate slot, so the +4 goes into the
     * base rather than the offset */
    add   x13, x22, x9
    ldr   w11, [x13, #4]             /* e */
    add   x12, x10, #4096
    cmp   x11, x12
    b.hs  .Lai_mb_next               /* e <= s + 4096 */
    movz  x12, #0x0000
    movk  x12, #0x0003, lsl #32      /* MAX_MAPPED_PA = 12 GiB */
    cmp   x11, x12
    b.hi  .Lai_mb_next

    ldr   x9, [sp, #72]
    add   x0, x9, x10
    adrp  x1, str_zapp_magic
    add   x1, x1, :lo12:str_zapp_magic
    mov   w2, #8
    bl    zapp_strncmp
    cmp   w0, #0
    b.ne  .Lai_mb_next

    mov   x19, x10                   /* found_pa = s */
    sub   x20, x11, x10              /* found_sz = e - s */
    adrp  x21, str_src_mb
    add   x21, x21, :lo12:str_src_mb
    b     .Lai_have_model

.Lai_mb_next:
    ldr   w9, [sp, #64]
    add   w9, w9, #1
    str   w9, [sp, #64]
    b     .Lai_mb_loop

    /* --- 2. NVDIMM probes --------------------------------------------------- */
.Lai_probe_nvdimm:
    cbnz  x19, .Lai_have_model
    mov   x22, xzr                   /* i */
    adrp  x23, nvdimm_probes
    add   x23, x23, :lo12:nvdimm_probes

.Lai_nv_loop:
    cmp   x22, #6
    b.ge  .Lai_have_model
    ldr   x10, [x23, x22, lsl #3]
    /* A probe above RAM_END is not "not a model", it is UNREADABLE, and the difference
     * costs a panic instead of a skip.  boot.S identity-maps 0..37 GiB as NormalWB, so
     * the access translates cleanly and then faults anyway: a page-table entry says
     * nothing about whether qemu put RAM behind it, and `-m 512M` puts 512 MiB at
     * 0x40000000 while all five probes sit at 4..8 GiB.  Load the probe before the
     * bound check -- reading the array is a .rodata access, always safe, whereas the
     * probe TARGET is not. */
    LOAD_IMM32 x9, RAM_END
    cmp   x10, x9
    b.hs  .Lai_nv_next
    ldr   x9, [sp, #72]
    add   x0, x9, x10                /* PHYS_DIRECT_BASE + probe */
    adrp  x1, str_zapp_magic
    add   x1, x1, :lo12:str_zapp_magic
    mov   w2, #8
    bl    zapp_strncmp
    cmp   w0, #0
    b.ne  .Lai_nv_next

    ldr   x9, [sp, #72]
    ldr   x10, [x23, x22, lsl #3]
    add   x9, x9, x10
    ldr   x9, [x9, #ZMH_TOTAL_USED]
    LOAD_IMM32 x10, 1000000
    cmp   x9, x10
    b.ls  .Lai_nv_next               /* a header that small is not a model */

    ldr   x10, [x23, x22, lsl #3]
    mov   x19, x10                   /* found_pa = the probe address */
    mov   x20, x9                    /* found_sz = total_used */
    adrp  x21, str_src_nvdimm
    add   x21, x21, :lo12:str_src_nvdimm
    b     .Lai_have_model
.Lai_nv_next:
    add   x22, x22, #1
    b     .Lai_nv_loop

    /* --- 3. no model at all ------------------------------------------------- */
.Lai_have_model:
    cbnz  x19, .Lai_store

    LOAD_IMM32 w0, 0x00AABBCC
    bl    fb_console_set_fg
    adrp  x0, str_ai_no_model
    add   x0, x0, :lo12:str_ai_no_model
    bl    ai_printf
    b     .Lai_ret

.Lai_store:
    adrp  x8, g_model_phys
    add   x8, x8, :lo12:g_model_phys
    str   x19, [x8]
    adrp  x8, g_model_size
    add   x8, x8, :lo12:g_model_size
    str   x20, [x8]

    mov   x0, x19
    add   x1, x19, x20
    bl    find_safe_arena_512mb
    adrp  x8, g_arena_phys
    add   x8, x8, :lo12:g_arena_phys
    str   x0, [x8]

    /* zapp_smp_init(PHYS_DIRECT_BASE + arena + AP_STACKS_OFF, ZAPP_MAX_CPUS) */
    ldr   x9, [sp, #72]
    ldr   x0, [x8]
    add   x0, x9, x0
    LOAD_IMM32 x9, AP_STACKS_OFF     /* 534773760, far past ADD's 12 bits */
    add   x0, x0, x9
    mov   w1, #ZAPP_MAX_CPUS
    bl    zapp_smp_init
    adrp  x8, g_smp_cpus
    add   x8, x8, :lo12:g_smp_cpus
    str   w0, [x8]

    LOAD_IMM32 w0, 0x0055FFAA
    bl    fb_console_set_fg

    /* str_ai_found: fmt, src_tag, model_phys, model MiB -- four arguments */
    adrp  x0, str_ai_found
    add   x0, x0, :lo12:str_ai_found
    mov   x1, x21
    adrp  x8, g_model_phys
    add   x8, x8, :lo12:g_model_phys
    ldr   x2, [x8]
    adrp  x8, g_model_size
    add   x8, x8, :lo12:g_model_size
    ldr   x3, [x8]
    lsr   x3, x3, #20
    bl    ai_printf

    bl    zapp_smp_active_cpus
    mov   x22, x0                    /* active_cpus: the next adrp pair clobbers x0 */
    adrp  x0, str_ai_arena
    add   x0, x0, :lo12:str_ai_arena
    adrp  x8, g_arena_phys
    add   x8, x8, :lo12:g_arena_phys
    ldr   x1, [x8]
    mov   w2, w22
    adrp  x8, g_smp_cpus
    add   x8, x8, :lo12:g_smp_cpus
    ldr   w3, [x8]
    bl    ai_printf

    /* zapp_llm_init(&g_llm, PA_TO_DIRECT(model), PA_TO_DIRECT(arena), dispatch) */
    adrp  x0, g_llm
    add   x0, x0, :lo12:g_llm
    ldr   x9, [sp, #72]
    adrp  x8, g_model_phys
    add   x8, x8, :lo12:g_model_phys
    ldr   x10, [x8]
    add   x1, x9, x10
    adrp  x8, g_arena_phys
    add   x8, x8, :lo12:g_arena_phys
    ldr   x10, [x8]
    add   x2, x9, x10
    adrp  x3, zapp_smp_dispatch
    add   x3, x3, :lo12:zapp_smp_dispatch
    bl    zapp_llm_init
    cbz   w0, .Lai_init_fail

.Lai_llm_ok:
    /* g_patch_mode = (hdr->flags & ZAPP_MODEL_PATCH) != 0 */
    adrp  x8, g_llm
    add   x8, x8, :lo12:g_llm
    ldr   x9, [x8, #ZLLM_HDR]
    ldr   w9, [x9, #ZMH_FLAGS]
    and   w9, w9, #ZAPP_MODEL_PATCH
    cset  w9, ne
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    strb  w9, [x8]

    adrp  x8, g_ai_ready
    add   x8, x8, :lo12:g_ai_ready
    strb  wzr, [x8]
    mov   w9, #1
    strb  w9, [x8]

    bl    ui_init_split_screen

    adrp  x0, g_llm
    add   x0, x0, :lo12:g_llm
    bl    zapp_llm_quant_name
    mov   x22, x0                    /* quant_name */
    bl    zapp_smp_active_cpus
    mov   x23, x0                    /* active_cpus */

    /* str_ai_hud_ready has four conversions and zapp_snprintf already takes three
     * fixed arguments: seven in all, which is exactly x0-x6. */
    adrp  x0, g_hud_line
    add   x0, x0, :lo12:g_hud_line
    LOAD_IMM32 w1, HUD_LINE_SIZE
    adrp  x2, str_ai_hud_ready
    add   x2, x2, :lo12:str_ai_hud_ready
    mov   x3, x22
    mov   w4, w23
    adrp  x8, g_smp_cpus
    add   x8, x8, :lo12:g_smp_cpus
    ldr   w5, [x8]
    adrp  x8, g_model_size
    add   x8, x8, :lo12:g_model_size
    ldr   x6, [x8]
    lsr   x6, x6, #20
    bl    zapp_snprintf

    LOAD_IMM32 w0, 0x00123828
    LOAD_IMM32 w1, 0x0055FFAA
    adrp  x2, g_hud_line
    add   x2, x2, :lo12:g_hud_line
    bl    fb_draw_hud_bar

    LOAD_IMM32 w0, 0x0055FFAA
    bl    fb_console_set_fg

    adrp  x0, str_ai_ready_msg
    add   x0, x0, :lo12:str_ai_ready_msg
    mov   x1, x22
    adrp  x8, g_model_size
    add   x8, x8, :lo12:g_model_size
    ldr   x2, [x8]
    lsr   x2, x2, #20
    bl    ai_printf

    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w8, [x8]
    cbz   w8, .Lai_no_patch_banner
    adrp  x0, str_ai_patch_msg
    add   x0, x0, :lo12:str_ai_patch_msg
    bl    ai_printf
.Lai_no_patch_banner:
    bl    zapp_smp_active_cpus
    mov   x22, x0
    adrp  x0, str_ai_cores_msg
    add   x0, x0, :lo12:str_ai_cores_msg
    mov   w1, w22
    adrp  x8, g_smp_cpus
    add   x8, x8, :lo12:g_smp_cpus
    ldr   w2, [x8]
    bl    ai_printf

    bl    zapp_ai_print_menu
    b     .Lai_ret

.Lai_init_fail:
    LOAD_IMM32 w0, 0x00FF5566
    bl    fb_console_set_fg
    adrp  x0, str_ai_init_fail
    add   x0, x0, :lo12:str_ai_init_fail
    bl    ai_printf

.Lai_ret:
    ldp   x29, x30, [sp, #48]
    ldp   x23, x24, [sp, #32]
    ldp   x21, x22, [sp, #16]
    ldp   x19, x20, [sp]
    add   sp, sp, #96
    ret
    .size zapp_ai_init, .-zapp_ai_init
/* ============================================================================
 * batch B7: the menu commands (SECTION 4 tail, x86 src:4110-4150).
 *
 * These are the four entry points the shell reaches for, and the reason
 * run_ai_pipeline was unreachable: nothing called it.  Two of the three below are
 * one-liners whose whole job is to fill in run_ai_pipeline's five arguments, so
 * they need no frame at all -- the tail-call form keeps x30 pointing at the real
 * caller, which is the one thing a tail call must not disturb.
 * ==========================================================================*/

/* const char *mandelbrot_preset_prompt(void)   x86 :4110
 *
 * A leaf with no calls, so it stays entirely in the caller-saved window: no frame,
 * no saves, and check_abi is satisfied because no x19-x28 is touched.  The x86
 * tests the ZAPP_MODEL_PATCH bit of the model header to decide whether the patch
 * mode can use the v2 prompt. */
    .globl mandelbrot_preset_prompt
    .type  mandelbrot_preset_prompt, @function
mandelbrot_preset_prompt:
    adrp  x8, g_ai_ready
    add   x8, x8, :lo12:g_ai_ready
    ldrb  w8, [x8]
    cbz   w8, .Lmp_v1
    adrp  x8, g_llm
    add   x8, x8, :lo12:g_llm
    ldr   x8, [x8, #ZLLM_HDR]
    ldr   w8, [x8, #ZMH_FLAGS]
    tst   w8, #ZAPP_MODEL_PATCH
    b.eq  .Lmp_v1
    adrp  x0, str_mandel_v2
    add   x0, x0, :lo12:str_mandel_v2
    ret
.Lmp_v1:
    adrp  x0, str_mandel_v1
    add   x0, x0, :lo12:str_mandel_v1
    ret
    .size mandelbrot_preset_prompt, .-mandelbrot_preset_prompt

/* void zapp_ai_cmd_repairtest(void)   x86 :4125
 *
 * A pure tail call.  run_ai_pipeline's ret therefore returns to *this* function's
 * caller, exactly as the x86's jmp does -- which only works because there is no
 * bl anywhere in the body and so nothing ever overwrites x30. */
    .globl zapp_ai_cmd_repairtest
    .type  zapp_ai_cmd_repairtest, @function
zapp_ai_cmd_repairtest:
    adrp  x0, DEMO_PF_OCEAN_PROMPT
    add   x0, x0, :lo12:DEMO_PF_OCEAN_PROMPT
    adrp  x1, DEMO_PF_OCEAN_UASM
    add   x1, x1, :lo12:DEMO_PF_OCEAN_UASM
    mov   w2, #60                     /* max_frames */
    mov   w3, #3                      /* max_repairs */
    adrp  x4, str_tag_repair
    add   x4, x4, :lo12:str_tag_repair
    b     run_ai_pipeline
    .size zapp_ai_cmd_repairtest, .-zapp_ai_cmd_repairtest

/* void zapp_ai_cmd_gentest(const char *opt_prompt)   x86 :4137
 *
 * One bl, then a tail call -- the awkward combination.  x30 has to survive the bl
 * (so a frame) and then be restored before the b (so the tail call still returns
 * to the right place).  Restoring after the branch would leave the frame on the
 * stack forever and return into it. */
    .globl zapp_ai_cmd_gentest
    .type  zapp_ai_cmd_gentest, @function
zapp_ai_cmd_gentest:
    stp   x29, x30, [sp, #-16]!
    mov   x29, sp
    cbz   x0, .Lgt_preset             /* NULL, or an empty string */
    ldrb  w9, [x0]
    cbnz  w9, .Lgt_launch
.Lgt_preset:
    bl    mandelbrot_preset_prompt    /* x0 already holds the chosen prompt */
.Lgt_launch:
    mov   x1, xzr                     /* no initial broken program */
    mov   w2, #60
    mov   w3, #3
    adrp  x4, str_tag_gen
    add   x4, x4, :lo12:str_tag_gen
    ldp   x29, x30, [sp], #16
    b     run_ai_pipeline
    .size zapp_ai_cmd_gentest, .-zapp_ai_cmd_gentest
/* ============================================================================
 * The three demo blobs zapp_ai_handle_line hands to run_ai_pipeline /
 * run160_program.  They live in x86 src/demos.asm, which is a module of its own
 * that nothing has ported yet, and they are built with incbin rather than db --
 * so extract_rodata.py, which scans for quoted strings, can never reach them.
 * gas has .incbin, so the port points at the very same source files instead of
 * transcribing binary data.
 *
 * The canary blob is a splice, not a copy: it replaces the guard-page address on
 * the first line of flappy_bird.uasm so the arena initializer faults.  The x86
 * computes the length with %strlen; the numbers below came from a program, not
 * from counting characters by hand:
 *
 *   "mov rbp,0x10100000"  18 bytes   <- the line being replaced
 *   "mov rbp,0x102FF000"  18 bytes   <- equal length, so this is an in-place swap
 *   incbin skip           19         <- 18 + the trailing 10
 * ==========================================================================*/
    .section .rodata
    .balign 8
    .globl demo160_arkanoid_src
demo160_arkanoid_src:
    .incbin "../apps160/arkanoid.uasm"
demo160_arkanoid_len = . - demo160_arkanoid_src

    .globl demo160_canary_broken_src
    .set canary_arena_init_len, 18
demo160_canary_broken_src:
    .ascii "mov rbp,0x102FF000"
    .byte 10
    .incbin "../apps160/flappy_bird.uasm", canary_arena_init_len + 1
    .byte 0

    .text

/* int zapp_ai_handle_line(const char *line)   x86 src:4156, 354 source lines
 * x0=line -> w0 (1 handled, 0 not)
 *
 * x86 role map: rbx->x19 the line pointer, r12->x20 the saved g_patch_mode.
 *
 * A twenty-branch command dispatcher.  Every branch is the same three steps --
 * compare the line against a command string, do the thing, jump to .handled --
 * so the whole function is repetition rather than logic, and the only places
 * worth reading closely are the ones that are not repetition: the whitespace
 * skip, the decimal parse in the threads branch, and the patchtest save/restore.
 *
 * Branch polarity is copied from the x86 (retro #525): the digit test uses ja so
 * it is unsigned, the threads count uses jl so it is signed. */
    .globl zapp_ai_handle_line
    .type  zapp_ai_handle_line, @function
zapp_ai_handle_line:
    sub   sp, sp, #48
    stp   x29, x30, [sp]
    stp   x19, x20, [sp, #16]
    mov   x29, sp
    mov   x19, x0

    /* Skip spaces and tabs, then treat an empty line as handled. */
.Lhl_skip_ws:
    ldrb  w9, [x19]
    cmp   w9, #' '
    b.eq  .Lhl_ws_inc
    cmp   w9, #9
    b.ne  .Lhl_chk_empty
.Lhl_ws_inc:
    add   x19, x19, #1
    b     .Lhl_skip_ws
.Lhl_chk_empty:
    cbz   w9, .Lhl_handled

    /* menu */
    mov   x0, x19
    adrp  x1, str_cmd_menu
    add   x1, x1, :lo12:str_cmd_menu
    bl    zapp_strcmp
    cmp   w0, #0
    b.ne  .Lhl_chk_threads
    bl    zapp_ai_print_menu
    b     .Lhl_handled

    /* threads [n] -- the only branch that parses a number */
.Lhl_chk_threads:
    mov   x0, x19
    adrp  x1, str_cmd_threads
    add   x1, x1, :lo12:str_cmd_threads
    mov   w2, #8
    bl    zapp_strncmp
    cmp   w0, #0
    b.ne  .Lhl_chk_pm
    mov   w20, wzr                    /* the accumulated count */
    add   x9, x19, #8
.Lhl_thr_loop:
    ldrb  w10, [x9]
    sub   w10, w10, #'0'
    cmp   w10, #9
    b.hi  .Lhl_thr_done               /* ja: not a digit, the number ends here */
    mov   w11, #10
    mul   w20, w20, w11
    add   w20, w20, w10
    add   x9, x9, #1
    b     .Lhl_thr_loop
.Lhl_thr_done:
    cmp   w20, #1
    b.lt  .Lhl_handled                /* jl: fewer than one worker is a no-op */
    mov   w0, w20
    bl    zapp_smp_set_active_cpus
    mov   w0, wzr
    bl    ui_draw_controls_card
    bl    zapp_smp_active_cpus
    mov   w20, w0
    adrp  x0, str_smp_workers
    add   x0, x0, :lo12:str_smp_workers
    mov   w1, w20
    adrp  x8, g_smp_cpus
    add   x8, x8, :lo12:g_smp_cpus
    ldr   w2, [x8]
    bl    ai_printf
    b     .Lhl_handled

    /* patchmode -- report which mode is active */
.Lhl_chk_pm:
    mov   x0, x19
    adrp  x1, str_cmd_patchmode
    add   x1, x1, :lo12:str_cmd_patchmode
    bl    zapp_strcmp
    cmp   w0, #0
    b.ne  .Lhl_chk_pm_on
    adrp  x1, str_pm_full_desc
    add   x1, x1, :lo12:str_pm_full_desc
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w8, [x8]
    cbz   w8, .Lhl_pm_pr
    adrp  x1, str_pm_patch_desc
    add   x1, x1, :lo12:str_pm_patch_desc
.Lhl_pm_pr:
    adrp  x0, str_pm_status
    add   x0, x0, :lo12:str_pm_status
    bl    ai_printf
    b     .Lhl_handled

.Lhl_chk_pm_on:
    mov   x0, x19
    adrp  x1, str_cmd_patchmode_on
    add   x1, x1, :lo12:str_cmd_patchmode_on
    bl    zapp_strcmp
    cmp   w0, #0
    b.ne  .Lhl_chk_pm_off
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    mov   w9, #1
    strb  w9, [x8]
    adrp  x0, str_pm_set_on
    add   x0, x0, :lo12:str_pm_set_on
    bl    ai_printf
    b     .Lhl_handled

.Lhl_chk_pm_off:
    mov   x0, x19
    adrp  x1, str_cmd_patchmode_off
    add   x1, x1, :lo12:str_cmd_patchmode_off
    bl    zapp_strcmp
    cmp   w0, #0
    b.ne  .Lhl_chk_patchtest
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    strb  wzr, [x8]
    adrp  x0, str_pm_set_off
    add   x0, x0, :lo12:str_pm_set_off
    bl    ai_printf
    b     .Lhl_handled

    /* patchtest -- force patch mode on for one pipeline run, then put it back */
.Lhl_chk_patchtest:
    mov   x0, x19
    adrp  x1, str_cmd_patchtest
    add   x1, x1, :lo12:str_cmd_patchtest
    bl    zapp_strcmp
    cmp   w0, #0
    b.ne  .Lhl_chk_rt1
    adrp  x8, g_patch_mode
    add   x8, x8, :lo12:g_patch_mode
    ldrb  w20, [x8]                   /* save the caller's mode */
    mov   w9, #1
    strb  w9, [x8]
    adrp  x0, DEMO_PF_OCEAN_PROMPT
    add   x0, x0, :lo12:DEMO_PF_OCEAN_PROMPT
    adrp  x1, DEMO_PF_OCEAN_UASM
    add   x1, x1, :lo12:DEMO_PF_OCEAN_UASM
    mov   w2, #60
    mov   w3, #6
    adrp  x4, str_tag_patch
    add   x4, x4, :lo12:str_tag_patch
    bl    run_ai_pipeline
    ldrb  w9, [x8]                    /* x8 still addresses g_patch_mode */
    strb  w20, [x8]
    b     .Lhl_handled

.Lhl_chk_rt1:
    mov   x0, x19
    adrp  x1, str_cmd_repairtest
    add   x1, x1, :lo12:str_cmd_repairtest
    bl    zapp_strcmp
    cmp   w0, #0
    b.ne  .Lhl_chk_rt2
    bl    zapp_ai_cmd_repairtest
    b     .Lhl_handled

.Lhl_chk_rt2:
    mov   x0, x19
    adrp  x1, str_cmd_repairtest2
    add   x1, x1, :lo12:str_cmd_repairtest2
    bl    zapp_strcmp
    cmp   w0, #0
    b.ne  .Lhl_chk_rt3
    adrp  x0, DEMO_PF_MANDEL_PROMPT
    add   x0, x0, :lo12:DEMO_PF_MANDEL_PROMPT
    adrp  x1, DEMO_PF_MANDEL_UASM
    add   x1, x1, :lo12:DEMO_PF_MANDEL_UASM
    mov   w2, #60
    mov   w3, #3
    adrp  x4, str_tag_repair
    add   x4, x4, :lo12:str_tag_repair
    bl    run_ai_pipeline
    b     .Lhl_handled

.Lhl_chk_rt3:
    mov   x0, x19
    adrp  x1, str_cmd_repairtest3
    add   x1, x1, :lo12:str_cmd_repairtest3
    bl    zapp_strcmp
    cmp   w0, #0
    b.ne  .Lhl_chk_rt5
    adrp  x0, DEMO_UD_MATRIX_PROMPT
    add   x0, x0, :lo12:DEMO_UD_MATRIX_PROMPT
    adrp  x1, DEMO_UD_MATRIX_UASM
    add   x1, x1, :lo12:DEMO_UD_MATRIX_UASM
    mov   w2, #60
    mov   w3, #3
    adrp  x4, str_tag_repair
    add   x4, x4, :lo12:str_tag_repair
    bl    run_ai_pipeline
    b     .Lhl_handled

.Lhl_chk_rt5:
    mov   x0, x19
    adrp  x1, str_cmd_repairtest5
    add   x1, x1, :lo12:str_cmd_repairtest5
    bl    zapp_strcmp
    cmp   w0, #0
    b.ne  .Lhl_chk_gt
    adrp  x0, DEMO_PF_CANARY_PROMPT
    add   x0, x0, :lo12:DEMO_PF_CANARY_PROMPT
    adrp  x1, demo160_canary_broken_src
    add   x1, x1, :lo12:demo160_canary_broken_src
    mov   w2, #60
    mov   w3, #3
    adrp  x4, str_tag_repair
    add   x4, x4, :lo12:str_tag_repair
    bl    run_ai_pipeline
    b     .Lhl_handled

.Lhl_chk_gt:
    mov   x0, x19
    adrp  x1, str_cmd_gentest
    add   x1, x1, :lo12:str_cmd_gentest
    bl    zapp_strcmp
    cmp   w0, #0
    b.ne  .Lhl_chk_gt_arg
    mov   w0, wzr
    bl    zapp_ai_cmd_gentest
    b     .Lhl_handled

    /* "gentest <prompt>" -- the argument starts eight bytes in */
.Lhl_chk_gt_arg:
    mov   x0, x19
    adrp  x1, str_cmd_gentest_sp
    add   x1, x1, :lo12:str_cmd_gentest_sp
    mov   w2, #8
    bl    zapp_strncmp
    cmp   w0, #0
    b.ne  .Lhl_chk_p1
    add   x0, x19, #8
    bl    zapp_ai_cmd_gentest
    b     .Lhl_handled

.Lhl_chk_p1:
    mov   x0, x19
    adrp  x1, str_cmd_1
    add   x1, x1, :lo12:str_cmd_1
    bl    zapp_strcmp
    b.eq  .Lhl_run_p1
    mov   x0, x19
    adrp  x1, str_cmd_demo_pf
    add   x1, x1, :lo12:str_cmd_demo_pf
    bl    zapp_strcmp
    b.ne  .Lhl_chk_p2
.Lhl_run_p1:
    adrp  x0, DEMO_PF_OCEAN_PROMPT
    add   x0, x0, :lo12:DEMO_PF_OCEAN_PROMPT
    adrp  x1, DEMO_PF_OCEAN_UASM
    add   x1, x1, :lo12:DEMO_PF_OCEAN_UASM
    mov   w2, wzr
    mov   w3, #3
    mov   w4, wzr
    bl    run_ai_pipeline
    b     .Lhl_handled

.Lhl_chk_p2:
    mov   x0, x19
    adrp  x1, str_cmd_2
    add   x1, x1, :lo12:str_cmd_2
    bl    zapp_strcmp
    b.eq  .Lhl_run_p2
    mov   x0, x19
    adrp  x1, str_cmd_demo_mandel
    add   x1, x1, :lo12:str_cmd_demo_mandel
    bl    zapp_strcmp
    b.ne  .Lhl_chk_p3
.Lhl_run_p2:
    adrp  x0, DEMO_PF_MANDEL_PROMPT
    add   x0, x0, :lo12:DEMO_PF_MANDEL_PROMPT
    adrp  x1, DEMO_PF_MANDEL_UASM
    add   x1, x1, :lo12:DEMO_PF_MANDEL_UASM
    mov   w2, wzr
    mov   w3, #3
    mov   w4, wzr
    bl    run_ai_pipeline
    b     .Lhl_handled

.Lhl_chk_p3:
    mov   x0, x19
    adrp  x1, str_cmd_3
    add   x1, x1, :lo12:str_cmd_3
    bl    zapp_strcmp
    b.eq  .Lhl_run_p3
    mov   x0, x19
    adrp  x1, str_cmd_demo_ud
    add   x1, x1, :lo12:str_cmd_demo_ud
    bl    zapp_strcmp
    b.ne  .Lhl_chk_p4
.Lhl_run_p3:
    adrp  x0, DEMO_UD_MATRIX_PROMPT
    add   x0, x0, :lo12:DEMO_UD_MATRIX_PROMPT
    adrp  x1, DEMO_UD_MATRIX_UASM
    add   x1, x1, :lo12:DEMO_UD_MATRIX_UASM
    mov   w2, wzr
    mov   w3, #3
    mov   w4, wzr
    bl    run_ai_pipeline
    b     .Lhl_handled

    /* "4" picks the prompt at run time, so it is the one numeric branch that is
     * not a fixed blob */
.Lhl_chk_p4:
    mov   x0, x19
    adrp  x1, str_cmd_4
    add   x1, x1, :lo12:str_cmd_4
    bl    zapp_strcmp
    b.ne  .Lhl_chk_p5
    bl    mandelbrot_preset_prompt
    mov   w1, wzr
    mov   w2, wzr
    mov   w3, #3
    mov   w4, wzr
    bl    run_ai_pipeline
    b     .Lhl_handled

.Lhl_chk_p5:
    mov   x0, x19
    adrp  x1, str_cmd_5
    add   x1, x1, :lo12:str_cmd_5
    bl    zapp_strcmp
    b.ne  .Lhl_chk_p6
    adrp  x0, DEMO_PF_CANARY_PROMPT
    add   x0, x0, :lo12:DEMO_PF_CANARY_PROMPT
    adrp  x1, demo160_canary_broken_src
    add   x1, x1, :lo12:demo160_canary_broken_src
    mov   w2, wzr
    mov   w3, #3
    mov   w4, wzr
    bl    run_ai_pipeline
    b     .Lhl_handled

.Lhl_chk_p6:
    mov   x0, x19
    adrp  x1, str_cmd_6
    add   x1, x1, :lo12:str_cmd_6
    bl    zapp_strcmp
    b.ne  .Lhl_chk_p7
    adrp  x0, str_snow_prompt
    add   x0, x0, :lo12:str_snow_prompt
    mov   w1, wzr
    mov   w2, wzr
    mov   w3, #3
    mov   w4, wzr
    bl    run_ai_pipeline
    b     .Lhl_handled

    /* "7" is the only branch that runs a 160x120 app instead of the AI pipeline */
.Lhl_chk_p7:
    mov   x0, x19
    adrp  x1, str_cmd_7
    add   x1, x1, :lo12:str_cmd_7
    bl    zapp_strcmp
    b.ne  .Lhl_chk_ai_prefix
    adrp  x0, str_badge_arkanoid
    add   x0, x0, :lo12:str_badge_arkanoid
    LOAD_IMM32 w1, 0x0038EF7D
    LOAD_IMM32 w2, 0x00123828
    LOAD_IMM32 w3, 0x0055FFAA
    bl    ui_set_viewport_state

    adrp  x0, demo160_arkanoid_src
    add   x0, x0, :lo12:demo160_arkanoid_src
    adrp  x8, demo160_arkanoid_len
    add   x8, x8, :lo12:demo160_arkanoid_len
    ldr   w1, [x8]
    mov   w2, wzr
    adrp  x3, str_name_arkanoid160
    add   x3, x3, :lo12:str_name_arkanoid160
    bl    run160_program

    adrp  x0, str_badge_exited
    add   x0, x0, :lo12:str_badge_exited
    LOAD_IMM32 w1, 0x002A486B
    LOAD_IMM32 w2, 0x001B2B44
    LOAD_IMM32 w3, 0x00AADDFF
    bl    ui_set_viewport_state
    b     .Lhl_handled

    /* "ai <prompt>" -- the argument starts three bytes in */
.Lhl_chk_ai_prefix:
    mov   x0, x19
    adrp  x1, str_cmd_ai_sp
    add   x1, x1, :lo12:str_cmd_ai_sp
    mov   w2, #3
    bl    zapp_strncmp
    cmp   w0, #0
    b.ne  .Lhl_chk_free_text
    add   x0, x19, #3
    mov   w1, wzr
    mov   w2, wzr
    mov   w3, #3
    mov   w4, wzr
    bl    run_ai_pipeline
    b     .Lhl_handled

    /* Anything else is a free-form prompt, but only once the model is loaded */
.Lhl_chk_free_text:
    adrp  x8, g_ai_ready
    add   x8, x8, :lo12:g_ai_ready
    ldrb  w8, [x8]
    cbz   w8, .Lhl_not_handled
    mov   x0, x19
    mov   w1, wzr
    mov   w2, wzr
    mov   w3, #3
    mov   w4, wzr
    bl    run_ai_pipeline

.Lhl_handled:
    mov   w0, #1
    b     .Lhl_ret
.Lhl_not_handled:
    mov   w0, wzr
.Lhl_ret:
    ldp   x19, x20, [sp, #16]
    ldp   x29, x30, [sp]
    add   sp, sp, #48
    ret
    .size zapp_ai_handle_line, .-zapp_ai_handle_line
