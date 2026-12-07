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
 * candidate (the objective's "Pi4 加速" pass), not part of the lift.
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
    sub   sp, sp, #144
    stp   x19, x20, [sp, #64]
    stp   x21, x22, [sp, #80]
    stp   x23, x24, [sp, #96]
    stp   x25, x26, [sp, #112]
    stp   x27, x28, [sp, #128]
    str   x30, [sp, #136]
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
    ldr   x30, [sp, #136]
    add   sp, sp, #144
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
