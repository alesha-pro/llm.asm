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
