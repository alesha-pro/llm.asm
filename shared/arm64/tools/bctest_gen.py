#!/usr/bin/env python3
"""Extract the arm64 leaf functions under test from 06-zero-app-os/arm64/zapp_llm.S.

The point of extracting instead of copying is that the test cannot drift from what ships:
the bytes compiled here are the bytes in the module, taken at run time.

  python3 bctest_gen.py [out.S]            # default: all leaves, no mutation
  BC_MUT=<name> python3 bctest_gen.py      # plant one bug in the *extracted copy*

A mutation anchor must occur exactly `count` times (see the 4th field of MUTS): a stale
pattern is an error, never a silent no-op, otherwise "mutation survived" would be
indistinguishable from "mutation was not applied at all".
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ASM = os.path.join(ROOT, "06-zero-app-os", "arm64", "zapp_llm.S")

DEFAULT_FNS = ["bpe_lookup_merge", "bpe_encode_chunk", "has_closing_fence",
               "z_is_letter_al", "z_is_space_al", "z_tolower_al",
               "zapp_llm_decode_piece", "llm_memcpy", "bpe_encode_nondigit_span",
               "bpe_encode_text", "llm_strlen", "llm_strncmp",
               "apply_rope_head_avx2", "zapp_llm_tokenize_raw", "hv_expf", "rmsnorm", "micro_4x24", "micro_4x16", "micro_4x8", "gemm_4rows_blk", "dequant_8blocks_q8_0_avx2", "prefill_attn_worker", "prefill_matmul_worker", "prefill_gate_up_pack_worker"]

# name: (anchor, replacement, what is broken, expected number of anchor occurrences)
MUTS = {
    "signed_rank":   ("    b.hs    .Lbc_scan_next", "    b.ge    .Lbc_scan_next",
                      "rank compared signed -> the 0xFFFFFFFF sentinel looks smallest", 1),
    "no_rescan":     ("    b       .Lbc_outer", "    b       .Lbc_emit",
                      "buffer shifts but the scan never restarts", 1),
    "clamp64":       ("    mov     w22, #128", "    mov     w22, #64",
                      "buf cap lowered: the 200-byte case must notice", 1),
    "no_clamp":      ("    mov     w7, w21", "    nop",
                      "max_out ignored: emitted becomes n", 1),
    "fence_nowindow": ("    sub     w3, w1, #32", "    mov     w3, wzr",
                       "the last-32-bytes window is dropped: a fence in an old prefix of a "
                       "long buffer would still count", 1),
    "letter_narrow":  ("    and     w0, w0, #0xff\n    cmp     w0, #0x80",
                       "    cmp     w0, #0x80",
                       "byte predicate stops narrowing w0: the source compares al, so "
                       "caller garbage in the upper bits must be ignored", 1),
    "space_narrow":   ("    and     w0, w0, #0xff\n    cmp     w0, #0x20",
                       "    cmp     w0, #0x20",
                       "space predicate stops narrowing: 0x120 must still read as space", 1),
    "dp_no_clamp":   ("    csel    w13, w2, w13, gt", "    mov     w13, w13",
                      "vocab copy is not clamped to max_len-1: the truncation case and the "
                      "caller's buffer both notice", 1),
    "nd_no_lastnl":  ("    b.lt    .Lnd_sp_nonl", "    b       .Lnd_sp_nonl",
                      "the space run ignores the last CR/LF: a paragraph break would not "
                      "split the chunk", 1),
    "nd_cap61":      ("    cmp     w7, #60", "    cmp     w7, #61",
                      "all three 60-byte run caps relaxed: the 61-x case must notice", 3),
    "nd_punct57":    ("    cmp     w7, #56", "    cmp     w7, #57",
                      "the punctuation run cap is relaxed: the 60-bang case must notice", 1),
    "nd_apos3_len":  ("    add     w22, w22, #3", "    add     w22, w22, #2",
                      "'re/'ve/'ll advanced by two instead of three: the merged chunk would "
                      "be split in the middle", 1),
    "te_think_id":   ("    ldr     w8, [x8, #HDR_THINK_START_ID]", "    mov     w8, wzr",
                      "the special token id is read from the wrong place", 1),
    "te_digit_cap":  ("    cmp     w7, #3", "    cmp     w7, #4",
                      "the digit run cap is 4 instead of 3: 1234 collapses into one chunk", 1),
    "te_nd_terminator": ("    b.ls    .Lte_nd_emit", "    b.ls    .Lte_nd_inc",
                      "a digit no longer closes the non-digit span", 1),
    "rope_even_odd": ("    fmul    v6.2s, v1.2s, v2.2s", "    fmul    v6.2s, v0.2s, v2.2s",
                      "the even-position output uses even_x instead of odd_x: the pair is "
                      "never exchanged", 1),
    "rope_odd_src":  ("    fmul    v7.2s, v0.2s, v3.2s", "    fmul    v7.2s, v1.2s, v3.2s",
                      "the odd-position output starts from odd_x instead of even_x", 1),
    "rope_stride":   ("    add     x5, x5, #16", "    add     x5, x5, #32",
                      "the walk advances 32 bytes per 16-byte block: every other block of a "
                      "128-float head is left untouched", 1),
    "tz_no_bos":     ("    str     w9, [x2]", "    str     wzr, [x2]",
                      "the BOS slot is written with zero instead of the header's id", 1),
    "tz_no_count":   ("    add     w0, w0, #1", "    nop",
                      "the BOS token is not counted in the return value", 1),
    "tz_ready":      ("    cbz     w8, .Ltz_zero", "    cbnz    w8, .Ltz_zero",
                      "the ready gate is inverted", 1),
    "he_no_underflow": ("    b.mi    .Lhe_zero", "    nop",
                      "the x < -88 gate is gone: a very negative x returns a subnormal "
                      "instead of 0", 1),
    "he_no_clamp_hi": ("    fmin    s0, s0, s2", "    nop",
                      "the +88 clamp is gone: x = 100 overflows to infinity instead of "
                      "saturating at e^88", 1),
    "he_round":      ("    fcvtzs  w8, d1", "    fcvtas  w8, d1",
                      "k is rounded instead of truncated: x = 0.4 picks the wrong "
                      "exponent", 1),
    "he_k_bias":     ("    add     x8, x8, #1023", "    add     x8, x8, #1024",
                      "the biased exponent is off by one: every result is scaled by 2", 1),
    "he_sign":       ("    b.ge    .Lhe_pos", "    b.lt    .Lhe_pos",
                      "the sign test for the +-0.5 rounding nudge is inverted", 1),
    "he_fcmp_const": ("    fcmp    s0, s1", "    fcmp    s0, s2",
                      "the underflow gate compares against +88 instead of -88", 1),
    "rn_acc_swap":   ("    fmla    v16.4s, v0.4s, v0.4s", "    fmla    v18.4s, v0.4s, v0.4s",
                      "the first two accumulator groups trade places: the per-lane addition "
                      "order no longer matches the x86's ymm1/ymm2 split", 1),
    "rn_fold_pair":  ("    faddp   v0.4s, v0.4s, v0.4s", "    fadd    v0.4s, v0.4s, v0.4s",
                      "the horizontal sum loses its pairwise structure (t0+t1)+(t2+t3)", 1),
    "rn_no_eps":     ("    fadd    s0, s0, s4", "    fadd    s0, s0, s0",
                      "eps is never added: the mean is doubled instead", 1),
    "rn_div_swap":   ("    fdiv    s0, s0, s2", "    fdiv    s0, s2, s0",
                      "mean(x^2) becomes n/sum(x^2)", 1),
    "rn_no_sqrt":    ("    fsqrt   s0, s0", "    nop",
                      "the sqrt is dropped: inv becomes 1/(mean+eps)", 1),
    # NOTE: an earlier rn_scale_order swapped the *operands* of one fmul, and FMUL is
    # commutative in IEEE-754, so it could never be caught.  The multiply ORDER
    # ((x*inv)*w, not (x*w)*inv) is pinned by the model instead: measured, the two orders
    # differ in 71268/200000 random pairs, and the model uses the source's order and
    # matches bit-exactly.  These two mutations pin the lane-group wiring instead.
    "rn_scale_w_group":("    fmul    v0.4s, v0.4s, v16.4s", "    fmul    v0.4s, v0.4s, v17.4s",
                      "output group 0 is scaled by weight group 1: the x/w/out lane groups "
                      "no longer line up", 1),
    "rn_inv_lane":   ("    dup     v24.4s, v2.s[0]", "    dup     v24.4s, v3.s[0]",
                      "the broadcast takes a stale fold intermediate instead of inv", 1),
    "mk24_acc_zero": ("    ldr     q6, [x2, #384]", "    movi    v6.4s, #0",
                      "row 1's first accumulator starts at zero instead of loading the "
                      "tile: caught only by a non-zero pre-fill (retro #451)", 1),
    "mk_row_stride": ("    add     x5, x0, #1024", "    add     x5, x0, #1028",
                      "the W row stride is off by one float; the anchor is shared by all "
                      "three micro-kernels, so this must break every tile width", 3),
    "mk24_xwalk":    ("    ldr     q9, [x1], #16", "    ldr     q9, [x1], #32",
                      "the X walk advances 32 bytes instead of 16, desynchronising the "
                      "post-index pointer", 1),
    "mk24_store":    ("    str     q20, [x2, #768]", "    str     q20, [x2, #784]",
                      "row 2's first accumulator is stored one lane group late", 1),
    "mk16_acc_zero": ("    ldr     q16, [x2, #768]", "    movi    v16.4s, #0",
                      "micro_4x16 row 2 starts at zero instead of loading the tile", 1),
    "mk16_xwalk":    ("    ldr     q25, [x1], #16", "    ldr     q25, [x1], #32",
                      "micro_4x16 X walk desynchronised", 1),
    "mk8_acc_zero":  ("    ldr     q2, [x2, #384]", "    movi    v2.4s, #0",
                      "micro_4x8 row 1 starts at zero instead of loading the tile", 1),
    "g4_row_stride": ("    add     x1, x20, #1024", "    add     x1, x20, #1028",
                      "row 1's float destination is one lane group off", 1),
    "g4_tile_thresh":("    cmp     x3, #24", "    cmp     x3, #32",
                      "the 24-column tile threshold moves: a 24-column remainder falls "
                      "through to the 8-column path", 1),
    "g4_b0_step":    ("    add     x21, x21, #24", "    add     x21, x21, #16",
                      "the tile walk advances 16 columns after a 24-column tile", 1),
    "g4_xpack_shift":("    lsl     x1, x21, #10", "    lsl     x1, x21, #12",
                      "the per-column X stride is 4x too large", 1),
    "g4_cbuf_shift": ("    lsl     x2, x21, #2", "    lsl     x2, x21, #4",
                      "the tile pointer advances 4x too fast across columns", 1),
    "paw_idx_stride":("    add     x20, x20, x21", "    add     x20, x20, #1",
                      "the worker walks every slot instead of striding by nthreads", 1),
    "paw_kvh_swap":  ("    lsr     w24, w20, #1", "    and     w24, w20, #1",
                      "b and kvh are decoded from the wrong bit of the slot index", 1),
    "paw_t1":        ("    add     w4, w23, #1", "    mov     w4, w23",
                      "the causal attention window ends at pos instead of pos+1", 1),
    "paw_rope_count":("    cmp     x3, #8", "    cmp     x3, #4",
                      "only half the query heads of a KV group get RoPE", 1),
    "paw_koff":      ("    lsl     x8, x8, #8", "    lsl     x8, x8, #9",
                      "the per-KV-head byte stride is doubled", 1),
    "paw_slot":      ("    mov     x5, sp", "    mov     x5, x26",
                      "flash attention is handed the q_group as its partial slot", 1),
    # Two-line anchor: `lsr w8, w8, #3` alone now matches four functions in the
    # extracted file (the pgu worker joined DEFAULT_FNS in round 99), so the PMM_ROWS
    # load above it is what makes this unique to prefill_matmul_worker.
    "pmw_groups":    ("    ldr     w8, [x19, #PMM_ROWS]\n    lsr     w8, w8, #3",
                      "    ldr     w8, [x19, #PMM_ROWS]\n    lsr     w8, w8, #2",
                      "the group count is ROWS>>2 instead of ROWS>>3", 1),
    "pmw_zc_rows":   ("    mov     w10, #8", "    mov     w10, #4",
                      "only half the cbuf rows are zeroed, so rows 4-7 accumulate on "
                      "whatever the previous group left", 1),
    "pmw_blk_step":  ("    add     x27, x27, #1", "    add     x27, x27, #2",
                      "the block loop skips every other X-pack block", 1),
    # Two lines again: the pgu worker (round 99) advances x25 the same way, but it
    # advances the x-pack through x27 while matmul uses x26, so the pair is unique.
    "pmw_wadv":      ("    add     x25, x25, #(8 * BLOCK_Q8_0_SIZE)\n    add     x26, x26, x23",
                      "    add     x25, x25, #(4 * BLOCK_Q8_0_SIZE)\n    add     x26, x26, x23",
                      "the weight pointer advances by one half-block per iteration", 1),
    "pmw_res_inv":   ("    cbnz    w8, .pm_st_add", "    cbz     w8, .pm_st_add",
                      "the residual test is inverted: set mode adds, add mode overwrites", 1),
    "pmw_out_base":  ("    lsl     x11, x20, #5", "    lsl     x11, x20, #3",
                      "the output group base is a quarter of the row group it should be", 1),
    "pgu_nr_cap":    ("    mov     w8, #24", "    mov     w8, #16",
                      "the tile width is capped at 16 instead of 24", 1),
    "pgu_clamp_hi":  ("    fmin    v0.4s, v0.4s, v17.4s", "    fmin    v0.4s, v0.4s, v18.4s",
                      "the exp upper clamp uses inv_ln2 instead of +88", 1),
    "pgu_round":     ("    frintn  v1.4s, v1.4s", "    frintz  v1.4s, v1.4s",
                      "k is truncated instead of rounded to nearest-even", 1),
    "pgu_mask_inv":  ("    cmgt    v6.4s, v6.4s, v28.4s", "    cmge    v6.4s, v6.4s, v28.4s",
                      "the pad mask keeps one lane too many", 1),
    "pgu_silu_div":  ("    fdiv    v0.4s, v4.4s, v0.4s", "    fdiv    v0.4s, v0.4s, v4.4s",
                      "silu divides by vg instead of by 1+exp(-vg)", 1),
    "pgu_kin_base":  ("    and     x13, x10, #255", "    and     x13, x10, #127",
                      "kin_base masks 7 bits instead of 8", 1),
}

lines = open(ASM).read().split("\n")

def grab(label):
    """label line .. the next top-level label (exclusive).

    Bounding by the next function label rather than by the function's own .size keeps any
    local data that follows the code: hv_expf reads its constants from a .L-prefixed pool
    placed after .size, and an assembler-local label cannot be the target of a relocation
    in a separately linked object ("undefined reference to .Lhe_one").  House rule #22 says
    every in-function label carries the .L prefix, so nothing else can end the region."""
    start = next((i for i, l in enumerate(lines) if l == label + ":"), None)
    if start is None:
        sys.exit("grab %s: no top-level label line in %s -- not ported yet? (DEFAULT_FNS "
                 "lists functions that must exist in the module)" % (label, ASM))
    nxt = [i for i in range(start + 2, len(lines))
           if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*:\s*$", lines[i])]
    # the last function in the module has no following label: its trailing pool runs to
    # end of file, which is exactly the region we want
    return lines[start:(nxt[0] if nxt else len(lines))]

fns = os.environ.get("BC_FNS", "").split(",") if os.environ.get("BC_FNS") else DEFAULT_FNS
fns = [f.strip() for f in fns if f.strip()]

# An optional trailing comment is allowed: ATTN_SLOT_SIZE carries the slot layout in a
# comment and the old anchored regex silently skipped it, so the extracted fn.S failed
# to assemble with "undefined symbol ATTN_SLOT_SIZE used as an immediate value".
NUMCONST = re.compile(r"^\s*\.(equ|set)\s+([A-Z][A-Z0-9_]*)\s*,\s*(0x[0-9a-fA-F]+|[0-9]+)\s*(?:/\*.*\*/\s*)?$")
seen, sets = set(), []
for l in lines:                                   # both .set blocks (per-function) and the module's .equ constant table
    m = NUMCONST.match(l)
    if m and m.group(2) not in seen:              # first definition wins: gas will not
        seen.add(m.group(2))                      # silently rebind a name
        sets.append(l)
# gas macros live at the top of the module, outside every function, so grab() never
# sees them -- prefill_matmul_worker expands COMPUTE_RANGE and failed with
# "unknown mnemonic `compute_range'".  Copy every .macro/.endm block verbatim; they are
# position-independent and the harness only needs the ones a ported function expands.
macros, in_macro = [], False
for l in lines:
    if re.match(r"^\s*\.macro\s", l):
        in_macro = True
    if in_macro:
        macros.append(l)
    if re.match(r"^\s*\.endm\s*$", l):
        in_macro = False
        macros.append("")

body = []
for f in fns:
    body += grab(f) + [""]
if "bpe_lookup_merge" in fns:
    body += ["/* test-only: the asm returns three things (w0/w1/w2); C reads one. */",
             "    .globl probe_merge", "probe_merge:",
             "    stp     x29, x30, [sp, #-32]!", "    mov     x29, sp",
             "    str     x3, [sp, #16]",
             "    bl      bpe_lookup_merge",
             "    ldr     x3, [sp, #16]",
             "    str     w0, [x3, #0]", "    str     w1, [x3, #4]", "    str     w2, [x3, #8]",
             "    ldp     x29, x30, [sp], #32",
             "    ret",
             "    .size probe_merge, .-probe_merge", ""]

mut = os.environ.get("BC_MUT", "")
if mut:
    if mut not in MUTS:
        sys.exit("unknown mutation %r (have: %s)" % (mut, ",".join(sorted(MUTS))))
    old, new, why, want_n = MUTS[mut]
    txt = "\n".join(body)
    n = txt.count(old)
    if n != want_n:
        sys.exit("mutation %s: anchor found %d times, expected %d -- the extracted copy "
                 "or the anchor is stale" % (mut, n, want_n))
    body = txt.replace(old, new).split("\n")
    print("MUTATION %s applied: %s" % (mut, why))

src_txt = "\n".join(lines)
# bpe_encode_text branches to str_think, which in the kernel lives in zapp_ai.o's
# strpool.inc.  The test links fn.S alone, so supply the same bytes -- but only when the
# module does not already define them, or the link would see two definitions.
if "bpe_encode_text" in fns and not re.search(r"^str_think:", src_txt, re.M):
    body += ["    .globl str_think", "str_think:",
             "    .byte 0x3c, 0x74, 0x68, 0x69, 0x6e, 0x6b, 0x3e", "    .byte 0x00", ""]

fn = (["    .text", "    .balign 4", ".equ ST_BYTE_TO_TOK, 0x018"] + sets
      + macros + ["    .globl " + f for f in fns] + body)
if __name__ == "__main__":
    # Guarded so bctest.sh can `import bctest_gen` and read MUTS -- the mutation list
    # used to be duplicated in both files, and adding a mutation to only one of them
    # silently ran 40 instead of 46 (round 96, retro #465).
    OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "fn.S")
    open(OUT, "w").write("\n".join(fn) + "\n")
    print("extracted %d asm lines, %d constants, fns=%d" % (len(body), len(sets), len(fns)))
