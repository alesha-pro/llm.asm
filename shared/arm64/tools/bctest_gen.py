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
               "zapp_llm_decode_piece", "llm_memcpy", "bpe_encode_nondigit_span"]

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
}

lines = open(ASM).read().split("\n")

def grab(label):
    """label line .. its own .size, or (for functions that never declared one, e.g.
    llm_memcpy) .. the next top-level label, whichever comes first."""
    start = next(i for i, l in enumerate(lines) if l == label + ":")
    ends = [i for i in range(start + 1, len(lines))
            if lines[i].strip().startswith(".size") and label in lines[i]]
    if ends:
        return lines[start:ends[0] + 1]
    nxt = [i for i in range(start + 2, len(lines))
           if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*:\s*$", lines[i])]
    if not nxt:
        sys.exit("grab %s: no .size and no following label -- cannot bound the region" % label)
    return lines[start:nxt[0]]

fns = os.environ.get("BC_FNS", "").split(",") if os.environ.get("BC_FNS") else DEFAULT_FNS
fns = [f.strip() for f in fns if f.strip()]

sets = [l for l in lines if re.match(r"\.set [A-Z][A-Z0-9]*_", l)]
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

fn = (["    .text", "    .balign 4", ".equ ST_BYTE_TO_TOK, 0x018"] + sets
      + ["    .globl " + f for f in fns] + body)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "fn.S")
open(OUT, "w").write("\n".join(fn) + "\n")
print("extracted %d asm lines, %d constants, fns=%d" % (len(body), len(sets), len(fns)))
